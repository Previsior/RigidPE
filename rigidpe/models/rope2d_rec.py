"""Encoder-decoder baseline copied from the Open-Rayzer implementation.

Source: https://github.com/ou524u/Open-Rayzer
Open-Rayzer is an independent reproduction of RayZer. Its camera estimator,
latent encoder, and decoder differ from the RigidPE models; this baseline
retains that architecture together with its 2D RoPE.
"""

from __future__ import annotations
import math
from typing import Any, Sequence
import torch
import torch.nn.functional as F
from omegaconf import DictConfig
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint
from .geometry import compose_c2w, require_gt_camera
from .sinusoidal_rec import (
    RayZerMLP,
    RayZerPatchTokenizer,
    RayZerRMSNorm,
    _init_weights,
)
from .rec import _attention


class OpenRayzerRoPE2D(nn.Module):
    """Upstream half-split RoPE, including angle rounding before sin/cos."""

    def __init__(self, frequency: float = 100.0):
        super().__init__()
        self.frequency = float(frequency)
        self.cache: dict[tuple, tuple[Tensor, Tensor]] = {}

    def forward(self, tokens: Tensor, positions: Tensor) -> Tensor:
        axis_dim = tokens.shape[-1] // 2
        length = int(positions.max()) + 1
        key = (axis_dim, length, tokens.device, tokens.dtype)
        if key not in self.cache:
            inverse = 1.0 / self.frequency ** (
                torch.arange(0, axis_dim, 2, device=tokens.device).float() / axis_dim
            )
            angles = torch.einsum(
                "i,j->ij", torch.arange(length, device=tokens.device).float(), inverse
            ).to(tokens.dtype)
            angles = torch.cat((angles, angles), dim=-1)
            self.cache[key] = (angles.cos(), angles.sin())
        (cosine, sine) = self.cache[key]
        output = []
        for axis, values in enumerate(tokens.chunk(2, dim=-1)):
            (first, second) = values.chunk(2, dim=-1)
            rotated = torch.cat((-second, first), dim=-1)
            cos = F.embedding(positions[..., axis], cosine)[:, None]
            sin = F.embedding(positions[..., axis], sine)[:, None]
            output.append(values * cos + rotated * sin)
        return torch.cat(output, dim=-1)


class OpenRayzerAttention(nn.Module):
    def __init__(self, dim: int, head_dim: int, rope: OpenRayzerRoPE2D, backend: str):
        super().__init__()
        self.num_heads = dim // head_dim
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.q_norm = RayZerRMSNorm(head_dim, eps=1e-05)
        self.k_norm = RayZerRMSNorm(head_dim, eps=1e-05)
        self.rope = rope
        self.backend = backend

    def forward(self, values: Tensor, positions: Tensor) -> Tensor:
        (batch, count, dim) = values.shape
        qkv = self.qkv(values).reshape(
            batch, count, 3, self.num_heads, dim // self.num_heads
        )
        qkv = qkv.transpose(1, 3)
        (query, key, value) = (qkv[:, :, index] for index in range(3))
        query = self.rope(self.q_norm(query).to(value.dtype), positions)
        key = self.rope(self.k_norm(key).to(value.dtype), positions)
        hidden = _attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            dropout_p=0.0,
            backend=self.backend,
        )
        return self.proj(hidden.reshape(batch, count, dim))


class OpenRayzerBlock(nn.Module):
    def __init__(self, config: DictConfig, rope: OpenRayzerRoPE2D):
        super().__init__()
        dim = int(config.embed_dim)
        self.norm1 = nn.LayerNorm(dim, bias=False)
        self.attn = OpenRayzerAttention(
            dim, int(config.head_dim), rope, str(config.attention_backend)
        )
        self.norm2 = nn.LayerNorm(dim, bias=False)
        self.mlp = RayZerMLP(dim)

    def forward(self, values: Tensor, positions: Tensor) -> Tensor:
        values = values + self.attn(self.norm1(values), positions)
        return values + self.mlp(self.norm2(values))


class OpenRayzerCameraResidual(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.head_skip = nn.Identity()
        self.res_conv1 = nn.Linear(dim, dim)
        self.res_conv2 = nn.Linear(dim, dim)
        self.res_conv3 = nn.Linear(dim, dim)

    def forward(self, values: Tensor) -> Tensor:
        hidden = F.relu(self.res_conv1(values))
        hidden = F.relu(self.res_conv2(hidden))
        return self.head_skip(values) + F.relu(self.res_conv3(hidden))


class OpenRayzerCameraHead(nn.Module):
    """Pi3-style patch pooling, 9D SVD extrinsics and scene-shared FOV."""

    def __init__(self, dim: int, grid: int):
        super().__init__()
        self.grid = grid
        self.res_conv = nn.ModuleList((OpenRayzerCameraResidual(dim) for _ in range(2)))
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.more_mlps = nn.Sequential(
            nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim), nn.ReLU()
        )
        self.fc_t = nn.Linear(dim, 3)
        self.fc_rot = nn.Linear(dim, 9)
        self.fov_mlp = nn.Sequential(
            nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim), nn.ReLU()
        )
        self.fov_head = nn.Linear(dim, 1)

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor]:
        (batch, views, patches, dim) = features.shape
        features = features.reshape(batch * views, patches, dim)
        for block in self.res_conv:
            features = block(features)
        pooled = self.avgpool(
            features.permute(0, 2, 1)
            .reshape(batch * views, dim, self.grid, self.grid)
            .contiguous()
        ).flatten(1)
        fov = self.fov_head(self.fov_mlp(pooled.reshape(batch, views, dim).mean(dim=1)))
        fov_eps = 0.0001
        fov = fov_eps + (math.pi - 2.0 * fov_eps) * torch.sigmoid(fov - 1.261966)
        hidden = self.more_mlps(pooled)
        with torch.autocast(device_type=features.device.type, enabled=False):
            center = self.fc_t(hidden.float())
            matrix = self.fc_rot(hidden.float()).reshape(-1, 3, 3)
            transposed = F.normalize(matrix, p=2, dim=-1).transpose(-1, -2)
            (u, _, v) = torch.svd(transposed)
            determinant = torch.det(v @ u.transpose(-2, -1))
            rotation = torch.cat(
                (v[:, :, :-1], v[:, :, -1:] * determinant[:, None, None]), dim=2
            )
            rotation = rotation @ u.transpose(-2, -1)
            c2w = compose_c2w(rotation, center).reshape(batch, views, 4, 4)
        return (c2w, fov)


def _plucker_rays(camera: dict[str, Tensor], image_size: int) -> Tensor:
    """Open-Rayzer's moment-first rays, preserving autocast and normalization."""
    (batch, views) = camera["center"].shape[:2]
    c2w = camera["c2w"].flatten(0, 1)
    focal = camera["focal"].reshape(batch * views, 2)
    (y, x) = torch.meshgrid(
        torch.arange(image_size, device=c2w.device),
        torch.arange(image_size, device=c2w.device),
        indexing="ij",
    )
    x = x[None].expand(batch * views, -1, -1).reshape(batch * views, -1)
    y = y[None].expand(batch * views, -1, -1).reshape(batch * views, -1)
    x = (x + 0.5 - image_size / 2.0) / focal[:, :1]
    y = (y + 0.5 - image_size / 2.0) / focal[:, 1:2]
    direction = torch.bmm(
        torch.stack((x, y, torch.ones_like(x)), dim=2), c2w[:, :3, :3].transpose(1, 2)
    )
    direction = (
        direction.float() / direction.float().norm(dim=2, keepdim=True).clamp(min=0.001)
    ).to(direction.dtype)
    origin = c2w[:, :3, 3][:, None].expand_as(direction)
    origin = origin.reshape(batch, views, image_size, image_size, 3).permute(
        0, 1, 4, 2, 3
    )
    direction = direction.reshape(batch, views, image_size, image_size, 3).permute(
        0, 1, 4, 2, 3
    )
    return torch.cat(
        (torch.cross(origin, direction.to(origin.dtype), dim=2), direction), dim=2
    )


class Rope2DReconstructionModel(nn.Module):
    """Open-Rayzer pixel_fuse model on the local source/query index interface."""

    def __init__(self, config: DictConfig, canonical_focal_px: float | Sequence[float]):
        super().__init__()
        del canonical_focal_px
        self.config = config
        self.use_gt_camera = bool(config.get("use_gt_camera", False))
        self.image_size = int(config.encoder.input_size)
        self.patch_size = int(config.encoder.patch_size)
        self.dim = int(config.encoder.embed_dim)
        self.grid = self.image_size // self.patch_size
        if not self.use_gt_camera:
            self.image_tokenizer = RayZerPatchTokenizer(3, self.patch_size, self.dim)
            self.image_tokenizer.apply(_init_weights)
        self.target_pose_tokenizer = RayZerPatchTokenizer(6, self.patch_size, self.dim)
        self.target_pose_tokenizer.apply(_init_weights)
        self.image_unpatchifier = nn.Sequential(
            nn.LayerNorm(self.dim, elementwise_affine=False),
            nn.Linear(self.dim, self.patch_size**2 * 3, bias=False),
            nn.Sigmoid(),
        )
        self.image_unpatchifier.apply(_init_weights)
        self.encoder_tokenizer = RayZerPatchTokenizer(9, self.patch_size, self.dim)
        self.encoder_tokenizer.apply(_init_weights)
        if not self.use_gt_camera:
            self.pose_wrapper = OpenRayzerCameraHead(self.dim, self.grid)
        self.rope = OpenRayzerRoPE2D(float(config.rope_frequency))
        for prefix, settings in (
            ("estimator", config.camera_estimator),
            ("decoder", config.decoder),
            ("encoder", config.encoder),
        ):
            if prefix == "estimator" and self.use_gt_camera:
                continue
            blocks = nn.ModuleList(
                (
                    OpenRayzerBlock(settings, self.rope)
                    for _ in range(int(settings.depth))
                )
            )
            for index, block in enumerate(blocks):
                std = 0.02 / math.sqrt(2.0 * (index + 1))
                block.apply(lambda module, value=std: _init_weights(module, value))
            setattr(self, f"{prefix}_blocks", blocks)
            setattr(self, f"{prefix}_layernorm", nn.LayerNorm(self.dim, bias=False))
        self.latent_scene_tokens = nn.Parameter(
            torch.randn(int(config.encoder.latent.count), self.dim)
        )
        nn.init.trunc_normal_(self.latent_scene_tokens, std=0.02)
        positions = (
            torch.cartesian_prod(torch.arange(self.grid), torch.arange(self.grid)) + 1
        )
        self.register_buffer("patch_positions", positions, persistent=False)

    @staticmethod
    def _select(values: Tensor, indices: Tensor) -> Tensor:
        index = indices.reshape(*indices.shape, *[1] * (values.ndim - 2))
        return torch.gather(values, 1, index.expand(*indices.shape, *values.shape[2:]))

    def _pass_layers(
        self, tokens: Tensor, positions: Tensor, prefix: str, views: int = 1
    ) -> Tensor:
        tokens = getattr(self, f"{prefix}_layernorm")(tokens)
        settings = (
            self.config.camera_estimator
            if prefix == "estimator"
            else self.config[prefix]
        )
        if prefix == "estimator":
            batch = tokens.shape[0] // views
            patches = self.grid**2
        for index, block in enumerate(getattr(self, f"{prefix}_blocks")):
            if prefix == "estimator":
                shape = (
                    (batch, views * patches)
                    if index % 2 == 0
                    else (batch * views, patches)
                )
                tokens = tokens.reshape(*shape, self.dim)
                positions = positions.reshape(*shape, 2)
            if (
                bool(settings.activation_checkpointing)
                and self.training
                and torch.is_grad_enabled()
            ):
                tokens = checkpoint(block, tokens, positions, use_reentrant=False)
            else:
                tokens = block(tokens, positions)
        return tokens

    def estimate_camera(self, images: Tensor) -> dict[str, Tensor]:
        (batch, views) = images.shape[:2]
        features = self.image_tokenizer(images)
        positions = self.patch_positions[None].expand(batch * views, -1, -1)
        features = self._pass_layers(features, positions, "estimator", views)
        (c2w, fov) = self.pose_wrapper(
            features.reshape(batch, views, self.grid**2, self.dim)
        )
        focal = (0.5 * self.image_size / torch.tan(0.5 * fov))[:, None].expand(
            batch, views, 2
        )
        return {
            "rotation": c2w[..., :3, :3],
            "center": c2w[..., :3, 3],
            "c2w": c2w,
            "focal": focal,
            "log_focal": focal.log(),
        }

    def encode(self, images: Tensor, camera: dict[str, Tensor]) -> dict[str, Tensor]:
        (batch, views) = images.shape[:2]
        rays = _plucker_rays(camera, self.image_size)
        tokens = self.encoder_tokenizer(torch.cat((images, rays), dim=2))
        tokens = tokens.reshape(batch, views * self.grid**2, self.dim)
        latent = self.latent_scene_tokens.expand(batch, -1, -1)
        tokens = torch.cat((tokens, latent), dim=1)
        patch_positions = self.patch_positions.repeat(views, 1)[None].expand(
            batch, -1, -1
        )
        positions = torch.cat(
            (patch_positions, patch_positions.new_zeros(batch, latent.shape[1], 2)),
            dim=1,
        )
        tokens = self._pass_layers(tokens, positions, "encoder")
        return {"content": tokens[:, views * self.grid**2 :]}

    def decode(self, latent: dict[str, Tensor], camera: dict[str, Tensor]) -> Tensor:
        (batch, views) = camera["center"].shape[:2]
        tokens = self.target_pose_tokenizer(_plucker_rays(camera, self.image_size))
        scene = latent["content"].repeat_interleave(views, dim=0)
        tokens = torch.cat((tokens, scene), dim=1)
        positions = self.patch_positions[None].expand(batch * views, -1, -1)
        positions = torch.cat(
            (positions, positions.new_zeros(batch * views, scene.shape[1], 2)), dim=1
        )
        tokens = self._pass_layers(tokens, positions, "decoder")
        pixels = self.image_unpatchifier(tokens[:, : self.grid**2])
        pixels = pixels.reshape(
            batch, views, self.grid, self.grid, self.patch_size, self.patch_size, 3
        )
        return pixels.permute(0, 1, 6, 2, 4, 3, 5).reshape(
            batch, views, 3, self.image_size, self.image_size
        )

    def forward(
        self,
        images: Tensor,
        source_indices: Tensor,
        target_indices: Tensor,
        num_union_views: Tensor | None = None,
        gt_camera: dict[str, Tensor] | None = None,
    ) -> dict[str, Any]:
        (batch, views) = images.shape[:2]
        if images.shape[2:] != (3, self.image_size, self.image_size):
            raise ValueError(
                f"Expected RGB {self.image_size}x{self.image_size}, got {tuple(images.shape)}"
            )
        if num_union_views is not None:
            counts = num_union_views.reshape(-1)
            if counts.numel() != batch or not bool(torch.all(counts == views)):
                raise ValueError(f"Expected one shared union size {views}")
        camera = (
            require_gt_camera(gt_camera, images)
            if self.use_gt_camera
            else self.estimate_camera(images)
        )
        source_camera = {
            key: self._select(value, source_indices) for (key, value) in camera.items()
        }
        target_camera = {
            key: self._select(value, target_indices) for (key, value) in camera.items()
        }
        latent = self.encode(self._select(images, source_indices), source_camera)
        return {
            "images": self.decode(latent, target_camera),
            "camera": camera,
            "uses_gt_camera": self.use_gt_camera,
            "source_camera": source_camera,
            "target_camera": target_camera,
            "latent": latent,
        }

    def optimizer_parameter_groups(self, weight_decay: float) -> list[dict[str, Any]]:
        grouped: dict[bool, list[nn.Parameter]] = {True: [], False: []}
        for parameter in self.parameters():
            if parameter.requires_grad:
                decay = parameter.ndim != 1 and (
                    not getattr(parameter, "_no_weight_decay", False)
                )
                grouped[decay].append(parameter)
        return [
            {
                "params": grouped[decay],
                "group_name": "new_decay" if decay else "new_no_decay",
                "lr_group": "new",
                "weight_decay": float(weight_decay) if decay else 0.0,
            }
            for decay in (True, False)
        ]

    def pose_scale_statistics(self) -> dict[str, Tensor]:
        return {}
