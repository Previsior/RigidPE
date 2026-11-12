"""Encoder-decoder baseline copied from RayZer.

Source: https://github.com/hwjiang1510/RayZer
This retains RayZer's camera estimator, latent encoder, and decoder architecture,
which differ from the RigidPE models; it is not a positional-encoding swap.
"""

from __future__ import annotations
import math
from contextlib import nullcontext
from typing import Any, Sequence
import torch
import torch.nn.functional as F
from omegaconf import DictConfig
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint
from rigidpe.utils.optimizer import uses_weight_decay
from .geometry import require_gt_camera
from .rec import _attention


def _init_weights(module: nn.Module, std: float = 0.02) -> None:
    if isinstance(module, (nn.Linear, nn.Embedding)):
        nn.init.normal_(module.weight, mean=0.0, std=std)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)


def _init_weights_layerwise(module: nn.Module, std: float) -> None:
    if isinstance(module, (nn.Linear, nn.Embedding)):
        nn.init.normal_(module.weight, mean=0.0, std=std)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)


def _get_1d_sincos(embed_dim: int, positions: Tensor) -> Tensor:
    if embed_dim % 2:
        raise ValueError("The sin-cos embedding dimension must be even")
    positions = positions.float()
    dimensions = torch.arange(
        embed_dim // 2, dtype=torch.float32, device=positions.device
    )
    frequencies = 1.0 / 10000 ** (dimensions / (embed_dim // 2))
    angles = positions[:, None] * frequencies
    return torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1)


def _get_2d_sincos(
    embed_dim: int, height: int, width: int, device: torch.device
) -> Tensor:
    if embed_dim % 2:
        raise ValueError("The 2D sin-cos embedding dimension must be even")
    grid_h = torch.arange(height, dtype=torch.float32, device=device)
    grid_w = torch.arange(width, dtype=torch.float32, device=device)
    grid = torch.stack(torch.meshgrid(grid_w, grid_h, indexing="ij"), dim=0)
    first = _get_1d_sincos(embed_dim // 2, grid[0].reshape(-1))
    second = _get_1d_sincos(embed_dim // 2, grid[1].reshape(-1))
    return torch.cat((first, second), dim=-1)


def _rotation_6d_to_matrix(values: Tensor) -> Tensor:
    first = values[..., :3]
    second = values[..., 3:6]
    basis1 = F.normalize(first, dim=-1)
    basis2 = F.normalize(
        second - (basis1 * second).sum(dim=-1, keepdim=True) * basis1, dim=-1
    )
    basis3 = torch.cross(basis1, basis2, dim=-1)
    return torch.stack((basis1, basis2, basis3), dim=-1)


class RayZerRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-05):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(int(dim)))

    def forward(self, values: Tensor) -> Tensor:
        source_dtype = values.dtype
        normalized = values.float() * torch.rsqrt(
            values.float().square().mean(dim=-1, keepdim=True) + self.eps
        )
        return normalized.to(dtype=source_dtype) * self.weight.to(dtype=source_dtype)


class RayZerAttention(nn.Module):
    def __init__(self, dim: int, head_dim: int, *, use_qk_norm: bool, backend: str):
        super().__init__()
        if dim % head_dim:
            raise ValueError(
                f"Token dimension {dim} is not divisible by head dimension {head_dim}"
            )
        self.head_dim = int(head_dim)
        self.num_heads = int(dim) // self.head_dim
        self.use_qk_norm = bool(use_qk_norm)
        self.backend = str(backend).lower()
        self.to_qkv = nn.Linear(int(dim), 3 * int(dim), bias=False)
        self.fc = nn.Linear(int(dim), int(dim), bias=False)
        if self.use_qk_norm:
            self.q_norm: nn.Module = RayZerRMSNorm(self.head_dim)
            self.k_norm: nn.Module = RayZerRMSNorm(self.head_dim)
        else:
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()

    def forward(self, values: Tensor) -> Tensor:
        (batch, sequence, _) = values.shape
        (query, key, value) = self.to_qkv(values).chunk(3, dim=-1)
        (query, key, value) = (
            item.reshape(batch, sequence, self.num_heads, self.head_dim)
            for item in (query, key, value)
        )
        query = self.q_norm(query)
        key = self.k_norm(key)
        hidden = _attention(query, key, value, dropout_p=0.0, backend=self.backend)
        return self.fc(hidden.reshape(batch, sequence, -1))


class RayZerMLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(int(dim), 4 * int(dim), bias=False),
            nn.GELU(),
            nn.Linear(4 * int(dim), int(dim), bias=False),
            nn.Dropout(0.0),
        )

    def forward(self, values: Tensor) -> Tensor:
        return self.mlp(values)


class RayZerTransformerBlock(nn.Module):
    def __init__(self, dim: int, head_dim: int, *, use_qk_norm: bool, backend: str):
        super().__init__()
        self.norm1 = nn.LayerNorm(int(dim), bias=False)
        self.attn = RayZerAttention(
            int(dim), int(head_dim), use_qk_norm=use_qk_norm, backend=backend
        )
        self.norm2 = nn.LayerNorm(int(dim), bias=False)
        self.mlp = RayZerMLP(int(dim))

    def forward(self, values: Tensor) -> Tensor:
        values = values + self.attn(self.norm1(values))
        return values + self.mlp(self.norm2(values))


def _make_transformer_stack(config: DictConfig) -> nn.ModuleList:
    blocks = [
        RayZerTransformerBlock(
            int(config.embed_dim),
            int(config.head_dim),
            use_qk_norm=bool(config.use_qk_norm),
            backend=str(config.attention_backend),
        )
        for _ in range(int(config.depth))
    ]
    if bool(config.special_init):
        for index, block in enumerate(blocks):
            denominator = index + 1 if bool(config.depth_init) else int(config.depth)
            std = 0.02 / math.sqrt(2.0 * denominator)
            block.apply(
                lambda module, value=std: _init_weights_layerwise(module, value)
            )
    else:
        for block in blocks:
            block.apply(_init_weights)
    return nn.ModuleList(blocks)


class RayZerPatchTokenizer(nn.Module):
    def __init__(self, in_channels: int, patch_size: int, embed_dim: int):
        super().__init__()
        self.in_channels = int(in_channels)
        self.patch_size = int(patch_size)
        self.projection = nn.Linear(
            self.in_channels * self.patch_size**2, int(embed_dim), bias=False
        )

    def forward(self, images: Tensor) -> Tensor:
        (batch, views, channels, height, width) = images.shape
        (grid_h, grid_w) = (height // self.patch_size, width // self.patch_size)
        patches = images.reshape(
            batch, views, channels, grid_h, self.patch_size, grid_w, self.patch_size
        )
        patches = patches.permute(0, 1, 3, 5, 4, 6, 2).reshape(
            batch * views, grid_h * grid_w, self.patch_size * self.patch_size * channels
        )
        return self.projection(patches)


class RayZerPoseEstimator(nn.Module):
    def __init__(self, embed_dim: int, canonical: str):
        super().__init__()
        self.canonical = str(canonical).lower()
        if self.canonical not in {"first", "middle"}:
            raise ValueError(f"Unsupported canonical view: {canonical!r}")
        self.rel_head = nn.Sequential(
            nn.Linear(2 * int(embed_dim), int(embed_dim), bias=True),
            nn.SiLU(),
            nn.Linear(int(embed_dim), 9, bias=True),
        )
        self.canonical_k_head = nn.Sequential(
            nn.Linear(int(embed_dim), int(embed_dim), bias=True),
            nn.SiLU(),
            nn.Linear(int(embed_dim), 1, bias=True),
        )

        def initialize(module: nn.Module) -> None:
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.001)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        self.rel_head.apply(initialize)
        self.canonical_k_head.apply(initialize)
        self.focal_bias = 1.25

    def forward(self, tokens: Tensor, views: int) -> Tensor:
        tokens = tokens.reshape(-1, int(views), tokens.shape[-1])
        batch = tokens.shape[0]
        if self.canonical == "first":
            canonical_index = 0
        else:
            canonical_index = int(views) // 2
        canonical = tokens[:, canonical_index : canonical_index + 1]
        relative_indices = torch.cat(
            (
                torch.arange(canonical_index, device=tokens.device),
                torch.arange(canonical_index + 1, int(views), device=tokens.device),
            )
        )
        relative = tokens.index_select(1, relative_indices)
        focal = self.canonical_k_head(canonical[:, 0]) + self.focal_bias
        focal = focal[:, None].repeat(1, 1, 2)
        canonical_rt = (
            torch.tensor(
                [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                device=tokens.device,
                dtype=focal.dtype,
            )
            .reshape(1, 1, 9)
            .repeat(batch, 1, 1)
        )
        canonical_info = torch.cat((canonical_rt, focal), dim=-1)
        relative_features = torch.cat(
            (canonical.repeat(1, int(views) - 1, 1), relative), dim=-1
        )
        relative_info = self.rel_head(relative_features)
        info = canonical_info.repeat(1, int(views), 1)
        info[:, relative_indices, :9] += relative_info
        principal_point = (
            torch.tensor([0.5, 0.5], device=tokens.device, dtype=info.dtype)
            .reshape(1, 1, 2)
            .repeat(batch, int(views), 1)
        )
        return torch.cat((info, principal_point), dim=-1)


def _camera_from_info(
    camera_info: Tensor, image_size: int
) -> tuple[dict[str, Tensor], Tensor]:
    (batch, views) = camera_info.shape[:2]
    flat = camera_info.flatten(0, 1)
    rotation = _rotation_6d_to_matrix(flat[:, :6])
    center = flat[:, 6:9]
    intrinsics_normalized = flat[:, 9:13]
    bottom = (
        torch.tensor([0.0, 0.0, 0.0, 1.0], device=flat.device, dtype=flat.dtype)
        .reshape(1, 1, 4)
        .repeat(flat.shape[0], 1, 1)
    )
    c2w = torch.cat((torch.cat((rotation, center[..., None]), dim=-1), bottom), dim=1)
    focal = intrinsics_normalized[:, :2] * float(image_size)
    camera = {
        "rotation": rotation.reshape(batch, views, 3, 3),
        "center": center.reshape(batch, views, 3),
        "focal": focal.reshape(batch, views, 2),
        "log_focal": torch.log(focal).reshape(batch, views, 2),
        "c2w": c2w.reshape(batch, views, 4, 4),
        "rotation_6d": flat[:, :6].reshape(batch, views, 6),
        "principal_point": intrinsics_normalized[:, 2:].reshape(batch, views, 2),
    }
    return (camera, c2w)


def _plucker_rays(
    c2w: Tensor, intrinsics_normalized: Tensor, image_size: int
) -> Tensor:
    count = c2w.shape[0]
    coordinates = torch.arange(image_size, device=c2w.device, dtype=c2w.dtype)
    (y, x) = torch.meshgrid(coordinates, coordinates, indexing="ij")
    x = x[None].expand(count, -1, -1).reshape(count, -1)
    y = y[None].expand(count, -1, -1).reshape(count, -1)
    focal_x = intrinsics_normalized[:, 0:1] * image_size
    focal_y = intrinsics_normalized[:, 1:2] * image_size
    center_x = intrinsics_normalized[:, 2:3] * image_size
    center_y = intrinsics_normalized[:, 3:4] * image_size
    x = (x + 0.5 - center_x) / focal_x
    y = (y + 0.5 - center_y) / focal_y
    direction = torch.stack((x, y, torch.ones_like(x)), dim=-1)
    direction = torch.bmm(direction, c2w[:, :3, :3].transpose(1, 2))
    direction = F.normalize(direction, dim=-1)
    origin = c2w[:, None, :3, 3].expand_as(direction)
    origin = origin.reshape(count, image_size, image_size, 3).permute(0, 3, 1, 2)
    direction = direction.reshape(count, image_size, image_size, 3).permute(0, 3, 1, 2)
    return torch.cat((torch.cross(origin, direction, dim=1), direction), dim=1)


class SinusoidalReconstructionModel(nn.Module):
    """RayZer's released architecture adapted only to the local data interface."""

    def __init__(self, config: DictConfig, canonical_focal_px: float | Sequence[float]):
        super().__init__()
        del canonical_focal_px
        camera_config = config.camera_estimator
        encoder_config = config.encoder
        decoder_config = config.decoder
        self.use_gt_camera = bool(config.get("use_gt_camera", False))
        self.image_size = int(camera_config.input_size)
        self.patch_size = int(camera_config.patch_size)
        self.embed_dim = int(camera_config.embed_dim)
        self.input_with_pe = bool(config.input_with_pe)
        self.image_tokenizer = RayZerPatchTokenizer(
            int(camera_config.in_channels), self.patch_size, self.embed_dim
        )
        self.image_tokenizer.apply(_init_weights)
        self.pe_embedder: nn.Module = (
            nn.Sequential(
                nn.Linear(self.embed_dim, self.embed_dim),
                nn.SiLU(),
                nn.Linear(self.embed_dim, self.embed_dim),
            )
            if self.input_with_pe
            else nn.Identity()
        )
        self.pe_embedder.apply(_init_weights)
        self.scene_code = nn.Parameter(
            torch.randn(int(encoder_config.latent.count), self.embed_dim)
        )
        nn.init.trunc_normal_(self.scene_code, std=0.02)
        if not self.use_gt_camera:
            self.cam_code = nn.Parameter(
                torch.randn(int(config.pose_latent.length), self.embed_dim)
            )
            nn.init.trunc_normal_(self.cam_code, std=0.02)
            self.temporal_pe_embedder: nn.Module = (
                nn.Sequential(
                    nn.Linear(self.embed_dim, self.embed_dim),
                    nn.SiLU(),
                    nn.Linear(self.embed_dim, self.embed_dim),
                )
                if self.input_with_pe
                else nn.Identity()
            )
            self.temporal_pe_embedder.apply(_init_weights)
            self.transformer_encoder = _make_transformer_stack(camera_config)
        self.transformer_encoder_geom = _make_transformer_stack(encoder_config)
        self.decoder_ln = nn.LayerNorm(self.embed_dim, bias=False)
        self.transformer_decoder = _make_transformer_stack(decoder_config)
        if not self.use_gt_camera:
            self.pose_predictor = RayZerPoseEstimator(
                self.embed_dim, str(config.pose_latent.canonical)
            )
        self.source_ray_tokenizer = RayZerPatchTokenizer(
            int(encoder_config.ray_channels), self.patch_size, self.embed_dim
        )
        self.source_ray_tokenizer.apply(_init_weights)
        self.target_ray_tokenizer = RayZerPatchTokenizer(
            int(decoder_config.ray_channels), self.patch_size, self.embed_dim
        )
        self.target_ray_tokenizer.apply(_init_weights)
        self.mlp_fuse = nn.Sequential(
            nn.LayerNorm(2 * self.embed_dim, bias=False),
            nn.Linear(2 * self.embed_dim, self.embed_dim, bias=True),
            nn.SiLU(),
            nn.Linear(self.embed_dim, self.embed_dim, bias=True),
        )
        self.source_ray_tokenizer.apply(_init_weights)
        self.image_token_decoder = nn.Sequential(
            nn.LayerNorm(self.embed_dim, bias=False),
            nn.Linear(self.embed_dim, self.patch_size**2 * 3, bias=False),
            nn.Sigmoid(),
        )
        self.image_token_decoder.apply(_init_weights)
        self.camera_checkpointing = bool(camera_config.activation_checkpointing)
        self.encoder_checkpointing = bool(encoder_config.activation_checkpointing)
        self.decoder_checkpointing = bool(decoder_config.activation_checkpointing)
        self.target_grid = self.image_size // self.patch_size

    @staticmethod
    def _run_stack(values: Tensor, blocks: nn.ModuleList, enabled: bool) -> Tensor:
        for block in blocks:
            if enabled and values.requires_grad and torch.is_grad_enabled():
                values = checkpoint(block, values, use_reentrant=False)
            else:
                values = block(values)
        return values

    @staticmethod
    def _select(values: Tensor, indices: Tensor) -> Tensor:
        batch = indices.shape[0]
        return torch.gather(
            values,
            1,
            indices.reshape(batch, -1, *[1] * (values.ndim - 2)).expand(
                batch, indices.shape[1], *values.shape[2:]
            ),
        )

    def _add_image_position(self, tokens: Tensor, batch: int, views: int) -> Tensor:
        patches = tokens.shape[1]
        temporal_indices = torch.arange(views, device=tokens.device).repeat_interleave(
            patches
        )
        temporal_indices = temporal_indices[None].repeat(batch, 1).reshape(-1)
        temporal = _get_1d_sincos(self.embed_dim // 2, temporal_indices)
        temporal = temporal.reshape(batch, views, patches, self.embed_dim // 2)
        spatial = _get_2d_sincos(
            self.embed_dim // 2, self.target_grid, self.target_grid, tokens.device
        )
        spatial = spatial.reshape(1, 1, patches, self.embed_dim // 2).repeat(
            batch, views, 1, 1
        )
        position = torch.cat((spatial, temporal), dim=-1).reshape(
            batch * views, patches, self.embed_dim
        )
        return tokens + self.pe_embedder(position.to(dtype=tokens.dtype))

    def _camera_tokens(self, batch: int, views: int) -> Tensor:
        count = self.cam_code.shape[0]
        tokens = (
            self.cam_code.reshape(1, 1, count, self.embed_dim)
            .expand(1, views, count, self.embed_dim)
            .reshape(1, views * count, self.embed_dim)
        )
        view_indices = torch.arange(views, device=tokens.device).repeat_interleave(
            count
        )
        position = _get_1d_sincos(self.embed_dim, view_indices).reshape(
            1, views * count, self.embed_dim
        )
        position = self.temporal_pe_embedder(position.to(dtype=tokens.dtype))
        return (tokens + position).repeat(batch, 1, 1)

    def _tokenize_images(self, images: Tensor) -> Tensor:
        (batch, views, channels, height, width) = images.shape
        if channels != 3 or height != self.image_size or width != self.image_size:
            raise ValueError(
                f"Expected RGB {self.image_size}x{self.image_size} input, got {tuple(images.shape[2:])}"
            )
        normalized = images * 2.0 - 1.0
        image_tokens = self.image_tokenizer(normalized)
        if self.input_with_pe:
            image_tokens = self._add_image_position(image_tokens, batch, views)
        return image_tokens

    def _estimate_camera_from_tokens(
        self, image_tokens: Tensor, batch: int, views: int
    ) -> Tensor:
        patches = image_tokens.shape[1]
        image_tokens = image_tokens.reshape(batch, views * patches, self.embed_dim)
        camera_tokens = self._camera_tokens(batch, views)
        all_camera_tokens = torch.cat((camera_tokens, image_tokens), dim=1)
        all_camera_tokens = self._run_stack(
            all_camera_tokens, self.transformer_encoder, self.camera_checkpointing
        )
        camera_tokens = all_camera_tokens[:, : views * self.cam_code.shape[0]]
        camera_tokens = camera_tokens.reshape(
            batch * views, self.cam_code.shape[0], self.embed_dim
        )[:, 0]
        return self.pose_predictor(camera_tokens, views)

    def estimate_camera(self, images: Tensor) -> dict[str, Tensor]:
        """Estimate all union-view cameras using RayZer's canonical pose head."""
        (batch, views) = images.shape[:2]
        image_tokens = self._tokenize_images(images)
        camera_info = self._estimate_camera_from_tokens(image_tokens, batch, views)
        (camera, _) = _camera_from_info(camera_info, self.image_size)
        camera["intrinsics_normalized"] = camera_info[..., 9:13]
        return camera

    def _camera_plucker(self, camera: dict[str, Tensor]) -> Tensor:
        """Build RayZer's moment-first plucker from its public camera fields."""
        (batch, views) = camera["center"].shape[:2]
        intrinsics_normalized = camera.get("intrinsics_normalized")
        if intrinsics_normalized is None:
            focal = camera["focal"]
            principal_point = camera.get("principal_point")
            if principal_point is None:
                principal_point = focal.new_full((batch, views, 2), 0.5)
            intrinsics_normalized = torch.cat(
                (focal / float(self.image_size), principal_point), dim=-1
            )
        context = (
            torch.autocast(device_type=camera["c2w"].device.type, enabled=False)
            if self.use_gt_camera
            else nullcontext()
        )
        with context:
            return _plucker_rays(
                camera["c2w"].flatten(0, 1),
                intrinsics_normalized.flatten(0, 1),
                self.image_size,
            ).reshape(batch, views, 6, self.image_size, self.image_size)

    def encode(
        self, images: Tensor, source_indices: Tensor, camera: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        """Encode source views while preserving RayZer's full-union positions."""
        (batch, views) = images.shape[:2]
        image_tokens = self._tokenize_images(images)
        patches = image_tokens.shape[1]
        image_tokens_by_view = image_tokens.reshape(
            batch, views, patches, self.embed_dim
        )
        plucker = self._camera_plucker(camera)
        source_rays = self._select(plucker, source_indices)
        source_ray_tokens = self.source_ray_tokenizer(source_rays)
        return self._encode_scene(
            image_tokens_by_view, source_indices, source_ray_tokens
        )

    def _encode_scene(
        self,
        image_tokens_by_view: Tensor,
        source_indices: Tensor,
        source_ray_tokens: Tensor,
    ) -> dict[str, Tensor]:
        (batch, _, patches, _) = image_tokens_by_view.shape
        source_image_tokens = self._select(image_tokens_by_view, source_indices)
        source_image_tokens = source_image_tokens.reshape(
            batch, source_indices.shape[1] * patches, self.embed_dim
        )
        source_ray_tokens = source_ray_tokens.reshape(
            batch, source_indices.shape[1] * patches, self.embed_dim
        )
        posed_images = self.mlp_fuse(
            torch.cat((source_image_tokens, source_ray_tokens), dim=-1)
        )
        scene_tokens = self.scene_code.expand(batch, -1, -1)
        scene_count = scene_tokens.shape[1]
        scene_input = torch.cat((scene_tokens, posed_images), dim=1)
        scene_output = self._run_stack(
            scene_input, self.transformer_encoder_geom, self.encoder_checkpointing
        )
        return {"content": scene_output[:, :scene_count]}

    def decode(self, latent: dict[str, Tensor], camera: dict[str, Tensor]) -> Tensor:
        """Decode the cached scene content from query-camera rays."""
        (batch, target_views) = camera["center"].shape[:2]
        target_ray_tokens = self.target_ray_tokenizer(self._camera_plucker(camera))
        return self._decode_scene(latent["content"], target_ray_tokens, target_views)

    def _decode_scene(
        self, scene_tokens: Tensor, target_ray_tokens: Tensor, target_views: int
    ) -> Tensor:
        batch = scene_tokens.shape[0]
        patches = target_ray_tokens.shape[1]
        scene_count = scene_tokens.shape[1]
        repeated_scene = scene_tokens[:, None].repeat(1, target_views, 1, 1)
        repeated_scene = repeated_scene.reshape(
            batch * target_views, scene_count, self.embed_dim
        )
        decoder_input = torch.cat((target_ray_tokens, repeated_scene), dim=1)
        decoder_input = self.decoder_ln(decoder_input)
        decoder_output = self._run_stack(
            decoder_input, self.transformer_decoder, self.decoder_checkpointing
        )
        target_output = decoder_output[:, :patches]
        image_patches = self.image_token_decoder(target_output)
        reconstruction = image_patches.reshape(
            batch,
            target_views,
            self.target_grid,
            self.target_grid,
            self.patch_size,
            self.patch_size,
            3,
        )
        return reconstruction.permute(0, 1, 6, 2, 4, 3, 5).reshape(
            batch, target_views, 3, self.image_size, self.image_size
        )

    def forward(
        self,
        images: Tensor,
        source_indices: Tensor,
        target_indices: Tensor,
        num_union_views: Tensor | None = None,
        gt_camera: dict[str, Tensor] | None = None,
    ) -> dict[str, Any]:
        (batch, views, channels, height, width) = images.shape
        if height != self.image_size or width != self.image_size:
            raise ValueError(
                f"Expected {self.image_size}x{self.image_size} images, got {height}x{width}"
            )
        if num_union_views is not None:
            counts = num_union_views.reshape(-1).to(device=images.device)
            if counts.numel() != batch or not bool(torch.all(counts == views)):
                raise RuntimeError(
                    f"Expected one shared Nu={views}, got {counts.tolist()}"
                )
        image_tokens = self._tokenize_images(images)
        patches = image_tokens.shape[1]
        if self.use_gt_camera:
            camera = require_gt_camera(gt_camera, images)
            plucker = self._camera_plucker(camera)
        else:
            camera_info = self._estimate_camera_from_tokens(image_tokens, batch, views)
            (camera, c2w) = _camera_from_info(camera_info, self.image_size)
            plucker = _plucker_rays(
                c2w, camera_info.flatten(0, 1)[:, 9:13], self.image_size
            )
            plucker = plucker.reshape(batch, views, 6, self.image_size, self.image_size)
        source_rays = self._select(plucker, source_indices)
        target_rays = self._select(plucker, target_indices)
        source_ray_tokens = self.source_ray_tokenizer(source_rays)
        target_ray_tokens = self.target_ray_tokenizer(target_rays)
        latent = self._encode_scene(
            image_tokens.reshape(batch, views, patches, self.embed_dim),
            source_indices,
            source_ray_tokens,
        )
        reconstruction = self._decode_scene(
            latent["content"], target_ray_tokens, target_indices.shape[1]
        )
        source_camera = {
            key: self._select(value, source_indices)
            for (key, value) in camera.items()
            if value.ndim >= 2 and value.shape[:2] == (batch, views)
        }
        target_camera = {
            key: self._select(value, target_indices)
            for (key, value) in camera.items()
            if value.ndim >= 2 and value.shape[:2] == (batch, views)
        }
        return {
            "images": reconstruction,
            "camera": camera,
            "uses_gt_camera": self.use_gt_camera,
            "source_camera": source_camera,
            "target_camera": target_camera,
            "latent": latent,
        }

    def optimizer_parameter_groups(self, weight_decay: float) -> list[dict[str, Any]]:
        grouped: dict[bool, list[nn.Parameter]] = {True: [], False: []}
        for name, parameter in self.named_parameters():
            if not parameter.requires_grad:
                continue
            use_decay = parameter.ndim != 1 and uses_weight_decay(name)
            grouped[use_decay].append(parameter)
        return [
            {
                "params": grouped[True],
                "group_name": "new_decay",
                "lr_group": "new",
                "weight_decay": float(weight_decay),
            },
            {
                "params": grouped[False],
                "group_name": "new_no_decay",
                "lr_group": "new",
                "weight_decay": 0.0,
            },
        ]

    def pose_scale_statistics(self) -> dict[str, Tensor]:
        return {}
