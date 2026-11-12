from __future__ import annotations
import warnings
from pathlib import Path
from typing import Any, Sequence
import torch
import torch.nn.functional as F
from omegaconf import DictConfig
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

warnings.filterwarnings("ignore", message="xFormers is available.*")
from rigidpe.backbones.dinov2.models.vision_transformer import DinoVisionTransformer
from rigidpe.utils.optimizer import uses_weight_decay
from .camera_estimator import CameraEstimator, HeadRMSNorm, _unwrap_state_dict
from .geometry import ground_truth_camera, require_gt_camera, so3_exp_map
from .rigid_position import (
    DenseRigidPositionEncoding,
    DenseRigidPositionEncodingFactors,
    compose_local_pose_update,
    local_direction_map,
    make_latent_canonical_rotations,
    patch_rays_and_poses,
)

PositionEncodingFactors = DenseRigidPositionEncodingFactors


def _attention(
    query: Tensor, key: Tensor, value: Tensor, *, dropout_p: float, backend: str
) -> Tensor:
    if query.is_cuda and backend in {"xformers", "auto"}:
        try:
            from xformers.ops import memory_efficient_attention

            return memory_efficient_attention(query, key, value, p=dropout_p)
        except Exception as error:
            raise RuntimeError(
                "xFormers RigidPE attention failed on the production CUDA kernel"
            ) from error
    (query_t, key_t, value_t) = (item.transpose(1, 2) for item in (query, key, value))
    result = F.scaled_dot_product_attention(
        query_t, key_t, value_t, dropout_p=dropout_p
    )
    return result.transpose(1, 2).contiguous()


def reconstruction_camera_inputs(batch: dict[str, Any], config: DictConfig) -> dict:
    """Shared GT-camera input path for training and evaluation."""
    if not bool(config.model.get("use_gt_camera", False)):
        return {}
    return {"gt_camera": ground_truth_camera(batch, str(config.data.kind))}


def _token_positions(
    source: DinoVisionTransformer, image_size: int, embed_dim: int
) -> tuple[Tensor, Tensor]:
    with torch.no_grad():
        dummy = torch.zeros(1, (image_size // source.patch_size) ** 2 + 1, embed_dim)
        position = source.interpolate_pos_encoding(dummy, image_size, image_size)
    cls = position[:, :1]
    patches = position[:, 1:]
    return (
        cls.reshape(-1).clone().reshape(cls.shape),
        patches.reshape(-1).clone().reshape(patches.shape),
    )


def _load_pretrained(source: DinoVisionTransformer, path: str | Path) -> None:
    checkpoint_path = Path(str(path)).expanduser()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    incompatibility = source.load_state_dict(_unwrap_state_dict(payload), strict=True)
    if incompatibility.missing_keys or incompatibility.unexpected_keys:
        raise RuntimeError(f"DINOv2 checkpoint mismatch: {incompatibility}")


def _make_encoder_source(config):
    backbone = DinoVisionTransformer(
        img_size=518,
        patch_size=int(config.patch_size),
        embed_dim=int(config.embed_dim),
        depth=int(config.depth),
        num_heads=int(config.num_heads),
        mlp_ratio=float(config.mlp_ratio),
        num_register_tokens=int(config.num_register_tokens),
        block_chunks=0,
        init_values=1.0,
        interpolate_antialias=True,
        interpolate_offset=0.0,
    )
    if bool(config.pretrained):
        path = Path(str(config.pretrained_path)).expanduser()
        payload = torch.load(path, map_location="cpu", weights_only=True)
        backbone.load_state_dict(_unwrap_state_dict(payload), strict=True)
    return backbone


def _make_decoder_source(config):
    return DinoVisionTransformer(
        img_size=518,
        patch_size=int(config.patch_size),
        embed_dim=int(config.embed_dim),
        depth=int(config.depth),
        num_heads=int(config.num_heads),
        mlp_ratio=float(config.mlp_ratio),
        num_register_tokens=0,
        block_chunks=0,
        init_values=1.0,
    )


def add_source_direction_channels(patch_embed: nn.Module) -> None:
    """Append zero-initialized ray channels without advancing the model RNG."""
    projection = patch_embed.proj
    if projection.in_channels != 3 or projection.groups != 1:
        raise ValueError("Source d_cam requires an RGB patch projection")
    with torch.random.fork_rng(devices=[]):
        expanded = nn.Conv2d(
            6,
            projection.out_channels,
            projection.kernel_size,
            stride=projection.stride,
            padding=projection.padding,
            dilation=projection.dilation,
            bias=projection.bias is not None,
            padding_mode=projection.padding_mode,
        ).to(device=projection.weight.device, dtype=projection.weight.dtype)
    with torch.no_grad():
        expanded.weight[:, :3].copy_(projection.weight)
        expanded.weight[:, 3:].zero_()
        if projection.bias is not None:
            expanded.bias.copy_(projection.bias)
    patch_embed.proj = expanded
    patch_embed.in_chans = 6


class RigidAttention(nn.Module):
    def __init__(self, source, config, *, representation="higher_order", vo_pe=True):
        super().__init__()
        self.qkv = source.qkv
        self.proj = source.proj
        self.proj_drop = source.proj_drop
        self.attn_drop = float(source.attn_drop)
        self.num_heads = int(config.num_heads)
        self.head_dim = int(config.embed_dim) // self.num_heads
        self.backend = str(config.attention_backend).lower()
        self.vo_pe = vo_pe
        if bool(config.qk_norm):
            self.q_norm = HeadRMSNorm(
                self.num_heads, self.head_dim, float(config.qk_norm_eps)
            )
            self.k_norm = HeadRMSNorm(
                self.num_heads, self.head_dim, float(config.qk_norm_eps)
            )
        else:
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()
        self.rigidpe = DenseRigidPositionEncoding(
            representation=representation,
            num_heads=self.num_heads,
            head_dim=self.head_dim,
        )

    def project(
        self, inputs: Tensor, factors: PositionEncodingFactors
    ) -> tuple[Tensor, Tensor, Tensor]:
        (batch, sequence, channels) = inputs.shape
        qkv = self.qkv(inputs).reshape(
            batch, sequence, 3, self.num_heads, self.head_dim
        )
        (query, key, value) = qkv.unbind(dim=2)
        (query, key) = (self.q_norm(query), self.k_norm(key))
        return self.rigidpe.transform_qkv(
            query, key, value, factors, transform_value=self.vo_pe
        )

    def output(
        self, hidden: Tensor, factors: PositionEncodingFactors
    ) -> tuple[Tensor, Tensor]:
        if self.vo_pe:
            hidden = self.rigidpe(hidden, factors, "output")
        pre_projection = hidden.flatten(-2)
        content = self.proj_drop(self.proj(pre_projection))
        return (content, pre_projection)

    def forward(
        self, inputs: Tensor, factors: PositionEncodingFactors
    ) -> tuple[Tensor, Tensor]:
        (query, key, value) = self.project(inputs, factors)
        hidden = _attention(
            query,
            key,
            value,
            dropout_p=self.attn_drop if self.training else 0.0,
            backend=self.backend,
        )
        return self.output(hidden, factors)


class EncoderBlock(nn.Module):
    def __init__(
        self,
        source: nn.Module,
        config: DictConfig,
        *,
        representation: str | None = None,
        vo_pe: bool = True,
    ):
        super().__init__()
        self.norm1 = source.norm1
        self.attention = RigidAttention(
            source.attn, config, representation=representation, vo_pe=vo_pe
        )
        self.layer_scale1 = source.ls1
        self.drop_path1 = source.drop_path1
        self.norm2 = source.norm2
        self.fc1 = source.mlp.fc1
        self.activation = source.mlp.act
        self.mlp_drop = source.mlp.drop
        self.fc2 = source.mlp.fc2
        self.layer_scale2 = source.ls2
        self.drop_path2 = source.drop_path2
        self.rotation_update_tau = float(config.rotation_update_tau)
        self.translation_update_tau = float(config.translation_update_tau)
        if self.rotation_update_tau <= 0.0:
            raise ValueError("rotation_update_tau must be positive")
        if self.translation_update_tau <= 0.0:
            raise ValueError("translation_update_tau must be positive")
        hidden_dim = self.fc1.out_features
        embed_dim = self.fc2.out_features
        pose_input_dim = 12
        pose_output_dim = 6
        self.pose_to_hidden = nn.Linear(pose_input_dim, hidden_dim, bias=False)
        self.attention_pose = nn.Linear(embed_dim, pose_output_dim)
        self.mlp_pose = nn.Linear(hidden_dim, pose_output_dim)
        self.attention_pose_scale = nn.Parameter(torch.zeros(pose_output_dim))
        self.mlp_pose_scale = nn.Parameter(torch.zeros(pose_output_dim))
        nn.init.zeros_(self.pose_to_hidden.weight)
        for layer in (self.attention_pose, self.mlp_pose):
            nn.init.normal_(layer.weight, std=float(config.pose_head_init_std))
            nn.init.zeros_(layer.bias)

    def _update_pose(
        self, rotation: Tensor, center: Tensor, update: Tensor
    ) -> tuple[Tensor, Tensor]:
        return compose_local_pose_update(
            rotation,
            center,
            update,
            self.rotation_update_tau,
            self.translation_update_tau,
        )

    def _pose_features(self, rotation: Tensor, center: Tensor) -> Tensor:
        with torch.autocast(device_type=rotation.device.type, enabled=False):
            (rotation_f, center_f) = (rotation.float(), center.float())
            pose_matrix = torch.cat((rotation_f, center_f[..., None]), dim=-1)
            flattened = pose_matrix.flatten(-2)
            return flattened
            local_origin = -torch.einsum("...ji,...j->...i", rotation_f, center_f)
            return torch.cat((flattened, local_origin), dim=-1)

    def forward(
        self,
        content: Tensor,
        rotation: Tensor,
        center: Tensor,
        num_image_tokens: int,
        image_factors: PositionEncodingFactors,
        fixed_factors: PositionEncodingFactors | None = None,
        *,
        checkpointing: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if checkpointing:
            return checkpoint(
                self._forward,
                content,
                rotation,
                center,
                num_image_tokens,
                image_factors,
                fixed_factors,
                use_reentrant=False,
            )
        return self._forward(
            content, rotation, center, num_image_tokens, image_factors, fixed_factors
        )

    def _forward(
        self,
        content: Tensor,
        rotation: Tensor,
        center: Tensor,
        num_image_tokens: int,
        image_factors: PositionEncodingFactors,
        fixed_factors: PositionEncodingFactors | None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        factors = fixed_factors
        if factors is None:
            latent_factors = self.attention.rigidpe.prepare(
                rotation[:, num_image_tokens:], center[:, num_image_tokens:]
            )
            factors = self.attention.rigidpe.concatenate_factors(
                image_factors, latent_factors
            )
        (attention_content, pre_projection) = self.attention(
            self.norm1(content), factors
        )
        content = content + self.drop_path1(self.layer_scale1(attention_content))
        latent_slice = slice(num_image_tokens, None)
        attention_update = self.attention_pose(pre_projection[:, latent_slice])
        attention_update = attention_update * self.attention_pose_scale
        (latent_rotation, latent_center) = self._update_pose(
            rotation[:, latent_slice], center[:, latent_slice], attention_update
        )
        rotation = torch.cat((rotation[:, :num_image_tokens], latent_rotation), dim=1)
        center = torch.cat((center[:, :num_image_tokens], latent_center), dim=1)
        normalized = self.norm2(content)
        hidden = self.fc1(normalized)
        pose_features = self._pose_features(
            rotation[:, latent_slice], center[:, latent_slice]
        )
        hidden = torch.cat(
            (
                hidden[:, :num_image_tokens],
                hidden[:, latent_slice] + self.pose_to_hidden(pose_features),
            ),
            dim=1,
        )
        hidden = self.mlp_drop(self.activation(hidden))
        mlp_content = self.mlp_drop(self.fc2(hidden))
        content = content + self.drop_path2(self.layer_scale2(mlp_content))
        mlp_update = self.mlp_pose(hidden[:, latent_slice]) * self.mlp_pose_scale
        (latent_rotation, latent_center) = self._update_pose(
            rotation[:, latent_slice], center[:, latent_slice], mlp_update
        )
        rotation = torch.cat((rotation[:, :num_image_tokens], latent_rotation), dim=1)
        center = torch.cat((center[:, :num_image_tokens], latent_center), dim=1)
        return (content, rotation, center)


class RigidEncoder(nn.Module):
    def __init__(
        self,
        config: DictConfig,
        *,
        representation: str | None = None,
        output_dim: int | None = None,
        source_d_cam: bool = False,
        vo_pe: bool = True,
    ):
        super().__init__()
        source = _make_encoder_source(config)
        self.input_size = int(config.input_size)
        self.patch_size = int(config.patch_size)
        self.embed_dim = int(config.embed_dim)
        self.output_dim = self.embed_dim
        self.activation_checkpointing = bool(config.activation_checkpointing)
        self.pixel_center_offset = float(config.rigidpe.pixel_center_offset)
        self.patch_embed = source.patch_embed
        self.source_d_cam = source_d_cam
        if source_d_cam:
            add_source_direction_channels(self.patch_embed)
        (cls_position, patch_position) = _token_positions(
            source, self.input_size, self.embed_dim
        )
        self.cls_position = nn.Parameter(cls_position)
        self.patch_position = nn.Parameter(patch_position)
        self.cls_token = nn.Parameter(source.cls_token.detach().clone())
        self.num_register_tokens = int(source.num_register_tokens)
        expected_registers = int(
            config.get("num_register_tokens", self.num_register_tokens)
        )
        if self.num_register_tokens != expected_registers:
            raise RuntimeError(
                f"Backbone provides {self.num_register_tokens} register tokens, but config requests {expected_registers}"
            )
        self.register_tokens: nn.Parameter | None
        if source.register_tokens is None:
            self.register_tokens = None
        else:
            self.register_tokens = nn.Parameter(source.register_tokens.detach().clone())
        self.special_tokens_per_view = 1 + self.num_register_tokens
        self.tokens_per_view = (
            self.special_tokens_per_view + (self.input_size // self.patch_size) ** 2
        )
        self.blocks = nn.ModuleList(
            (
                EncoderBlock(block, config, representation=representation, vo_pe=vo_pe)
                for block in source.blocks
            )
        )
        self.norm = source.norm
        expected = int(config.latent.count)
        canonical_rotation = make_latent_canonical_rotations(expected)
        self.register_buffer(
            "latent_canonical_rotation", canonical_rotation, persistent=True
        )
        self.latent_content = nn.Parameter(torch.empty(1, expected, self.embed_dim))
        self.latent_pose_residual = nn.Parameter(torch.empty(1, expected, 6))
        nn.init.normal_(self.latent_content, std=float(config.latent.content_init_std))
        nn.init.normal_(
            self.latent_pose_residual[..., :3],
            std=float(config.latent.rotation_init_std),
        )
        nn.init.normal_(
            self.latent_pose_residual[..., 3:],
            std=float(config.latent.translation_init_std),
        )
        self._pretrained_parameter_ids = {
            id(parameter)
            for module in (self.patch_embed, self.blocks, self.norm)
            for parameter in module.parameters()
        }
        for parameter in (
            self.cls_token,
            self.cls_position,
            self.patch_position,
            self.register_tokens,
        ):
            if parameter is not None:
                self._pretrained_parameter_ids.add(id(parameter))
        for block in self.blocks:
            for name in ("pose_to_hidden", "attention_pose", "mlp_pose"):
                module = getattr(block, name, None)
                if module is not None:
                    self._pretrained_parameter_ids.difference_update(
                        (id(parameter) for parameter in module.parameters())
                    )
            for module in (
                block.attention.q_norm,
                block.attention.k_norm,
                block.attention.rigidpe,
            ):
                self._pretrained_parameter_ids.difference_update(
                    (id(parameter) for parameter in module.parameters())
                )
            self._pretrained_parameter_ids.discard(
                id(getattr(block, "attention_pose_scale", None))
            )
            self._pretrained_parameter_ids.discard(
                id(getattr(block, "mlp_pose_scale", None))
            )

    def pretrained_parameters(self) -> list[nn.Parameter]:
        return [
            parameter
            for parameter in self.parameters()
            if id(parameter) in self._pretrained_parameter_ids
        ]

    def new_parameters(self) -> list[nn.Parameter]:
        return [
            parameter
            for parameter in self.parameters()
            if id(parameter) not in self._pretrained_parameter_ids
        ]

    def forward(self, images: Tensor, camera: dict[str, Tensor]) -> dict[str, Tensor]:
        (batch, views) = images.shape[:2]
        patches_per_view = (self.input_size // self.patch_size) ** 2
        if self.source_d_cam:
            directions = local_direction_map(
                camera["focal"], self.input_size, self.pixel_center_offset
            )
            images = torch.cat((images, directions.to(images.dtype)), dim=2)
        patches = self.patch_embed(images.flatten(0, 1))
        patches = patches + self.patch_position.to(dtype=patches.dtype)
        patches = patches.reshape(batch, views, patches_per_view, self.embed_dim)
        cls = (self.cls_token + self.cls_position).to(dtype=patches.dtype)
        cls = cls[:, None].expand(batch, views, -1, -1)
        if self.register_tokens is None:
            registers = patches[:, :, :0]
        else:
            registers = self.register_tokens.to(dtype=patches.dtype).expand(
                batch, views, -1, -1
            )
        image_content = torch.cat((cls, registers, patches), dim=2)
        image_content = image_content.reshape(
            batch, views * self.tokens_per_view, self.embed_dim
        )
        (_, patch_rotation, patch_center) = patch_rays_and_poses(
            camera["rotation"],
            camera["center"],
            camera["focal"],
            image_size=self.input_size,
            patch_size=self.patch_size,
            pixel_center_offset=self.pixel_center_offset,
        )
        special_rotation = (
            camera["rotation"]
            .float()
            .unsqueeze(2)
            .expand(-1, -1, self.special_tokens_per_view, -1, -1)
        )
        special_center = (
            camera["center"]
            .float()
            .unsqueeze(2)
            .expand(-1, -1, self.special_tokens_per_view, -1)
        )
        image_rotation = torch.cat((special_rotation, patch_rotation), dim=2).flatten(
            1, 2
        )
        image_center = torch.cat((special_center, patch_center), dim=2).flatten(1, 2)
        with torch.autocast(device_type=images.device.type, enabled=False):
            latent_rotation = self.latent_canonical_rotation.float() @ so3_exp_map(
                self.latent_pose_residual[..., :3]
            )
            latent_center = self.latent_pose_residual[..., 3:].float()
        (layer_rotations, layer_centers) = (latent_rotation, latent_center)
        latent_rotation = latent_rotation.expand(batch, -1, -1, -1)
        latent_center = latent_center.expand(batch, -1, -1)
        latent_content = self.latent_content.expand(batch, -1, -1).to(
            dtype=patches.dtype
        )
        content = torch.cat((image_content, latent_content), dim=1)
        rotation = torch.cat((image_rotation, latent_rotation), dim=1)
        center = torch.cat((image_center, latent_center), dim=1)
        num_image_tokens = views * self.tokens_per_view
        image_factors = self.blocks[0].attention.rigidpe.prepare(
            image_rotation, image_center
        )
        fixed_factors = None
        for index, block in enumerate(self.blocks):
            if (
                self.activation_checkpointing
                and self.training
                and torch.is_grad_enabled()
            ):
                (content, rotation, center) = block(
                    content,
                    rotation,
                    center,
                    num_image_tokens,
                    image_factors,
                    fixed_factors,
                    checkpointing=True,
                )
            else:
                (content, rotation, center) = block(
                    content,
                    rotation,
                    center,
                    num_image_tokens,
                    image_factors,
                    fixed_factors,
                )
        return {
            "content": self.norm(content[:, num_image_tokens:]),
            "rotation": rotation[:, num_image_tokens:],
            "center": center[:, num_image_tokens:],
        }


class DecoderBlock(nn.Module):
    def __init__(
        self,
        source: nn.Module,
        config: DictConfig,
        *,
        representation: str | None = None,
        vo_pe: bool = True,
    ):
        super().__init__()
        self.norm1 = source.norm1
        self.attention = RigidAttention(
            source.attn, config, representation=representation, vo_pe=vo_pe
        )
        self.layer_scale1 = source.ls1
        self.drop_path1 = source.drop_path1
        self.norm2 = source.norm2
        self.mlp = source.mlp
        self.layer_scale2 = source.ls2
        self.drop_path2 = source.drop_path2
        self.attention_pattern = str(
            config.get("attention_pattern", "independent")
        ).lower()
        if self.attention_pattern not in {"independent", "block", "full"}:
            raise ValueError(
                f"Unknown decoder attention pattern: {self.attention_pattern}"
            )

    def forward(
        self,
        targets: Tensor,
        latent: Tensor,
        factors: PositionEncodingFactors,
        *,
        checkpointing: bool = False,
    ) -> tuple[Tensor, Tensor]:
        if checkpointing:
            return checkpoint(
                self._forward, targets, latent, factors, use_reentrant=False
            )
        return self._forward(targets, latent, factors)

    def _forward(
        self, targets: Tensor, latent: Tensor, factors: PositionEncodingFactors
    ) -> tuple[Tensor, Tensor]:
        (batch, target_views, patches, channels) = targets.shape
        target_flat = targets.flatten(1, 2)
        content = torch.cat((target_flat, latent), dim=1)
        (query, key, value) = self.attention.project(self.norm1(content), factors)
        target_count = target_views * patches
        dropout_p = self.attention.attn_drop if self.training else 0.0
        pre_projection = _attention(
            query, key, value, dropout_p=dropout_p, backend=self.attention.backend
        )
        (attention_content, _) = self.attention.output(pre_projection, factors)
        content = content + self.drop_path1(self.layer_scale1(attention_content))
        content = content + self.drop_path2(
            self.layer_scale2(self.mlp(self.norm2(content)))
        )
        return (
            content[:, :target_count].reshape(batch, target_views, patches, channels),
            content[:, target_count:],
        )


class RigidDecoder(nn.Module):
    def __init__(
        self,
        config: DictConfig,
        encoder_dim: int,
        *,
        representation: str | None = None,
        vo_pe: bool = True,
    ):
        super().__init__()
        source = _make_decoder_source(config)
        self.input_size = int(config.input_size)
        self.patch_size = int(config.patch_size)
        self.embed_dim = int(config.embed_dim)
        self.attention_pattern = str(
            config.get("attention_pattern", "independent")
        ).lower()
        self.activation_checkpointing = bool(config.activation_checkpointing)
        self.pixel_center_offset = float(config.rigidpe.pixel_center_offset)
        self.patch_embed = source.patch_embed
        (_, patch_position) = _token_positions(source, self.input_size, self.embed_dim)
        self.patch_position = nn.Parameter(patch_position)
        self.latent_embed: nn.Linear | None
        if int(encoder_dim) == self.embed_dim:
            self.latent_embed = None
        else:
            self.latent_embed = nn.Linear(int(encoder_dim), self.embed_dim, bias=True)
            nn.init.orthogonal_(self.latent_embed.weight)
            nn.init.zeros_(self.latent_embed.bias)
        self.blocks = nn.ModuleList(
            (
                DecoderBlock(block, config, representation=representation, vo_pe=vo_pe)
                for block in source.blocks
            )
        )
        self.norm = source.norm
        self.head = nn.Linear(self.embed_dim, self.patch_size * self.patch_size * 3)
        nn.init.trunc_normal_(self.head.weight, std=float(config.head_init_std))
        nn.init.zeros_(self.head.bias)

    def forward(self, latent: dict[str, Tensor], camera: dict[str, Tensor]) -> Tensor:
        (batch, target_views) = camera["focal"].shape[:2]
        directions = local_direction_map(
            camera["focal"], self.input_size, self.pixel_center_offset
        )
        targets = self.patch_embed(directions.flatten(0, 1))
        targets = targets + self.patch_position.to(dtype=targets.dtype)
        targets = targets.reshape(batch, target_views, -1, self.embed_dim)
        (_, target_rotation, target_center) = patch_rays_and_poses(
            camera["rotation"],
            camera["center"],
            camera["focal"],
            image_size=self.input_size,
            patch_size=self.patch_size,
            pixel_center_offset=self.pixel_center_offset,
        )
        target_rotation = target_rotation.float()
        target_center = target_center.float()
        latent_content = (
            latent["content"]
            if self.latent_embed is None
            else self.latent_embed(latent["content"])
        )
        latent_rotation = latent["rotation"].float()
        latent_center = latent["center"].float()
        rigidpe = self.blocks[0].attention.rigidpe
        factors = None
        if self.attention_pattern == "independent":
            latent_factors = rigidpe.prepare(latent_rotation, latent_center)
            target_factors = rigidpe.prepare(
                target_rotation.flatten(1, 2), target_center.flatten(1, 2)
            )
            target_factors = target_factors.map_tensors(
                lambda x: x.reshape(batch * target_views, -1, *x.shape[2:])
            )
            latent_factors = latent_factors.map_tensors(
                lambda x: x.repeat_interleave(target_views, dim=0)
            )
            factors = rigidpe.concatenate_factors(target_factors, latent_factors)
        if self.attention_pattern == "independent":
            targets = targets.flatten(0, 1).unsqueeze(1)
            target_rotation = target_rotation.flatten(0, 1).unsqueeze(1)
            target_center = target_center.flatten(0, 1).unsqueeze(1)
            latent_content = latent_content.repeat_interleave(target_views, dim=0)
            latent_rotation = latent_rotation.repeat_interleave(target_views, dim=0)
            latent_center = latent_center.repeat_interleave(target_views, dim=0)
        if factors is None:
            rotation = torch.cat(
                (target_rotation.flatten(1, 2), latent_rotation), dim=1
            )
            center = torch.cat((target_center.flatten(1, 2), latent_center), dim=1)
            factors = rigidpe.prepare(rotation, center)
        for block in self.blocks:
            if (
                self.activation_checkpointing
                and self.training
                and torch.is_grad_enabled()
            ):
                (targets, latent_content) = block(
                    targets, latent_content, factors, checkpointing=True
                )
            else:
                (targets, latent_content) = block(targets, latent_content, factors)
        patches = torch.sigmoid(self.head(self.norm(targets)))
        grid = self.input_size // self.patch_size
        images = patches.reshape(
            batch, target_views, grid, grid, self.patch_size, self.patch_size, 3
        )
        images = images.permute(0, 1, 6, 2, 4, 3, 5).reshape(
            batch, target_views, 3, self.input_size, self.input_size
        )
        return images


class RigidPEReconstructionModel(nn.Module):
    def __init__(self, config: DictConfig, canonical_focal_px: float | Sequence[float]):
        super().__init__()
        self.register_buffer(
            "dino_mean",
            torch.tensor(config.normalization.mean).view(1, 1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "dino_std",
            torch.tensor(config.normalization.std).view(1, 1, 3, 1, 1),
            persistent=False,
        )
        self.use_gt_camera = bool(config.get("use_gt_camera", False))
        self.camera_estimator = (
            None
            if self.use_gt_camera
            else CameraEstimator(config.camera_estimator, canonical_focal_px)
        )
        self.encoder = RigidEncoder(
            config.encoder,
            representation=config.rigidpe.get("representation", None),
            output_dim=int(config.decoder.embed_dim),
            source_d_cam=bool(config.rigidpe.get("source_d_cam", False)),
            vo_pe=bool(config.rigidpe.get("vo_pe", True)),
        )
        self.decoder = RigidDecoder(
            config.decoder,
            self.encoder.output_dim,
            representation=config.rigidpe.get("representation", None),
            vo_pe=bool(config.rigidpe.get("vo_pe", True)),
        )

    def normalize_dino(self, images: Tensor) -> Tensor:
        return (images - self.dino_mean.to(dtype=images.dtype)) / self.dino_std.to(
            dtype=images.dtype
        )

    def get_camera(
        self, normalized: Tensor, gt_camera: dict[str, Tensor] | None
    ) -> dict[str, Tensor]:
        if self.use_gt_camera:
            return require_gt_camera(gt_camera, normalized)
        return self.camera_estimator(normalized)["camera"]

    @staticmethod
    def _select(camera: dict[str, Tensor], indices: Tensor) -> dict[str, Tensor]:
        batch = indices.shape[0]
        return {
            key: torch.gather(
                value,
                1,
                indices.reshape(batch, -1, *[1] * (value.ndim - 2)).expand(
                    batch, indices.shape[1], *value.shape[2:]
                ),
            )
            for (key, value) in camera.items()
            if torch.is_tensor(value) and value.ndim >= 2 and (value.shape[0] == batch)
        }

    def forward(
        self,
        images: Tensor,
        source_indices: Tensor,
        target_indices: Tensor,
        num_union_views: Tensor | None = None,
        gt_camera: dict[str, Tensor] | None = None,
    ) -> dict[str, Any]:
        normalized = self.normalize_dino(images)
        if num_union_views is not None:
            counts = num_union_views.to(
                device=normalized.device, dtype=torch.int64
            ).reshape(-1)
            if counts.numel() != normalized.shape[0] or not bool(
                torch.all(counts == normalized.shape[1])
            ):
                raise RuntimeError(
                    f"Camera estimator requires one shared Nu={normalized.shape[1]}, got {counts.tolist()}"
                )
        camera = self.get_camera(normalized, gt_camera)
        assert isinstance(camera, dict)
        reconstruction_camera = camera
        source_camera = self._select(reconstruction_camera, source_indices)
        target_camera = self._select(reconstruction_camera, target_indices)
        source_images = torch.gather(
            normalized,
            1,
            source_indices[..., None, None, None].expand(-1, -1, *normalized.shape[2:]),
        )
        latent = self.encoder(source_images, source_camera)
        reconstruction = self.decoder(latent, target_camera)
        return {
            "images": reconstruction,
            "camera": camera,
            "uses_gt_camera": self.use_gt_camera,
            "reconstruction_camera": reconstruction_camera,
            "source_camera": source_camera,
            "target_camera": target_camera,
            "latent": latent,
        }

    def optimizer_parameter_groups(self, weight_decay: float) -> list[dict[str, Any]]:
        """Cross provenance LR groups with explicit decay/no-decay groups."""
        pretrained_ids = {
            id(parameter) for parameter in self.encoder.pretrained_parameters()
        }
        grouped: dict[tuple[str, bool], list[nn.Parameter]] = {
            ("encoder_pretrained", True): [],
            ("encoder_pretrained", False): [],
            ("new", True): [],
            ("new", False): [],
        }
        names_by_id: dict[int, str] = {}
        for name, parameter in self.named_parameters():
            if not parameter.requires_grad:
                continue
            parameter_id = id(parameter)
            names_by_id[parameter_id] = name
            lr_group = "encoder_pretrained" if parameter_id in pretrained_ids else "new"
            grouped[
                lr_group,
                uses_weight_decay(
                    name,
                    additional_no_decay_names=("encoder.latent_pose_residual",),
                    additional_no_decay_suffixes=(
                        ".attention_pose_scale",
                        ".mlp_pose_scale",
                    ),
                ),
            ].append(parameter)
        groups = []
        for lr_group in ("encoder_pretrained", "new"):
            for uses_decay in (True, False):
                suffix = "decay" if uses_decay else "no_decay"
                groups.append(
                    {
                        "params": grouped[lr_group, uses_decay],
                        "group_name": f"{lr_group}_{suffix}",
                        "lr_group": lr_group,
                        "weight_decay": float(weight_decay) if uses_decay else 0.0,
                    }
                )
        trainable = [
            parameter for parameter in self.parameters() if parameter.requires_grad
        ]
        assigned = [parameter for group in groups for parameter in group["params"]]
        if len(assigned) != len(trainable) or len(
            {id(parameter) for parameter in assigned}
        ) != len(trainable):
            raise RuntimeError(
                "Optimizer parameter grouping is incomplete or duplicated"
            )
        requested_no_decay = {
            "encoder.latent_pose_residual",
            *(
                name
                for name in names_by_id.values()
                if name.endswith((".attention_pose_scale", ".mlp_pose_scale"))
            ),
        }
        no_decay_ids = {
            id(parameter)
            for group in groups
            if float(group["weight_decay"]) == 0.0
            for parameter in group["params"]
        }
        missing = sorted(
            (
                name
                for (parameter_id, name) in names_by_id.items()
                if name in requested_no_decay and parameter_id not in no_decay_ids
            )
        )
        if missing:
            raise RuntimeError(
                f"RigidPE pose parameters unexpectedly use weight decay: {missing}"
            )
        return groups

    def pose_scale_statistics(self) -> dict[str, Tensor]:
        values = {
            "latent_center_rms": self.encoder.latent_pose_residual[..., 3:]
            .square()
            .mean()
            .sqrt(),
            "latent_rotation_vector_rms": self.encoder.latent_pose_residual[..., :3]
            .square()
            .mean()
            .sqrt(),
        }
        for index, block in enumerate(self.encoder.blocks):
            for branch in ("attention", "mlp"):
                gate = getattr(block, f"{branch}_pose_scale", None)
                if gate is not None:
                    values[f"encoder_block_{index:02d}_{branch}_pose_gate_rms"] = (
                        gate.square().mean().sqrt()
                    )
        return values


def build_reconstruction_model(
    config: DictConfig, canonical_focal_px: float | Sequence[float]
) -> RigidPEReconstructionModel:
    architecture = str(
        config.get("reconstruction_architecture", "encoder_decoder")
    ).lower()
    if architecture == "decoder_only":
        from .decoder_only_rec import DecoderOnlyReconstructionModel

        return DecoderOnlyReconstructionModel(config, canonical_focal_px)
    if architecture != "encoder_decoder":
        raise ValueError(f"Unsupported reconstruction architecture: {architecture!r}")
    variant = str(config.get("reconstruction_variant", "rigidpe")).lower()
    if variant == "rigidpe":
        return RigidPEReconstructionModel(config, canonical_focal_px)
    if variant == "plucker":
        from .plucker_rec import PluckerReconstructionModel

        return PluckerReconstructionModel(config, canonical_focal_px)
    if variant == "sinusoidal":
        from .sinusoidal_rec import SinusoidalReconstructionModel

        return SinusoidalReconstructionModel(config, canonical_focal_px)
    if variant == "rope2d":
        from .rope2d_rec import Rope2DReconstructionModel

        return Rope2DReconstructionModel(config, canonical_focal_px)
    raise ValueError(f"Unsupported reconstruction variant: {variant!r}")
