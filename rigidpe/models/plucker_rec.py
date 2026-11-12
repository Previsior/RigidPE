from __future__ import annotations
from typing import Sequence
import torch
from omegaconf import DictConfig
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint
from .camera_estimator import CameraEstimator, HeadRMSNorm
from .geometry import lift_to_plucker_rays
from .rec import (
    RigidPEReconstructionModel,
    _attention,
    _make_decoder_source,
    _make_encoder_source,
    _token_positions,
)


class PluckerAttention(nn.Module):
    """Content attention with QK-Norm and no positional Q/K transform."""

    def __init__(self, source: nn.Module, config: DictConfig):
        super().__init__()
        self.qkv = source.qkv
        self.proj = source.proj
        self.proj_drop = source.proj_drop
        self.attn_drop = float(source.attn_drop)
        self.num_heads = int(config.num_heads)
        self.head_dim = int(config.embed_dim) // self.num_heads
        self.backend = str(config.attention_backend).lower()
        if bool(config.qk_norm):
            self.q_norm: nn.Module = HeadRMSNorm(
                self.num_heads, self.head_dim, float(config.qk_norm_eps)
            )
            self.k_norm: nn.Module = HeadRMSNorm(
                self.num_heads, self.head_dim, float(config.qk_norm_eps)
            )
        else:
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()

    def project(self, inputs: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        (batch, sequence, channels) = inputs.shape
        qkv = self.qkv(inputs).reshape(
            batch, sequence, 3, self.num_heads, self.head_dim
        )
        (query, key, value) = qkv.unbind(dim=2)
        return (self.q_norm(query), self.k_norm(key), value)

    def forward(self, inputs: Tensor) -> Tensor:
        (query, key, value) = self.project(inputs)
        hidden = _attention(
            query,
            key,
            value,
            dropout_p=self.attn_drop if self.training else 0.0,
            backend=self.backend,
        )
        return self.proj_drop(self.proj(hidden.flatten(-2)))


class PluckerEncoderBlock(nn.Module):
    def __init__(self, source: nn.Module, config: DictConfig):
        super().__init__()
        self.norm1 = source.norm1
        self.attention = PluckerAttention(source.attn, config)
        self.layer_scale1 = source.ls1
        self.drop_path1 = source.drop_path1
        self.norm2 = source.norm2
        self.mlp = source.mlp
        self.layer_scale2 = source.ls2
        self.drop_path2 = source.drop_path2

    def forward(self, content: Tensor, *, checkpointing: bool = False) -> Tensor:
        if checkpointing:
            return checkpoint(self._forward, content, use_reentrant=False)
        return self._forward(content)

    def _forward(self, content: Tensor) -> Tensor:
        attention = self.attention(self.norm1(content))
        content = content + self.drop_path1(self.layer_scale1(attention))
        mlp = self.mlp(self.norm2(content))
        return content + self.drop_path2(self.layer_scale2(mlp))


def _dense_plucker(camera: dict[str, Tensor], image_size: int, offset: float) -> Tensor:
    device_type = camera["rotation"].device.type
    with torch.autocast(device_type=device_type, enabled=False):
        return lift_to_plucker_rays(
            camera["rotation"],
            camera["center"],
            camera["focal"],
            image_size,
            image_size,
            offset,
        )


class PluckerEncoder(nn.Module):
    def __init__(self, config: DictConfig):
        super().__init__()
        source = _make_encoder_source(config)
        self.input_size = int(config.input_size)
        self.patch_size = int(config.patch_size)
        self.embed_dim = int(config.embed_dim)
        self.activation_checkpointing = bool(config.activation_checkpointing)
        self.pixel_center_offset = float(config.rigidpe.pixel_center_offset)
        self.patch_embed = source.patch_embed
        source_projection = self.patch_embed.proj
        if not isinstance(source_projection, nn.Conv2d):
            raise TypeError(
                f"Expected DINO patch projection to be Conv2d, got {type(source_projection).__name__}"
            )
        if source_projection.in_channels != 3 or source_projection.groups != 1:
            raise ValueError(
                "Plucker patchify expansion requires a standard three-channel DINO Conv2d"
            )
        expanded_projection = nn.Conv2d(
            9,
            source_projection.out_channels,
            kernel_size=source_projection.kernel_size,
            stride=source_projection.stride,
            padding=source_projection.padding,
            dilation=source_projection.dilation,
            groups=source_projection.groups,
            bias=source_projection.bias is not None,
            padding_mode=source_projection.padding_mode,
        )
        with torch.no_grad():
            expanded_projection.weight[:, :3].copy_(source_projection.weight)
            expanded_projection.weight[:, 3:].zero_()
            if source_projection.bias is not None:
                assert expanded_projection.bias is not None
                expanded_projection.bias.copy_(source_projection.bias)
        self.patch_embed.proj = expanded_projection
        self.patch_embed.in_chans = 9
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
            (PluckerEncoderBlock(block, config) for block in source.blocks)
        )
        self.norm = source.norm
        self.latent_content = nn.Parameter(
            torch.empty(1, int(config.latent.count), self.embed_dim)
        )
        nn.init.normal_(self.latent_content, std=float(config.latent.content_init_std))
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
            for module in (block.attention.q_norm, block.attention.k_norm):
                self._pretrained_parameter_ids.difference_update(
                    (id(parameter) for parameter in module.parameters())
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
        plucker = _dense_plucker(camera, self.input_size, self.pixel_center_offset)
        patch_input = torch.cat((images, plucker.to(dtype=images.dtype)), dim=2)
        patches = self.patch_embed(patch_input.flatten(0, 1))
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
        latent_content = self.latent_content.expand(batch, -1, -1).to(
            dtype=patches.dtype
        )
        num_image_tokens = image_content.shape[1]
        content = torch.cat((image_content, latent_content), dim=1)
        for block in self.blocks:
            if (
                self.activation_checkpointing
                and self.training
                and torch.is_grad_enabled()
            ):
                content = block(content, checkpointing=True)
            else:
                content = block(content)
        return {"content": self.norm(content[:, num_image_tokens:])}


class PluckerDecoderBlock(nn.Module):
    def __init__(self, source: nn.Module, config: DictConfig):
        super().__init__()
        self.norm1 = source.norm1
        self.attention = PluckerAttention(source.attn, config)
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
        self, targets: Tensor, latent: Tensor, *, checkpointing: bool = False
    ) -> tuple[Tensor, Tensor]:
        if checkpointing:
            return checkpoint(self._forward, targets, latent, use_reentrant=False)
        return self._forward(targets, latent)

    def _forward(self, targets: Tensor, latent: Tensor) -> tuple[Tensor, Tensor]:
        (batch, target_views, patches, channels) = targets.shape
        target_flat = targets.flatten(1, 2)
        content = torch.cat((target_flat, latent), dim=1)
        (query, key, value) = self.attention.project(self.norm1(content))
        target_count = target_views * patches
        dropout_p = self.attention.attn_drop if self.training else 0.0
        if self.attention_pattern in {"independent", "full"}:
            pre_projection = _attention(
                query, key, value, dropout_p=dropout_p, backend=self.attention.backend
            )
        else:
            (target_q, latent_q) = (query[:, :target_count], query[:, target_count:])
            (target_k, latent_k) = (key[:, :target_count], key[:, target_count:])
            (target_v, latent_v) = (value[:, :target_count], value[:, target_count:])
            target_q = target_q.reshape(
                batch, target_views, patches, *target_q.shape[-2:]
            )
            target_k = target_k.reshape(
                batch, target_views, patches, *target_k.shape[-2:]
            )
            target_v = target_v.reshape(
                batch, target_views, patches, *target_v.shape[-2:]
            )
            target_outputs = [
                _attention(
                    target_q[:, view],
                    torch.cat((target_k[:, view], latent_k), dim=1),
                    torch.cat((target_v[:, view], latent_v), dim=1),
                    dropout_p=dropout_p,
                    backend=self.attention.backend,
                )
                for view in range(target_views)
            ]
            target_output = torch.stack(target_outputs, dim=1).flatten(1, 2)
            latent_output = _attention(
                latent_q,
                key,
                value,
                dropout_p=dropout_p,
                backend=self.attention.backend,
            )
            pre_projection = torch.cat((target_output, latent_output), dim=1)
        attention = self.attention.proj_drop(
            self.attention.proj(pre_projection.flatten(-2))
        )
        content = content + self.drop_path1(self.layer_scale1(attention))
        mlp = self.mlp(self.norm2(content))
        content = content + self.drop_path2(self.layer_scale2(mlp))
        return (
            content[:, :target_count].reshape(batch, target_views, patches, channels),
            content[:, target_count:],
        )


class PluckerDecoder(nn.Module):
    def __init__(
        self, config: DictConfig, encoder_dim: int, plucker_config: DictConfig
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
        (_, patch_position) = _token_positions(source, self.input_size, self.embed_dim)
        self.patch_position = nn.Parameter(patch_position)
        self.plucker_patch_embed = nn.Conv2d(
            6,
            self.embed_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            bias=True,
        )
        nn.init.trunc_normal_(
            self.plucker_patch_embed.weight, std=float(plucker_config.patch_init_std)
        )
        nn.init.zeros_(self.plucker_patch_embed.bias)
        if int(encoder_dim) == self.embed_dim:
            self.latent_embed: nn.Linear | None = None
        else:
            self.latent_embed = nn.Linear(int(encoder_dim), self.embed_dim, bias=True)
            nn.init.orthogonal_(self.latent_embed.weight)
            nn.init.zeros_(self.latent_embed.bias)
        self.blocks = nn.ModuleList(
            (PluckerDecoderBlock(block, config) for block in source.blocks)
        )
        self.norm = source.norm
        self.head = nn.Linear(self.embed_dim, self.patch_size * self.patch_size * 3)
        nn.init.trunc_normal_(self.head.weight, std=float(config.head_init_std))
        nn.init.zeros_(self.head.bias)

    def forward(self, latent: dict[str, Tensor], camera: dict[str, Tensor]) -> Tensor:
        (batch, target_views) = camera["focal"].shape[:2]
        plucker = _dense_plucker(camera, self.input_size, self.pixel_center_offset)
        targets = self.plucker_patch_embed(plucker.flatten(0, 1))
        targets = targets.flatten(2).transpose(1, 2)
        targets = targets + self.patch_position.to(dtype=targets.dtype)
        targets = targets.reshape(batch, target_views, -1, self.embed_dim)
        latent_content = (
            latent["content"]
            if self.latent_embed is None
            else self.latent_embed(latent["content"])
        )
        if self.attention_pattern == "independent":
            targets = targets.flatten(0, 1).unsqueeze(1)
            latent_content = latent_content.repeat_interleave(target_views, dim=0)
        for block in self.blocks:
            if (
                self.activation_checkpointing
                and self.training
                and torch.is_grad_enabled()
            ):
                (targets, latent_content) = block(
                    targets, latent_content, checkpointing=True
                )
            else:
                (targets, latent_content) = block(targets, latent_content)
        patches = torch.sigmoid(self.head(self.norm(targets)))
        grid = self.input_size // self.patch_size
        images = patches.reshape(
            batch, target_views, grid, grid, self.patch_size, self.patch_size, 3
        )
        return images.permute(0, 1, 6, 2, 4, 3, 5).reshape(
            batch, target_views, 3, self.input_size, self.input_size
        )


class PluckerReconstructionModel(RigidPEReconstructionModel):
    """Reconstruction baseline with input pluckers and no attention RigidPE."""

    def __init__(self, config: DictConfig, canonical_focal_px: float | Sequence[float]):
        nn.Module.__init__(self)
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
        self.encoder = PluckerEncoder(config.encoder)
        self.decoder = PluckerDecoder(
            config.decoder, int(config.encoder.embed_dim), config.plucker_baseline
        )

    def pose_scale_statistics(self) -> dict[str, Tensor]:
        return {}
