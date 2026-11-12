from __future__ import annotations
import math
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
from .geometry import compose_c2w, rotation_6d_to_matrix
from .rigid_position import (
    DenseRigidPositionEncoding,
    DenseRigidPositionEncodingFactors,
    patch_rays_and_poses,
)


def _focal_values(value: float | Sequence[float], axes: int) -> tuple[float, ...]:
    if isinstance(value, (int, float)):
        values = (float(value),) * axes
    else:
        values = tuple((float(item) for item in value))
    if len(values) != axes or any((item <= 0.0 for item in values)):
        raise ValueError(
            f"Expected {axes} positive canonical focal values, got {values}"
        )
    return values


def _interpolated_token_positions(
    source: DinoVisionTransformer, input_size: int, embed_dim: int
) -> tuple[Tensor, Tensor]:
    """Return compact CLS and patch positions at the configured resolution."""
    with torch.no_grad():
        dummy = torch.zeros(1, (input_size // source.patch_size) ** 2 + 1, embed_dim)
        position = source.interpolate_pos_encoding(dummy, input_size, input_size)
    cls = position[:, :1]
    patches = position[:, 1:]
    return (
        cls.reshape(-1).clone().reshape(cls.shape),
        patches.reshape(-1).clone().reshape(patches.shape),
    )


def _sincos_1d(positions: Tensor, embed_dim: int, temperature: float) -> Tensor:
    if embed_dim % 2:
        raise ValueError(f"1D sin-cos dimension must be even, got {embed_dim}")
    half = embed_dim // 2
    frequencies = torch.pow(
        torch.tensor(float(temperature), dtype=torch.float32, device=positions.device),
        -torch.arange(half, dtype=torch.float32, device=positions.device) / float(half),
    )
    angles = positions.float().reshape(-1, 1) * frequencies.reshape(1, -1)
    return torch.cat((angles.sin(), angles.cos()), dim=-1)


def _sincos_2d(height: int, width: int, embed_dim: int, temperature: float) -> Tensor:
    if embed_dim % 4:
        raise ValueError(
            f"2D sin-cos dimension must be divisible by four, got {embed_dim}"
        )
    (y, x) = torch.meshgrid(
        torch.arange(height, dtype=torch.float32),
        torch.arange(width, dtype=torch.float32),
        indexing="ij",
    )
    return torch.cat(
        (
            _sincos_1d(y.reshape(-1), embed_dim // 2, temperature),
            _sincos_1d(x.reshape(-1), embed_dim // 2, temperature),
        ),
        dim=-1,
    )


def _position_mlp(embed_dim: int, init_std: float) -> nn.Sequential:
    module = nn.Sequential(
        nn.Linear(embed_dim, embed_dim), nn.SiLU(), nn.Linear(embed_dim, embed_dim)
    )
    for layer in module.modules():
        if isinstance(layer, nn.Linear):
            nn.init.normal_(layer.weight, mean=0.0, std=float(init_std))
            nn.init.zeros_(layer.bias)
    return module


class HeadRMSNorm(nn.Module):
    """RMSNorm with an independent affine vector for every attention head."""

    def __init__(self, num_heads: int, head_dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(int(num_heads), int(head_dim)))
        self.eps = float(eps)

    def forward(self, values: Tensor) -> Tensor:
        source_dtype = values.dtype
        with torch.autocast(device_type=values.device.type, enabled=False):
            values_f = values.float()
            normalized = values_f * torch.rsqrt(
                values_f.square().mean(dim=-1, keepdim=True) + self.eps
            )
        return normalized.to(dtype=source_dtype) * self.weight.to(dtype=source_dtype)


class CameraDecoder(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        config: DictConfig,
        canonical_focal_px: float | Sequence[float],
    ):
        super().__init__()
        hidden_dim = int(config.hidden_dim)
        self.focal_axes = int(config.focal_axes)
        output_dim = 6 + 3 + self.focal_axes
        self.rotation_eps = float(config.rotation_eps)
        self.focal_log_residual_limit = float(config.focal_log_residual_limit)
        if (
            not math.isfinite(self.focal_log_residual_limit)
            or self.focal_log_residual_limit <= 0.0
        ):
            raise ValueError("focal_log_residual_limit must be finite and positive")
        self.activation = nn.SiLU()
        self.linear1 = nn.Linear(embed_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, output_dim)
        self.linear3 = None
        nn.init.normal_(
            self.linear1.weight, mean=0.0, std=float(config.hidden_init_std)
        )
        nn.init.zeros_(self.linear1.bias)
        nn.init.normal_(
            self.linear2.weight, mean=0.0, std=float(config.output_init_std)
        )
        nn.init.zeros_(self.linear2.bias)
        focal = _focal_values(canonical_focal_px, self.focal_axes)
        canonical_rotation = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        canonical = torch.tensor(
            canonical_rotation + [0.0, 0.0, 0.0] + [math.log(value) for value in focal],
            dtype=torch.float32,
        )
        self.register_buffer("canonical_camera", canonical, persistent=True)

    def forward(self, camera_token: Tensor) -> dict[str, Tensor]:
        device_type = camera_token.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            token = camera_token.float()
            hidden = self.activation(self.linear1(token))
            residual = self.linear2(hidden)
            center_start = 6
            rotation_parameters = (
                residual[..., :center_start] + self.canonical_camera[:center_start]
            )
            center = (
                residual[..., center_start : center_start + 3]
                + self.canonical_camera[center_start : center_start + 3]
            )
            raw_log_focal_residual = residual[..., center_start + 3 :]
            bounded_log_focal_residual = self.focal_log_residual_limit * torch.tanh(
                raw_log_focal_residual / self.focal_log_residual_limit
            )
            log_focal = (
                self.canonical_camera[center_start + 3 :] + bounded_log_focal_residual
            )
            rotation = rotation_6d_to_matrix(rotation_parameters, eps=self.rotation_eps)
            focal = torch.exp(log_focal)
            c2w = compose_c2w(rotation, center)
        result = {
            "rotation": rotation,
            "center": center,
            "log_focal": log_focal,
            "focal": focal,
            "c2w": c2w,
        }
        representation_key = "rotation_6d"
        result[representation_key] = rotation_parameters
        return result

    def from_tokens(self, tokens: Tensor, num_special_tokens: int) -> dict[str, Tensor]:
        return self(tokens[..., 0, :])


class CameraAttention(nn.Module):
    def __init__(
        self,
        source: nn.Module,
        num_heads: int,
        backend: str,
        *,
        qk_norm: bool = False,
        qk_norm_eps: float = 1e-05,
    ):
        super().__init__()
        self.qkv = source.qkv
        self.proj = source.proj
        self.proj_drop = source.proj_drop
        self.attn_drop = float(source.attn_drop)
        self.num_heads = int(num_heads)
        self.head_dim = int(source.qkv.out_features) // (3 * self.num_heads)
        if qk_norm:
            self.q_norm: nn.Module = HeadRMSNorm(
                self.num_heads, self.head_dim, float(qk_norm_eps)
            )
            self.k_norm: nn.Module = HeadRMSNorm(
                self.num_heads, self.head_dim, float(qk_norm_eps)
            )
        else:
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()
        self.backend = str(backend).lower()
        if self.backend not in {"xformers", "sdpa", "auto"}:
            raise ValueError(f"Unknown attention backend: {backend}")
        self._warned_cpu_fallback = False

    def forward(
        self,
        inputs: Tensor,
        query_increment: Tensor | None = None,
        key_increment: Tensor | None = None,
        *,
        position_encoding: DenseRigidPositionEncoding | None = None,
        position_factors: DenseRigidPositionEncodingFactors | None = None,
    ) -> Tensor:
        (batch, sequence, channels) = inputs.shape
        qkv = self.qkv(inputs).reshape(
            batch, sequence, 3, self.num_heads, self.head_dim
        )
        (query, key, value) = qkv.unbind(dim=2)
        for name, increment in (("query", query_increment), ("key", key_increment)):
            if increment is not None and increment.shape != (batch, sequence, channels):
                raise ValueError(
                    f"Expected {name} increment {(batch, sequence, channels)}, got {tuple(increment.shape)}"
                )
        if query_increment is not None:
            query = query + query_increment.to(dtype=query.dtype).reshape(
                batch, sequence, self.num_heads, self.head_dim
            )
        if key_increment is not None:
            key = key + key_increment.to(dtype=key.dtype).reshape(
                batch, sequence, self.num_heads, self.head_dim
            )
        (query, key) = (self.q_norm(query), self.k_norm(key))
        if position_encoding is not None:
            if query_increment is not None or key_increment is not None:
                raise ValueError(
                    "Additive geometry increments and RigidPE transforms are mutually exclusive"
                )
            if position_factors is None:
                raise ValueError("RigidPE attention requires prepared position factors")
            (query, key, value) = position_encoding.transform_qkv(
                query, key, value, position_factors
            )
        use_xformers = self.backend == "xformers" or (
            self.backend == "auto" and inputs.is_cuda
        )
        if use_xformers and inputs.is_cuda:
            try:
                from xformers.ops import memory_efficient_attention

                output = memory_efficient_attention(
                    query, key, value, p=self.attn_drop if self.training else 0.0
                )
            except Exception as error:
                raise RuntimeError(
                    "xFormers attention failed. The production config requires its prebuilt H200/CUDA kernel."
                ) from error
        else:
            if use_xformers and (not self._warned_cpu_fallback):
                warnings.warn(
                    "xFormers was requested on CPU; falling back to PyTorch SDPA for this process"
                )
                self._warned_cpu_fallback = True
            (query, key, value) = (item.transpose(1, 2) for item in (query, key, value))
            output = F.scaled_dot_product_attention(
                query, key, value, dropout_p=self.attn_drop if self.training else 0.0
            )
            output = output.transpose(1, 2).contiguous()
        if position_encoding is not None:
            assert position_factors is not None
            output = position_encoding(output, position_factors, "output")
        output = output.reshape(batch, sequence, channels)
        return self.proj_drop(self.proj(output))


class CameraBlock(nn.Module):
    def __init__(
        self,
        source: nn.Module,
        *,
        is_global: bool,
        embed_dim: int,
        num_heads: int,
        num_special_tokens: int,
        input_size: int,
        patch_size: int,
        attention_backend: str,
        qk_norm: bool,
        qk_norm_eps: float,
        pixel_center_offset: float,
    ):
        super().__init__()
        self.is_global = bool(is_global)
        self.num_special_tokens = int(num_special_tokens)
        self.input_size = int(input_size)
        self.patch_size = int(patch_size)
        self.pixel_center_offset = float(pixel_center_offset)
        self.norm1 = source.norm1
        self.attention = CameraAttention(
            source.attn,
            num_heads,
            attention_backend,
            qk_norm=qk_norm,
            qk_norm_eps=qk_norm_eps,
        )
        self.layer_scale1 = source.ls1
        self.drop_path1 = source.drop_path1
        self.norm2 = source.norm2
        self.mlp = source.mlp
        self.layer_scale2 = source.ls2
        self.drop_path2 = source.drop_path2

    def _attention_input(self, inputs: Tensor, decoder: CameraDecoder) -> Tensor:
        special = inputs[:, :, : self.num_special_tokens]
        patches = inputs[:, :, self.num_special_tokens :]
        return self.norm1(torch.cat((special, patches), dim=2))

    def forward(
        self,
        inputs: Tensor,
        decoder: CameraDecoder,
        *,
        position_encoding: DenseRigidPositionEncoding | None = None,
        position_factors: DenseRigidPositionEncodingFactors | None = None,
    ) -> Tensor:
        (batch, views, tokens, channels) = inputs.shape
        attention_input = self._attention_input(inputs, decoder)
        query_increment = None
        key_increment = None
        if self.is_global:
            attention_input = attention_input.reshape(batch, views * tokens, channels)
            if query_increment is not None:
                query_increment = query_increment.reshape(
                    batch, views * tokens, channels
                )
                key_increment = key_increment.reshape(batch, views * tokens, channels)
        else:
            attention_input = attention_input.reshape(batch * views, tokens, channels)
        attention_output = self.attention(
            attention_input,
            query_increment,
            key_increment,
            position_encoding=position_encoding if not self.is_global else None,
            position_factors=position_factors if not self.is_global else None,
        )
        attention_output = attention_output.reshape(batch, views, tokens, channels)
        hidden = inputs + self.drop_path1(self.layer_scale1(attention_output))
        mlp_output = self.mlp(self.norm2(hidden))
        return hidden + self.drop_path2(self.layer_scale2(mlp_output))


def _unwrap_state_dict(payload: Any) -> dict[str, Tensor]:
    if not isinstance(payload, dict):
        raise TypeError(f"Expected a state-dict mapping, got {type(payload).__name__}")
    for key in ("teacher", "model", "state_dict"):
        candidate = payload.get(key)
        if isinstance(candidate, dict):
            payload = candidate
            break
    result: dict[str, Tensor] = {}
    for key, value in payload.items():
        if not torch.is_tensor(value):
            continue
        for prefix in ("module.backbone.", "backbone.", "module."):
            if key.startswith(prefix):
                key = key[len(prefix) :]
                break
        result[key] = value
    return result


def _make_source_backbone(config):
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


class CameraEstimator(nn.Module):
    def __init__(
        self,
        config: DictConfig,
        canonical_focal_px: float | Sequence[float],
        *,
        local_rigidpe: bool = False,
        sinusoidal: bool = False,
    ):
        super().__init__()
        source = _make_source_backbone(config)
        self.input_size = int(config.input_size)
        self.patch_size = int(config.patch_size)
        self.embed_dim = int(config.embed_dim)
        self.num_register_tokens = int(config.num_register_tokens)
        self.num_special_tokens = 2 + self.num_register_tokens
        self.tokens_per_view = (
            self.num_special_tokens + (self.input_size // self.patch_size) ** 2
        )
        self.activation_checkpointing = bool(config.activation_checkpointing)
        self._pixel_center_offset = float(0.5)
        self.local_rigidpe_enabled = bool(local_rigidpe)
        self.sinusoidal_enabled = bool(sinusoidal)
        if self.local_rigidpe_enabled and self.sinusoidal_enabled:
            raise ValueError(
                "local RigidPE and sinusoidal are mutually exclusive camera variants"
            )
        self.patch_embed = source.patch_embed
        (cls_position, patch_position) = _interpolated_token_positions(
            source, self.input_size, self.embed_dim
        )
        self.cls_position = nn.Parameter(cls_position)
        self.patch_position = nn.Parameter(patch_position)
        self.cls_token = nn.Parameter(source.cls_token.detach().clone())
        if (
            source.register_tokens is None
            or source.register_tokens.shape[1] != self.num_register_tokens
        ):
            raise RuntimeError(
                f"Backbone provides {source.num_register_tokens} register tokens, but config requests {self.num_register_tokens}"
            )
        self.register_tokens = nn.Parameter(source.register_tokens.detach().clone())
        self.camera_token = nn.Parameter(torch.empty(1, 1, self.embed_dim))
        nn.init.normal_(self.camera_token, std=float(config.camera_token_init_std))
        self.camera_decoder = CameraDecoder(
            self.embed_dim, config.decoder, canonical_focal_px
        )
        self.local_rigidpe: DenseRigidPositionEncoding | None = None
        self._local_rigidpe_factor_names: list[tuple[str, str]] = []
        if self.local_rigidpe_enabled:
            local_config = config.local_rigidpe
            self.local_rigidpe = DenseRigidPositionEncoding(
                representation=str(local_config.representation),
                num_heads=int(config.num_heads),
                head_dim=self.embed_dim // int(config.num_heads),
            )
            self._initialize_local_rigidpe_factors(canonical_focal_px)
        self.image_position_mlp: nn.Sequential | None = None
        self.special_position_mlp: nn.Sequential | None = None
        if self.sinusoidal_enabled:
            position_config = config.sinusoidal
            init_std = float(position_config.mlp_init_std)
            temperature = float(position_config.temperature)
            if temperature <= 0.0 or init_std <= 0.0:
                raise ValueError(
                    "sinusoidal temperature and mlp_init_std must be positive"
                )
            self.image_position_mlp = _position_mlp(self.embed_dim, init_std)
            self.special_position_mlp = _position_mlp(self.embed_dim, init_std)
            self._sincos_temperature = temperature
            self._sincos_register_uses_temporal = bool(
                position_config.get("register_uses_temporal", True)
            )
            grid_size = self.input_size // self.patch_size
            self.register_buffer(
                "sincos_spatial",
                _sincos_2d(grid_size, grid_size, self.embed_dim // 2, temperature),
                persistent=False,
            )
        blocks = []
        for index, source_block in enumerate(source.blocks):
            is_global = index % 2 == 1 if bool(config.local_first) else index % 2 == 0
            blocks.append(
                CameraBlock(
                    source_block,
                    is_global=is_global,
                    embed_dim=self.embed_dim,
                    num_heads=int(config.num_heads),
                    num_special_tokens=self.num_special_tokens,
                    input_size=self.input_size,
                    patch_size=self.patch_size,
                    attention_backend=str(config.attention_backend),
                    qk_norm=bool(config.get("qk_norm", False)),
                    qk_norm_eps=float(config.get("qk_norm_eps", 1e-05)),
                    pixel_center_offset=float(0.5),
                )
            )
        self.blocks = nn.ModuleList(blocks)
        if len(self.blocks) != int(config.depth):
            raise RuntimeError(
                f"Backbone depth {len(self.blocks)} does not match configured depth {config.depth}"
            )

    def _initialize_local_rigidpe_factors(
        self, canonical_focal_px: float | Sequence[float]
    ) -> None:
        """Cache fixed dense patch-ray matrices once for all layers and steps."""
        if self.local_rigidpe is None:
            return
        focal = _focal_values(canonical_focal_px, int(self.camera_decoder.focal_axes))
        identity = torch.eye(3, dtype=torch.float32).reshape(1, 1, 3, 3)
        center = torch.zeros(1, 1, 3, dtype=torch.float32)
        focal_tensor = torch.tensor(focal, dtype=torch.float32).reshape(1, 1, -1)
        (_, patch_rotation, patch_center) = patch_rays_and_poses(
            identity,
            center,
            focal_tensor,
            image_size=self.input_size,
            patch_size=self.patch_size,
            pixel_center_offset=self._pixel_center_offset,
        )
        special_rotation = identity.reshape(1, 1, 1, 3, 3).expand(
            1, 1, self.num_special_tokens, 3, 3
        )
        special_center = center.reshape(1, 1, 1, 3).expand(
            1, 1, self.num_special_tokens, 3
        )
        rotation = torch.cat((special_rotation, patch_rotation), dim=2).reshape(
            1, self.tokens_per_view, 3, 3
        )
        token_center = torch.cat((special_center, patch_center), dim=2).reshape(
            1, self.tokens_per_view, 3
        )
        factors = self.local_rigidpe.prepare(rotation, token_center).map_tensors(
            lambda x: x.to(torch.bfloat16)
        )
        for index, pair in enumerate(factors.matrices):
            names = (f"local_rigidpe_forward_{index}", f"local_rigidpe_inverse_{index}")
            for name, value in zip(names, pair):
                self.register_buffer(name, value, persistent=False)
            self._local_rigidpe_factor_names.append(names)

    def _local_rigidpe_factors(self) -> DenseRigidPositionEncodingFactors:
        if self.local_rigidpe is None:
            raise RuntimeError(
                "Local RigidPE factors requested for a model without local RigidPE"
            )
        return DenseRigidPositionEncodingFactors(
            tuple(
                (
                    (getattr(self, forward), getattr(self, inverse))
                    for (forward, inverse) in self._local_rigidpe_factor_names
                )
            )
        )

    def tokenize(self, images: Tensor) -> Tensor:
        if images.ndim != 5:
            raise ValueError(f"Expected images [B,N,3,H,W], got {tuple(images.shape)}")
        (batch, views, channels, height, width) = images.shape
        if channels != 3 or height != self.input_size or width != self.input_size:
            raise ValueError(
                f"Expected RGB {self.input_size}x{self.input_size} input, got {tuple(images.shape[2:])}"
            )
        patches = self.patch_embed(images.flatten(0, 1))
        patches = patches + self.patch_position.to(dtype=patches.dtype)
        patches = patches.reshape(batch, views, -1, self.embed_dim)
        cls = (self.cls_token + self.cls_position).to(dtype=patches.dtype)
        cls = cls[:, None].expand(batch, views, -1, -1)
        registers = self.register_tokens.to(dtype=patches.dtype).expand(
            batch, views, -1, -1
        )
        if self.sinusoidal_enabled:
            assert (
                self.image_position_mlp is not None
                and self.special_position_mlp is not None
            )
            spatial = self.sincos_spatial.to(device=images.device)
            view_indices = torch.arange(
                views, dtype=torch.float32, device=images.device
            )
            temporal = _sincos_1d(
                view_indices, self.embed_dim // 2, self._sincos_temperature
            )
            image_position = torch.cat(
                (
                    spatial.reshape(1, -1, self.embed_dim // 2).expand(views, -1, -1),
                    temporal.reshape(views, 1, -1).expand(-1, spatial.shape[0], -1),
                ),
                dim=-1,
            )
            image_position = self.image_position_mlp(image_position).to(
                dtype=patches.dtype
            )
            patches = patches + image_position.reshape(1, views, -1, self.embed_dim)
            special_input = _sincos_1d(
                view_indices, self.embed_dim, self._sincos_temperature
            )
            special_input = (
                special_input[:, None, :]
                .expand(views, self.num_special_tokens, self.embed_dim)
                .clone()
            )
            if not self._sincos_register_uses_temporal:
                register_start = 1 if self.camera_token is None else 2
                special_input[:, register_start:] = 0.0
            special_position = self.special_position_mlp(
                special_input.reshape(-1, self.embed_dim)
            )
            special_position = special_position.reshape(
                views, self.num_special_tokens, self.embed_dim
            ).to(dtype=patches.dtype)
            if self.camera_token is None:
                special = torch.cat((cls, registers), dim=2)
            else:
                camera = self.camera_token.to(dtype=patches.dtype).expand(
                    batch, views, -1, -1
                )
                special = torch.cat((camera, cls, registers), dim=2)
            special = special + special_position.reshape(
                1, views, self.num_special_tokens, self.embed_dim
            )
            return torch.cat((special, patches), dim=2)
        if self.camera_token is None:
            return torch.cat((cls, registers, patches), dim=2)
        camera = self.camera_token.to(dtype=patches.dtype).expand(batch, views, -1, -1)
        return torch.cat((camera, cls, registers, patches), dim=2)

    def forward(
        self, images: Tensor, *, return_tokens: bool = False
    ) -> dict[str, Tensor | dict[str, Tensor]]:
        hidden = self.tokenize(images)
        local_factors = (
            self._local_rigidpe_factors() if self.local_rigidpe_enabled else None
        )
        for block in self.blocks:
            if (
                self.activation_checkpointing
                and self.training
                and torch.is_grad_enabled()
            ):
                hidden = checkpoint(
                    lambda value, current=block, factors=local_factors: current(
                        value,
                        self.camera_decoder,
                        position_encoding=self.local_rigidpe,
                        position_factors=factors,
                    ),
                    hidden,
                    use_reentrant=False,
                )
            else:
                hidden = block(
                    hidden,
                    self.camera_decoder,
                    position_encoding=self.local_rigidpe,
                    position_factors=local_factors,
                )
        camera = self.camera_decoder.from_tokens(hidden, self.num_special_tokens)
        result: dict[str, Tensor | dict[str, Tensor]] = {"camera": camera}
        if return_tokens:
            result["tokens"] = hidden
        return result
