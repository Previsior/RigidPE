from __future__ import annotations
import warnings
from typing import Sequence
import torch
import torch.nn.functional as F
from omegaconf import DictConfig
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint
from .camera_estimator import (
    CameraDecoder,
    _interpolated_token_positions,
    _make_source_backbone,
)


class RotaryPositionEmbedding2D(nn.Module):
    """DA3-style 2D RoPE for tensors arranged as [B, tokens, heads, head_dim]."""

    def __init__(self, base_frequency: float = 100.0, scaling_factor: float = 1.0):
        super().__init__()
        self.base_frequency = float(base_frequency)
        self.scaling_factor = float(scaling_factor)

    @staticmethod
    def _rotate_half(values: Tensor) -> Tensor:
        (first, second) = values.chunk(2, dim=-1)
        return torch.cat((-second, first), dim=-1)

    def _apply_axis(self, values: Tensor, positions: Tensor) -> Tensor:
        axis_dim = values.shape[-1]
        if axis_dim % 2:
            raise ValueError(f"Per-axis RoPE dimension must be even, got {axis_dim}")
        maximum = int(positions.max()) + 1
        exponents = torch.arange(
            0, axis_dim, 2, device=values.device, dtype=torch.float32
        ) / float(axis_dim)
        inverse_frequency = 1.0 / self.base_frequency**exponents
        coordinate = torch.arange(maximum, device=values.device, dtype=torch.float32)
        angles = torch.outer(coordinate, inverse_frequency) * self.scaling_factor
        angles = torch.cat((angles, angles), dim=-1)
        cosine_table = angles.cos().to(dtype=values.dtype)
        sine_table = angles.sin().to(dtype=values.dtype)
        cosine = F.embedding(positions, cosine_table).unsqueeze(2)
        sine = F.embedding(positions, sine_table).unsqueeze(2)
        return values * cosine + self._rotate_half(values) * sine

    def forward(self, values: Tensor, positions: Tensor) -> Tensor:
        if values.shape[-1] % 4:
            raise ValueError(
                f"2D RoPE requires head_dim divisible by four, got {values.shape[-1]}"
            )
        if positions.ndim != 3 or positions.shape[-1] != 2:
            raise ValueError(
                f"Expected positions [B,tokens,2], got {tuple(positions.shape)}"
            )
        if values.shape[:2] != positions.shape[:2]:
            raise ValueError(
                f"Token/position shape mismatch: {tuple(values.shape)} vs {tuple(positions.shape)}"
            )
        (vertical, horizontal) = values.chunk(2, dim=-1)
        vertical = self._apply_axis(vertical, positions[..., 0])
        horizontal = self._apply_axis(horizontal, positions[..., 1])
        return torch.cat((vertical, horizontal), dim=-1)


class Rope2DAttention(nn.Module):
    def __init__(
        self,
        source: nn.Module,
        *,
        num_heads: int,
        backend: str,
        qk_norm: bool,
        qk_norm_eps: float,
        rope: RotaryPositionEmbedding2D | None,
    ):
        super().__init__()
        self.qkv = source.qkv
        self.proj = source.proj
        self.proj_drop = source.proj_drop
        self.attn_drop = float(source.attn_drop)
        self.num_heads = int(num_heads)
        self.backend = str(backend).lower()
        if self.backend not in {"xformers", "sdpa", "auto"}:
            raise ValueError(f"Unknown attention backend: {backend}")
        head_dim = int(source.qkv.in_features) // self.num_heads
        self.q_norm = (
            nn.LayerNorm(head_dim, eps=float(qk_norm_eps)) if qk_norm else nn.Identity()
        )
        self.k_norm = (
            nn.LayerNorm(head_dim, eps=float(qk_norm_eps)) if qk_norm else nn.Identity()
        )
        self.rope = rope
        self._warned_cpu_fallback = False

    def forward(self, inputs: Tensor, positions: Tensor | None) -> Tensor:
        (batch, sequence, channels) = inputs.shape
        head_dim = channels // self.num_heads
        qkv = self.qkv(inputs).reshape(batch, sequence, 3, self.num_heads, head_dim)
        (query, key, value) = qkv.unbind(dim=2)
        (query, key) = (self.q_norm(query), self.k_norm(key))
        if self.rope is not None:
            if positions is None:
                raise ValueError("RoPE-enabled attention requires 2D token positions")
            query = self.rope(query, positions)
            key = self.rope(key, positions)
        query = query.to(dtype=value.dtype)
        key = key.to(dtype=value.dtype)
        use_xformers = self.backend == "xformers" or (
            self.backend == "auto" and inputs.is_cuda
        )
        if use_xformers and inputs.is_cuda:
            try:
                from xformers.ops import memory_efficient_attention

                output = memory_efficient_attention(
                    query, key, value, p=self.attn_drop if self.training else 0.0
                ).reshape(batch, sequence, channels)
            except Exception as error:
                raise RuntimeError(
                    "xFormers attention failed for the 2D-RoPE baseline on the production CUDA kernel."
                ) from error
        else:
            if use_xformers and (not self._warned_cpu_fallback):
                warnings.warn(
                    "xFormers was requested on CPU; falling back to PyTorch SDPA for 2D RoPE"
                )
                self._warned_cpu_fallback = True
            (query, key, value) = (item.transpose(1, 2) for item in (query, key, value))
            output = F.scaled_dot_product_attention(
                query, key, value, dropout_p=self.attn_drop if self.training else 0.0
            )
            output = (
                output.transpose(1, 2).contiguous().reshape(batch, sequence, channels)
            )
        return self.proj_drop(self.proj(output))


class Rope2DBlock(nn.Module):
    def __init__(
        self,
        source: nn.Module,
        *,
        is_global: bool,
        num_heads: int,
        attention_backend: str,
        qk_norm: bool,
        qk_norm_eps: float,
        rope: RotaryPositionEmbedding2D | None,
    ):
        super().__init__()
        self.is_global = bool(is_global)
        self.norm1 = source.norm1
        self.attention = Rope2DAttention(
            source.attn,
            num_heads=num_heads,
            backend=attention_backend,
            qk_norm=qk_norm,
            qk_norm_eps=qk_norm_eps,
            rope=rope,
        )
        self.layer_scale1 = source.ls1
        self.drop_path1 = source.drop_path1
        self.norm2 = source.norm2
        self.mlp = source.mlp
        self.layer_scale2 = source.ls2
        self.drop_path2 = source.drop_path2

    def forward(self, inputs: Tensor, positions: Tensor) -> Tensor:
        (batch, views, tokens, channels) = inputs.shape
        attention_input = self.norm1(inputs)
        if self.is_global:
            attention_input = attention_input.reshape(batch, views * tokens, channels)
            attention_position = positions.reshape(batch, views * tokens, 2)
        else:
            attention_input = attention_input.reshape(batch * views, tokens, channels)
            attention_position = positions.reshape(batch * views, tokens, 2)
        attention_output = self.attention(attention_input, attention_position)
        attention_output = attention_output.reshape(batch, views, tokens, channels)
        hidden = inputs + self.drop_path1(self.layer_scale1(attention_output))
        mlp_output = self.mlp(self.norm2(hidden))
        return hidden + self.drop_path2(self.layer_scale2(mlp_output))


class Rope2DCameraEstimator(nn.Module):
    """DINOv2 camera estimator with local 2D RoPE."""

    def __init__(self, config: DictConfig, canonical_focal_px: float | Sequence[float]):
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
        rope_config = config.rope2d_local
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
        special_coordinate = torch.tensor(
            list(rope_config.special_coordinate), dtype=torch.long
        )
        local_offset = torch.tensor(
            list(rope_config.local_patch_offset), dtype=torch.long
        )
        global_coordinate = torch.tensor(
            list(rope_config.global_patch_coordinate), dtype=torch.long
        )
        grid_size = self.input_size // self.patch_size
        (y, x) = torch.meshgrid(
            torch.arange(grid_size), torch.arange(grid_size), indexing="ij"
        )
        local_patch = torch.stack((y, x), dim=-1).reshape(-1, 2) + local_offset
        local_position = torch.cat(
            (
                special_coordinate.reshape(1, 2).expand(self.num_special_tokens, -1),
                local_patch,
            ),
            dim=0,
        )
        global_position = torch.cat(
            (
                special_coordinate.reshape(1, 2).expand(self.num_special_tokens, -1),
                global_coordinate.reshape(1, 2).expand(local_patch.shape[0], -1),
            ),
            dim=0,
        )
        self.register_buffer("local_position", local_position, persistent=False)
        self.register_buffer("global_position", global_position, persistent=False)
        blocks = []
        rope_start = int(rope_config.rope_start)
        qknorm_start = None
        for index, source_block in enumerate(source.blocks):
            is_global = index % 2 == 1 if bool(config.local_first) else index % 2 == 0
            rope = (
                RotaryPositionEmbedding2D(
                    base_frequency=float(rope_config.frequency),
                    scaling_factor=float(rope_config.scaling_factor),
                )
                if (not True or not is_global) and index >= rope_start
                else None
            )
            blocks.append(
                Rope2DBlock(
                    source_block,
                    is_global=is_global,
                    num_heads=int(config.num_heads),
                    attention_backend=str(config.attention_backend),
                    qk_norm=qknorm_start is not None and index >= int(qknorm_start),
                    qk_norm_eps=float(rope_config.get("qk_norm_eps", 1e-05)),
                    rope=rope,
                )
            )
        self.blocks = nn.ModuleList(blocks)
        if len(self.blocks) != int(config.depth):
            raise RuntimeError(
                f"Backbone depth {len(self.blocks)} does not match configured depth {config.depth}"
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
        camera = self.camera_token.to(dtype=patches.dtype).expand(batch, views, -1, -1)
        cls = (self.cls_token + self.cls_position).to(dtype=patches.dtype)
        cls = cls[:, None].expand(batch, views, -1, -1)
        registers = self.register_tokens.to(dtype=patches.dtype).expand(
            batch, views, -1, -1
        )
        return torch.cat((camera, cls, registers, patches), dim=2)

    def forward(
        self, images: Tensor, *, return_tokens: bool = False
    ) -> dict[str, Tensor | dict[str, Tensor]]:
        (batch, views) = images.shape[:2]
        hidden = self.tokenize(images)
        for block in self.blocks:
            base_position = (
                self.global_position if block.is_global else self.local_position
            )
            positions = base_position.reshape(1, 1, self.tokens_per_view, 2).expand(
                batch, views, -1, -1
            )
            if (
                self.activation_checkpointing
                and self.training
                and torch.is_grad_enabled()
            ):
                hidden = checkpoint(
                    lambda value, current=block, current_positions=positions: current(
                        value, current_positions
                    ),
                    hidden,
                    use_reentrant=False,
                )
            else:
                hidden = block(hidden, positions)
        camera = self.camera_decoder(hidden[:, :, 0])
        result: dict[str, Tensor | dict[str, Tensor]] = {"camera": camera}
        if return_tokens:
            result["tokens"] = hidden
        return result
