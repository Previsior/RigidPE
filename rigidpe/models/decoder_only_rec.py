"""Camera estimator + source/query self-attention, without scene latents.

Positional encoding reference implementations:
- PRoPE, projective Q/K/V/O transforms and 2D RoPE:
  https://github.com/liruilong940607/prope/blob/4c11297761225d25258e5ec21c61e9b19ab61e38/prope/torch.py
- RayRoPE, query-view projection and depth-interval rotary encoding:
  https://github.com/Lucas-707/RayRoPE/blob/7c4a49ff75134f8bc2d26c97b0eeca3f45e34434/pos_enc/rayrope.py
- URoPE, fixed-depth ray anchors projected into each query view:
  https://github.com/Applied-Intuition-Open-Source/URoPE/blob/5d71a04778df7a0a9ed1deca82d9bf5d7de05b09/urope/urope.py
- SCoPE, Normalize-Gate-Inject geometry branch (NGI only here):
  https://github.com/TencentARC/SCoPE/blob/449343d217c54b98cb182cbc00f318f892bfecef/scope/encoding.py
- UCPE, Relative Ray Encoding (relray), camera-down ray frames + 2D RoPE:
  https://github.com/chengzhag/UCPE/blob/d992f1807803ba99331e807e8f018ed552886afd/src/camera_control.py
  and thirdparty/prope/torch.py at the same revision.

Adapted for our predicted OpenCV cameras and image-center CLS/register tokens.

"""

from __future__ import annotations
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Sequence
import torch
from omegaconf import DictConfig
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from rigidpe.backbones.dinov2.models.vision_transformer import DinoVisionTransformer
from rigidpe.utils.optimizer import uses_weight_decay
from .camera_estimator import CameraEstimator, _unwrap_state_dict
from .plucker_rec import PluckerAttention, _dense_plucker
from .rec import (
    RigidAttention,
    RigidPEReconstructionModel,
    _attention,
    _token_positions,
    add_source_direction_channels,
)
from .rigid_position import (
    DenseRigidPositionEncodingFactors,
    local_direction_map,
    patch_grid_xy,
    patch_rays_and_poses,
)

BASELINE_VARIANTS = frozenset(("prope", "urope", "rayrope", "scope", "ucpe"))
RAYROPE64_FREQUENCY_COUNTS = (3, 3, 2, 3, 3, 3, 3, 3, 3, 2, 2, 2)


@dataclass
class ViewGeometry:
    rotation: Tensor
    center: Tensor
    focal: Tensor
    token_view: Tensor
    pixels: Tensor
    ray_pixels: Tensor
    spans: tuple[slice, ...]
    image_size: int
    patch_size: int
    token_center: Tensor
    world_direction: Tensor
    world_corner_direction: Tensor


def prepare_geometry(
    source_camera,
    target_camera,
    *,
    image_size,
    patch_size,
    special_tokens,
    independent=False,
) -> ViewGeometry:
    """Match the decoder's source-first sequence, including its B*T expansion."""
    (batch, targets) = target_camera["focal"].shape[:2]
    sources = source_camera["focal"].shape[1]
    camera = {}
    for name in ("rotation", "center", "focal"):
        (src, tgt) = (source_camera[name].float(), target_camera[name].float())
        if independent:
            src = src.repeat_interleave(targets, dim=0)
            tgt = tgt.reshape(batch * targets, 1, *tgt.shape[2:])
        camera[name] = torch.cat((src, tgt), dim=1)
    focal = torch.stack((camera["focal"][..., 0], camera["focal"][..., -1]), -1)
    (rotation, center) = (camera["rotation"], camera["center"])
    device = rotation.device
    grid = image_size // patch_size
    (y, x) = torch.meshgrid(
        torch.arange(grid, device=device, dtype=torch.float32),
        torch.arange(grid, device=device, dtype=torch.float32),
        indexing="ij",
    )
    xy = torch.stack((x, y), -1).reshape(-1, 2)
    patches = (xy + 0.5) * patch_size
    corners = (
        xy[:, None] + xy.new_tensor(((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)))
    ) * patch_size
    special = patches.new_full((special_tokens, 2), image_size / 2)
    (pixels, rays, view_ids, spans) = ([], [], [], [])
    start = 0
    for view in range(rotation.shape[1]):
        src = view < sources
        p = torch.cat((special, patches)) if src else patches
        r = torch.cat((special[:, None].expand(-1, 3, -1), corners)) if src else corners
        pixels.append(p)
        rays.append(r)
        view_ids.append(torch.full((len(p),), view, device=device, dtype=torch.long))
        spans.append(slice(start, start + len(p)))
        start += len(p)
    (pixels, rays, ids) = (torch.cat(pixels), torch.cat(rays), torch.cat(view_ids))
    with torch.autocast(device_type=device.type, enabled=False):
        token_focal = focal[:, ids]
        local_xy = (pixels[None] - image_size / 2) / token_focal
        local = torch.cat((local_xy, torch.ones_like(local_xy[..., :1])), -1)
        corner_xy = (rays[None] - image_size / 2) / token_focal[:, :, None]
        local_corners = torch.cat((corner_xy, torch.ones_like(corner_xy[..., :1])), -1)
        directions = torch.einsum("bnij,bnj->bni", rotation[:, ids], local)
        corner_directions = torch.einsum(
            "bnij,bnrj->bnri", rotation[:, ids], local_corners
        )
    return ViewGeometry(
        rotation,
        center,
        focal,
        ids,
        pixels,
        rays,
        tuple(spans),
        image_size,
        patch_size,
        center[:, ids],
        directions,
        corner_directions,
    )


def _rotate(x: Tensor, coeffs: tuple[Tensor, Tensor], inverse=False) -> Tensor:
    """Split-half rotation; inverse reverses the sign, not the attenuation."""
    (cos, sin) = (c.to(x.dtype) for c in coeffs)
    (a, b) = x.chunk(2, dim=-1)
    if inverse:
        return torch.cat((cos * a - sin * b, sin * a + cos * b), -1)
    return torch.cat((cos * a + sin * b, -sin * a + cos * b), -1)


def _xy_coeffs(xy: Tensor, head_dim: int):
    frequencies = 100.0 ** (
        -torch.arange(head_dim // 4, device=xy.device).float() / (head_dim // 4)
    )
    angles = xy[..., None] * frequencies
    return tuple(
        ((angles[..., axis, :].cos(), angles[..., axis, :].sin()) for axis in (0, 1))
    )


def _xy_rotate(x, coeffs, inverse=False):
    return torch.cat(
        tuple(
            (
                _rotate(block, coeff, inverse)
                for (block, coeff) in zip(x.chunk(2, -1), coeffs)
            )
        ),
        -1,
    )


@dataclass(frozen=True)
class URoPEFactors:
    """One differentiable coefficient cache in attention dtype for all layers."""

    spans: tuple[slice, ...]
    query_length: int
    query: tuple[tuple[Tensor, Tensor], ...]
    key_value: tuple[tuple[Tensor, Tensor], ...]


def prepare_urope(
    g: ViewGeometry, depths: Tensor, head_dim: int, dtype: torch.dtype = torch.float32
) -> URoPEFactors:
    """Compute in FP32 once per depth group, then cache in attention dtype."""
    query_length = max((span.stop - span.start for span in g.spans))
    with torch.autocast(device_type=g.rotation.device.type, enabled=False):
        rt = g.rotation.transpose(-1, -2)
        center = torch.einsum(
            "bvij,bvnj->bvni", rt, g.token_center[:, None] - g.center[:, :, None]
        )
        direction = torch.einsum("bvij,bnj->bvni", rt, g.world_direction)
        points = (
            center[..., None, :]
            + direction[..., None, :] * depths[None, None, None, :, None]
        )
        image_xy = (
            points[..., :2] * g.focal[:, :, None, None]
            + g.image_size / 2 * points[..., 2:3]
        ) / (points[..., 2:3].abs() + 1e-05)
        key_value = tuple(
            (
                tuple((c.to(dtype).unsqueeze(-2) for c in axis))
                for axis in _xy_coeffs(
                    (image_xy / g.patch_size).clamp(-64, 96), head_dim
                )
            )
        )
        query_pixels = torch.stack(
            [
                F.pad(
                    g.pixels[span], (0, 0, 0, query_length - (span.stop - span.start))
                )
                for span in g.spans
            ]
        )
        query = tuple(
            (
                tuple((c.to(dtype) for c in axis))
                for axis in _xy_coeffs(
                    (query_pixels / g.patch_size)[None, :, :, None], head_dim
                )
            )
        )
    return URoPEFactors(g.spans, query_length, query, key_value)


def _projection_matrices(g: ViewGeometry):
    """P = lift(K_normalized) @ w2c and its analytic inverse."""
    (r, c) = (g.rotation, g.center)
    rt = r.transpose(-1, -2)
    t = -torch.einsum("bvij,bvj->bvi", rt, c)
    w2c = F.pad(torch.cat((rt, t[..., None]), -1), (0, 0, 0, 1))
    c2w = F.pad(torch.cat((r, c[..., None]), -1), (0, 0, 0, 1))
    bottom = torch.zeros_like(w2c)
    bottom[..., 3, 3] = 1
    (w2c, c2w) = (w2c + bottom, c2w + bottom)
    scale = torch.cat((g.focal / g.image_size, torch.ones_like(g.focal)), -1)
    return (scale[..., :, None] * w2c, c2w / scale[..., None, :])


@dataclass(frozen=True)
class PRoPEFactors:
    projection: Tensor
    inverse: Tensor
    rotary: tuple[tuple[Tensor, Tensor], ...]


def prepare_prope(
    g: ViewGeometry, head_dim: int, dtype: torch.dtype = torch.float32
) -> PRoPEFactors:
    """Cache projection matrices, token indexing and rotary coefficients once."""
    with torch.autocast(device_type=g.rotation.device.type, enabled=False):
        (projection, inverse) = _projection_matrices(g)
        xy = (g.pixels / g.patch_size - 0.5)[None, :, None]
        rotary = tuple(
            (
                tuple((c.to(dtype) for c in axis))
                for axis in _xy_coeffs(xy, head_dim // 2)
            )
        )
        return PRoPEFactors(
            projection[:, g.token_view], inverse[:, g.token_view], rotary
        )


def prepare_ucpe(
    g: ViewGeometry, head_dim: int, dtype: torch.dtype = torch.float32
) -> PRoPEFactors:
    """UCPE relray: world->ray SE(3), its inverse, and patch-coordinate RoPE.

    The ray's y-axis follows the projection of the camera's down axis; it is
    not a fixed world axis or the shortest rotation from camera z. Intrinsics
    already enter each view's ray, so there is no additional K multiplication.
    """
    with torch.autocast(device_type=g.rotation.device.type, enabled=False):
        z = F.normalize(g.world_direction, dim=-1, eps=1e-06)
        down = g.rotation[:, g.token_view, :, 1]
        x = F.normalize(torch.cross(down, z, dim=-1), dim=-1, eps=1e-06)
        y = F.normalize(torch.cross(z, x, dim=-1), dim=-1, eps=1e-06)
        rotation = torch.stack((x, y, z), dim=-1)
        rt = rotation.transpose(-1, -2)
        translation = -torch.einsum("bnij,bnj->bni", rt, g.token_center)
        projection = F.pad(torch.cat((rt, translation[..., None]), -1), (0, 0, 0, 1))
        inverse = F.pad(
            torch.cat((rotation, g.token_center[..., None]), -1), (0, 0, 0, 1)
        )
        bottom = torch.zeros_like(projection)
        bottom[..., 3, 3] = 1
        xy = (g.pixels / g.patch_size - 0.5)[None, :, None]
        rotary = tuple(
            (
                tuple((c.to(dtype) for c in axis))
                for axis in _xy_coeffs(xy, head_dim // 2)
            )
        )
        return PRoPEFactors(projection + bottom, inverse + bottom, rotary)


@dataclass(frozen=True)
class ScopeFactors:
    query: Tensor
    key: Tensor
    log_scale: Tensor


def prepare_scope(g: ViewGeometry) -> ScopeFactors:
    """Cache the shared ray features, retaining the graph to predicted cameras."""
    with torch.autocast(device_type=g.rotation.device.type, enabled=False):
        direction = F.normalize(g.world_direction, dim=-1, eps=1e-08)
        moment = torch.cross(g.token_center, direction, dim=-1)
        magnitude = moment.norm(dim=-1, keepdim=True).clamp_min(1e-06)
        (log_scale, normal_moment) = (magnitude.log(), moment / magnitude)
        return ScopeFactors(
            torch.cat((direction, normal_moment, log_scale), -1),
            torch.cat((normal_moment, direction, log_scale), -1),
            log_scale,
        )


def _project_features(x, matrix):
    original = x.shape
    transformed = torch.einsum(
        "bnij,bnhkj->bnhki", matrix, x.float().reshape(*original[:-1], -1, 4)
    )
    return transformed.reshape(original).to(x.dtype)


class _RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-06) * self.weight


class ScopeNGI(nn.Module):
    """SCoPE's normalized, scale-gated Q/K injection; no RoPE or V residual."""

    def __init__(self, dim):
        super().__init__()
        self.eq = nn.Sequential(
            nn.Linear(7, 64, bias=False), nn.GELU(), nn.Linear(64, dim, bias=False)
        )
        self.ek = nn.Sequential(
            nn.Linear(7, 64, bias=False), nn.GELU(), nn.Linear(64, dim, bias=False)
        )
        (self.norm_pe_q, self.norm_pe_k) = (_RMSNorm(dim), _RMSNorm(dim))
        self.scale_gate = nn.Sequential(
            nn.Linear(1, max(dim // 4, 1)),
            nn.SiLU(),
            nn.Linear(max(dim // 4, 1), dim),
            nn.Sigmoid(),
        )
        (self.alpha_q, self.alpha_k) = (
            nn.Parameter(torch.ones(1)),
            nn.Parameter(torch.ones(1)),
        )
        nn.init.zeros_(self.eq[2].weight)
        nn.init.zeros_(self.ek[2].weight)
        nn.init.zeros_(self.scale_gate[0].bias)
        nn.init.zeros_(self.scale_gate[2].bias)

    def forward(self, factors: ScopeFactors):
        gate = self.scale_gate(factors.log_scale)
        (q, k) = (self.eq(factors.query), self.ek(factors.key))
        return (
            gate * self.alpha_q * self.norm_pe_q(q),
            gate * self.alpha_k * self.norm_pe_k(k),
        )


class BaselineAttention(PluckerAttention):
    def __init__(self, source, config, variant):
        super().__init__(source, config)
        self.variant = variant
        if variant in {"prope", "ucpe"} and self.head_dim % 8:
            raise ValueError("PRoPE/UCPE require head_dim divisible by 8")
        if variant == "urope":
            depths = tuple((float(x) for x in config.urope_depths))
            if (
                len(depths) != 4
                or self.num_heads % 4
                or self.head_dim % 4
                or any((d <= 0 or not math.isfinite(d) for d in depths))
            ):
                raise ValueError(
                    "URoPE requires four positive depths, heads divisible by 4 and head_dim divisible by 4"
                )
            self.register_buffer(
                "depths", torch.tensor(depths).repeat_interleave(self.num_heads // 4)
            )
        if variant == "rayrope":
            if self.head_dim != 64:
                raise ValueError("RayRoPE requires 64 channels per head")
            self.depth_projection = nn.Linear(int(config.embed_dim), 2)
            nn.init.zeros_(self.depth_projection.weight)
            with torch.no_grad():
                self.depth_projection.bias.copy_(torch.tensor((0.0, 3.0)))
            frequencies = []
            counts = RAYROPE64_FREQUENCY_COUNTS
            count = max(counts)
            for period in (4.0, 8.0, 80.0):
                low = torch.tensor(2 * math.pi / period, device="cpu").log()
                high = torch.tensor(
                    2 * math.pi / (period / 3.0 ** (count - 1)), device="cpu"
                ).log()
                frequencies.append(torch.linspace(low, high, count, device="cpu").exp())
            self.register_buffer(
                "ray_frequencies", torch.stack(frequencies), persistent=False
            )
            indices = torch.tensor(
                [
                    12 * frequency + coordinate
                    for frequency in range(count)
                    for (coordinate, limit) in enumerate(counts)
                    if frequency < limit
                ],
                dtype=torch.long,
                device="cpu",
            )
            self.register_buffer("ray_frequency_indices", indices, persistent=False)
        if variant == "scope":
            self.ngi = ScopeNGI(int(config.embed_dim))

    def new_geometry_parameters(self):
        for name in ("depth_projection", "ngi"):
            module = getattr(self, name, None)
            if module is not None:
                yield from module.parameters()

    def _attend(self, q, k, v):
        return _attention(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            dropout_p=self.attn_drop if self.training else 0.0,
            backend=self.backend,
        )

    def _prope(self, q, k, v, factors: PRoPEFactors):
        with torch.autocast(device_type=q.device.type, enabled=False):

            def transform(x, matrix, inverse=False):
                (a, b) = x.chunk(2, -1)
                return torch.cat(
                    (
                        _project_features(a, matrix),
                        _xy_rotate(b, factors.rotary, inverse),
                    ),
                    -1,
                )

            qp = transform(q, factors.projection.transpose(-1, -2))
            (kp, vp) = (transform(k, factors.inverse), transform(v, factors.inverse))
        h = self._attend(qp, kp, vp)
        with torch.autocast(device_type=q.device.type, enabled=False):
            return transform(h, factors.projection, inverse=True)

    def _urope(self, q, k, v, factors: URoPEFactors):
        """Apply the shared cache to this layer's features; one attention call."""
        (batch, _, heads, head_dim) = q.shape
        views = len(factors.spans)
        query_length = factors.query_length
        with torch.autocast(device_type=q.device.type, enabled=False):
            queries = torch.stack(
                [
                    F.pad(
                        q[:, span],
                        (0, 0, 0, 0, 0, query_length - (span.stop - span.start)),
                    )
                    for span in factors.spans
                ],
                dim=1,
            )
            qp = _xy_rotate(queries, factors.query)
            groups = factors.key_value[0][0].shape[-3]

            def transform(x):
                grouped = x.unflatten(-2, (groups, heads // groups))[:, None]
                return _xy_rotate(grouped, factors.key_value).flatten(-3, -2)

            (kp, vp) = (transform(k), transform(v))
        h = self._attend(qp.flatten(0, 1), kp.flatten(0, 1), vp.flatten(0, 1))
        h = h.reshape(batch, views, query_length, heads, head_dim)
        h = _xy_rotate(h, factors.query, inverse=True)
        return torch.cat(
            [
                h[:, view, : span.stop - span.start]
                for (view, span) in enumerate(factors.spans)
            ],
            dim=1,
        )

    def _rayrope_coeffs(self, depths, g):
        """All query cameras at once; coefficients have shape B,V,N,1,D/2."""
        rt = g.rotation.transpose(-1, -2)
        center = torch.einsum(
            "bvij,bvnj->bvni", rt, g.token_center[:, None] - g.center[:, :, None]
        )
        direction = torch.einsum("bvij,bnrj->bvnri", rt, g.world_corner_direction)
        inv_depth = depths.reciprocal()[:, :, None, :, None, None]
        camera_xyz = direction[None] + center[None, :, :, :, None] * inv_depth
        scale = torch.cat(
            (g.focal / g.image_size, torch.ones_like(g.focal[..., :1])), -1
        )
        projected = camera_xyz * scale[None, :, :, None, None]
        pd_dir = projected / (projected.norm(dim=-1, keepdim=True) + 1e-06)
        z = (projected[..., 2:3].square() + 1e-09).sqrt().clamp_min(0.0001)
        disparity = (inv_depth.clamp_min(0.0001) / z).squeeze(-1).clamp(0, 20)
        pd_dir = pd_dir[..., :2].flatten(-2)
        (cs, ss) = ([], [])
        for index, (position, integrated) in enumerate(
            ((center, False), (pd_dir, True), (disparity, True))
        ):
            angles = position[..., None, :] * self.ray_frequencies[index, :, None]
            if integrated:
                (a, b) = angles.unbind(0)
                close = torch.isclose(a, b, atol=0.01, rtol=0)
                delta = torch.where(close, torch.ones_like(a), b - a)
                c = torch.where(close, a.cos(), (b.sin() - a.sin()) / delta)
                s = torch.where(close, a.sin(), (a.cos() - b.cos()) / delta)
            else:
                (c, s) = (angles.cos(), angles.sin())
            cs.append(c)
            ss.append(s)
        coeffs = tuple((torch.cat(values, -1).flatten(-2) for values in (cs, ss)))
        if self.ray_frequency_indices is not None:
            coeffs = tuple(
                (value.index_select(-1, self.ray_frequency_indices) for value in coeffs)
            )
        return tuple((value.unsqueeze(-2) for value in coeffs))

    def _rayrope(self, q, k, v, depths, g):
        """One attention call over B*V, preserving depth-integrated Q/K/V/O."""
        (batch, _, heads, head_dim) = q.shape
        views = len(g.spans)
        lengths = [span.stop - span.start for span in g.spans]
        query_length = max(lengths)
        with torch.autocast(device_type=q.device.type, enabled=False):
            coeffs = self._rayrope_coeffs(depths, g)
            q_coeffs = tuple(
                (
                    torch.stack(
                        [
                            F.pad(
                                c[:, view, span], (0, 0, 0, 0, 0, query_length - length)
                            )
                            for (view, (span, length)) in enumerate(
                                zip(g.spans, lengths)
                            )
                        ],
                        dim=1,
                    )
                    for c in coeffs
                )
            )
            queries = torch.stack(
                [
                    F.pad(q[:, span], (0, 0, 0, 0, 0, query_length - length))
                    for (span, length) in zip(g.spans, lengths)
                ],
                dim=1,
            )
            qp = _rotate(queries, q_coeffs)
            (kp, vp) = (_rotate(k[:, None], coeffs), _rotate(v[:, None], coeffs))
        h = self._attend(qp.flatten(0, 1), kp.flatten(0, 1), vp.flatten(0, 1))
        h = h.reshape(batch, views, query_length, heads, head_dim)
        h = _rotate(h, q_coeffs, inverse=True)
        return torch.cat(
            [h[:, view, :length] for (view, length) in enumerate(lengths)], dim=1
        )

    def forward(
        self,
        inputs: Tensor,
        geometry: ViewGeometry | URoPEFactors | PRoPEFactors | ScopeFactors,
    ) -> Tensor:
        (q, k, v) = self.project(inputs)
        if self.variant in {"prope", "ucpe"}:
            h = self._prope(q, k, v, geometry)
        elif self.variant == "urope":
            h = self._urope(q, k, v, geometry)
        elif self.variant == "scope":
            with torch.autocast(device_type=inputs.device.type, enabled=False):
                (dq, dk) = self.ngi(geometry)
            h = self._attend(
                q + dq.reshape_as(q).to(q.dtype), k + dk.reshape_as(k).to(k.dtype), v
            )
        else:
            with torch.autocast(device_type=inputs.device.type, enabled=False):
                (logd, sigma) = self.depth_projection(inputs.float()).unbind(-1)
                depths = (
                    torch.stack((logd - sigma, logd + sigma))
                    .clamp(max=3)
                    .exp()
                    .clamp(0.01, 100.0)
                )
            h = self._rayrope(q, k, v, depths, geometry)
        return self.proj_drop(self.proj(h.flatten(-2)))


def _load_interleaved_pretrained(
    source: DinoVisionTransformer, path: str | Path
) -> None:
    """Load block i into block 2*i, plus all compatible non-block parameters."""
    state = _unwrap_state_dict(
        torch.load(Path(path).expanduser(), map_location="cpu", weights_only=True)
    )
    block_indices = {
        int(key.split(".")[1]) for key in state if key.startswith("blocks.")
    }
    expected_indices = set(range(len(source.blocks) // 2))
    if block_indices != expected_indices:
        raise ValueError(
            f"Interleaved initialization requires {len(expected_indices)} pretrained blocks; checkpoint contains indices {sorted(block_indices)}"
        )
    mapped = {}
    for key, value in state.items():
        if key.startswith("blocks."):
            (_, index, suffix) = key.split(".", 2)
            key = f"blocks.{2 * int(index)}.{suffix}"
        mapped[key] = value
    expected_missing = {
        key
        for key in source.state_dict()
        if key.startswith("blocks.") and int(key.split(".")[1]) % 2 == 1
    }
    mismatch = source.load_state_dict(mapped, strict=False)
    if set(mismatch.missing_keys) != expected_missing or mismatch.unexpected_keys:
        raise RuntimeError(f"DINOv2 interleaved checkpoint mismatch: {mismatch}")


def _make_interleaved_source(config):
    depth = int(config.depth)
    if depth < 2 or depth % 2:
        raise ValueError("Decoder depth must be positive and even")
    source = DinoVisionTransformer(
        img_size=518,
        patch_size=int(config.patch_size),
        embed_dim=int(config.embed_dim),
        depth=depth,
        num_heads=int(config.num_heads),
        mlp_ratio=float(config.mlp_ratio),
        num_register_tokens=int(config.num_register_tokens),
        block_chunks=0,
        init_values=1.0,
        interpolate_antialias=True,
        interpolate_offset=0.0,
    )
    if bool(config.pretrained):
        _load_interleaved_pretrained(source, config.pretrained_path)
    for block in source.blocks[1::2]:
        nn.init.zeros_(block.ls1.gamma)
        nn.init.zeros_(block.ls2.gamma)
    return source


class DecoderOnlyBlock(nn.Module):
    def __init__(
        self,
        source: nn.Module,
        config: DictConfig,
        variant: str,
        rigidpe_config: DictConfig,
    ):
        super().__init__()
        self.use_rigidpe = variant == "rigidpe"
        self.use_baseline = variant in BASELINE_VARIANTS
        (self.norm1, self.norm2) = (source.norm1, source.norm2)
        if self.use_rigidpe:
            self.attention = RigidAttention(
                source.attn,
                config,
                representation=rigidpe_config.representation,
                vo_pe=bool(rigidpe_config.get("vo_pe", True)),
            )
        elif self.use_baseline:
            self.attention = BaselineAttention(source.attn, config, variant)
        else:
            self.attention = PluckerAttention(source.attn, config)
        (self.layer_scale1, self.layer_scale2) = (source.ls1, source.ls2)
        (self.drop_path1, self.drop_path2) = (source.drop_path1, source.drop_path2)
        self.mlp = source.mlp

    def forward(
        self,
        content: Tensor,
        factors: DenseRigidPositionEncodingFactors
        | ViewGeometry
        | URoPEFactors
        | PRoPEFactors
        | ScopeFactors
        | None,
        *,
        checkpointing: bool = False,
    ) -> Tensor:
        if checkpointing:
            return checkpoint(self._forward, content, factors, use_reentrant=False)
        return self._forward(content, factors)

    def _forward(self, content, factors) -> Tensor:
        if self.use_rigidpe:
            (attention, _) = self.attention(self.norm1(content), factors)
        elif self.use_baseline:
            attention = self.attention(self.norm1(content), factors)
        else:
            attention = self.attention(self.norm1(content))
        content = content + self.drop_path1(self.layer_scale1(attention))
        return content + self.drop_path2(
            self.layer_scale2(self.mlp(self.norm2(content)))
        )


class DecoderOnlyTransformer(nn.Module):
    def __init__(
        self,
        config: DictConfig,
        variant: str,
        rigidpe_config: DictConfig,
        plucker_config: DictConfig,
    ):
        super().__init__()
        if variant not in {"rigidpe", "plucker"} | BASELINE_VARIANTS:
            raise ValueError(f"Unsupported decoder-only positional encoding: {variant}")
        self.variant = variant
        (self.input_size, self.patch_size) = (
            int(config.input_size),
            int(config.patch_size),
        )
        self.embed_dim = int(config.embed_dim)
        self.activation_checkpointing = bool(config.activation_checkpointing)
        self.pixel_center_offset = float(config.rigidpe.pixel_center_offset)
        source = _make_interleaved_source(config)
        self.source_patch_embed = source.patch_embed
        self.source_d_cam = variant == "rigidpe" and bool(
            rigidpe_config.get("source_d_cam", False)
        )
        if self.source_d_cam:
            add_source_direction_channels(self.source_patch_embed)
        if variant == "plucker" or variant in BASELINE_VARIANTS:
            projection = self.source_patch_embed.proj
            channels = 9 if variant == "plucker" else 6
            expanded = nn.Conv2d(
                channels,
                self.embed_dim,
                self.patch_size,
                stride=self.patch_size,
                bias=True,
            )
            with torch.no_grad():
                expanded.weight[:, :3].copy_(projection.weight)
                expanded.weight[:, 3:].zero_()
                expanded.bias.copy_(projection.bias)
            self.source_patch_embed.proj = expanded
            self.source_patch_embed.in_chans = channels
        (cls_position, patch_position) = _token_positions(
            source, self.input_size, self.embed_dim
        )
        self.cls_position = nn.Parameter(cls_position)
        self.source_patch_position = nn.Parameter(patch_position)
        self.target_patch_position = nn.Parameter(patch_position.clone())
        self.cls_token = nn.Parameter(source.cls_token.detach().clone())
        self.register_tokens = (
            nn.Parameter(source.register_tokens.detach().clone())
            if source.register_tokens is not None
            else None
        )
        self.special_tokens_per_view = 1 + int(source.num_register_tokens)
        self.tokens_per_view = (
            self.special_tokens_per_view + (self.input_size // self.patch_size) ** 2
        )
        self.target_patch_embed = nn.Conv2d(
            6 if variant == "plucker" else 3,
            self.embed_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            bias=True,
        )
        if variant == "plucker":
            nn.init.trunc_normal_(
                self.target_patch_embed.weight, std=float(plucker_config.patch_init_std)
            )
            nn.init.zeros_(self.target_patch_embed.bias)
        self.blocks = nn.ModuleList(
            (
                DecoderOnlyBlock(block, config, variant, rigidpe_config)
                for block in source.blocks
            )
        )
        self.norm = source.norm
        self.head = nn.Linear(self.embed_dim, self.patch_size * self.patch_size * 3)
        nn.init.trunc_normal_(self.head.weight, std=float(config.head_init_std))
        nn.init.zeros_(self.head.bias)
        representation = rigidpe_config.get("representation", None)
        pretrained_modules = (self.source_patch_embed, self.norm, *self.blocks[::2])
        self._pretrained_parameter_ids = {
            id(parameter)
            for module in pretrained_modules
            for parameter in module.parameters()
        }
        for parameter in (
            self.cls_position,
            self.source_patch_position,
            self.target_patch_position,
            self.cls_token,
            self.register_tokens,
        ):
            if parameter is not None:
                self._pretrained_parameter_ids.add(id(parameter))
        for block in self.blocks[::2]:
            for module in (
                block.attention.q_norm,
                block.attention.k_norm,
                getattr(block.attention, "rigidpe", None),
            ):
                if module is not None:
                    self._pretrained_parameter_ids.difference_update(
                        (id(parameter) for parameter in module.parameters())
                    )
            if isinstance(block.attention, BaselineAttention):
                self._pretrained_parameter_ids.difference_update(
                    (id(p) for p in block.attention.new_geometry_parameters())
                )

    def pretrained_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if id(p) in self._pretrained_parameter_ids]

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        if self.variant == "urope":
            shared = None
            for index, block in enumerate(self.blocks):
                depths = state_dict.get(f"{prefix}blocks.{index}.attention.depths")
                if depths is None:
                    continue
                depths = depths.detach().cpu()
                if depths.shape != block.attention.depths.shape:
                    raise RuntimeError("URoPE checkpoint has incompatible head depths")
                grouped = depths.reshape(4, -1)
                if (
                    not torch.isfinite(depths).all()
                    or not (depths > 0).all()
                    or (not torch.equal(grouped, grouped[:, :1].expand_as(grouped)))
                    or (shared is not None and (not torch.equal(depths, shared)))
                ):
                    raise RuntimeError(
                        "URoPE cache requires identical depths across layers and within each head group"
                    )
                shared = depths
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _source_tokens(self, images: Tensor, camera: dict[str, Tensor]) -> Tensor:
        (batch, views) = images.shape[:2]
        if self.variant == "plucker":
            images = torch.cat(
                (
                    images,
                    _dense_plucker(
                        camera, self.input_size, self.pixel_center_offset
                    ).to(images.dtype),
                ),
                dim=2,
            )
        elif self.variant in BASELINE_VARIANTS or self.source_d_cam:
            directions = local_direction_map(
                camera["focal"], self.input_size, self.pixel_center_offset
            )
            images = torch.cat((images, directions.to(images.dtype)), dim=2)
        patches = self.source_patch_embed(images.flatten(0, 1))
        patches = patches + self.source_patch_position.to(patches.dtype)
        patches = patches.reshape(batch, views, -1, self.embed_dim)
        cls = (
            (self.cls_token + self.cls_position)
            .to(patches.dtype)[:, None]
            .expand(batch, views, -1, -1)
        )
        registers = (
            patches[:, :, :0]
            if self.register_tokens is None
            else self.register_tokens.to(patches.dtype).expand(batch, views, -1, -1)
        )
        return torch.cat((cls, registers, patches), dim=2).flatten(1, 2)

    def _source_poses(
        self, camera: dict[str, Tensor]
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        (direction, patch_rotation, patch_center) = patch_rays_and_poses(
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
        return (
            torch.cat((special_rotation, patch_rotation), dim=2).flatten(1, 2),
            torch.cat((special_center, patch_center), dim=2).flatten(1, 2),
            None,
        )

    def forward(
        self,
        source_images: Tensor,
        source_camera: dict[str, Tensor],
        target_camera: dict[str, Tensor],
    ) -> Tensor:
        (batch, target_views) = target_camera["focal"].shape[:2]
        source = self._source_tokens(source_images, source_camera)
        target_input = (
            local_direction_map(
                target_camera["focal"], self.input_size, self.pixel_center_offset
            )
            if self.variant != "plucker"
            else _dense_plucker(
                target_camera, self.input_size, self.pixel_center_offset
            )
        )
        targets = (
            self.target_patch_embed(target_input.flatten(0, 1))
            .flatten(2)
            .transpose(1, 2)
        )
        targets = targets + self.target_patch_position.to(targets.dtype)
        targets = targets.reshape(batch, target_views, -1, self.embed_dim)
        factors = None
        if self.variant == "rigidpe":
            rigidpe = self.blocks[0].attention.rigidpe
            (source_rotation, source_center, source_ray) = self._source_poses(
                source_camera
            )
            (direction, target_rotation, target_center) = patch_rays_and_poses(
                target_camera["rotation"],
                target_camera["center"],
                target_camera["focal"],
                image_size=self.input_size,
                patch_size=self.patch_size,
                pixel_center_offset=self.pixel_center_offset,
            )
            prepare_kwargs = {}
            if getattr(rigidpe, "rope2d_dim", 0):
                grid = self.input_size // self.patch_size
                source_xy = patch_grid_xy(
                    grid,
                    grid,
                    device=source.device,
                    special_tokens=self.special_tokens_per_view,
                )
                target_xy = patch_grid_xy(grid, grid, device=source.device)
                prepare_kwargs["patch_xy"] = torch.cat(
                    (
                        source_xy.repeat(source_camera["focal"].shape[1], 1),
                        target_xy.repeat(target_views, 1),
                    )
                )
            factors = rigidpe.prepare(
                torch.cat((source_rotation, target_rotation.flatten(1, 2)), 1),
                torch.cat((source_center, target_center.flatten(1, 2)), 1),
                **prepare_kwargs,
            )
        elif self.variant in BASELINE_VARIANTS:
            factors = prepare_geometry(
                source_camera,
                target_camera,
                image_size=self.input_size,
                patch_size=self.patch_size,
                special_tokens=self.special_tokens_per_view,
                independent=False,
            )
            if self.variant in {"urope", "prope", "ucpe"}:
                attention = self.blocks[0].attention
                dtype = (
                    torch.get_autocast_dtype(source.device.type)
                    if torch.is_autocast_enabled(source.device.type)
                    else source.dtype
                )
                if self.variant == "urope":
                    factors = prepare_urope(
                        factors,
                        attention.depths[:: attention.num_heads // 4],
                        attention.head_dim,
                        dtype,
                    )
                elif self.variant == "ucpe":
                    factors = prepare_ucpe(factors, attention.head_dim, dtype)
                else:
                    factors = prepare_prope(factors, attention.head_dim, dtype)
            elif self.variant == "scope":
                factors = prepare_scope(factors)
        targets = targets.flatten(1, 2)
        source_count = source.shape[1]
        content = torch.cat((source, targets), dim=1)
        for block in self.blocks:
            if (
                self.activation_checkpointing
                and self.training
                and torch.is_grad_enabled()
            ):
                content = block(content, factors, checkpointing=True)
            else:
                content = block(content, factors)
        patches = torch.sigmoid(self.head(self.norm(content[:, source_count:])))
        grid = self.input_size // self.patch_size
        images = patches.reshape(
            batch, target_views, grid, grid, self.patch_size, self.patch_size, 3
        )
        return images.permute(0, 1, 6, 2, 4, 3, 5).reshape(
            batch, target_views, 3, self.input_size, self.input_size
        )


class DecoderOnlyReconstructionModel(RigidPEReconstructionModel):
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
        self.decoder = DecoderOnlyTransformer(
            config.decoder,
            str(config.reconstruction_variant).lower(),
            config.rigidpe,
            config.plucker_baseline,
        )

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
                device=images.device, dtype=torch.int64
            ).reshape(-1)
            if counts.numel() != images.shape[0] or not bool(
                torch.all(counts == images.shape[1])
            ):
                raise RuntimeError(
                    "Camera estimator requires a shared union view count"
                )
        camera = self.get_camera(normalized, gt_camera)
        reconstruction_camera = camera
        source_camera = self._select(reconstruction_camera, source_indices)
        target_camera = self._select(reconstruction_camera, target_indices)
        source_images = torch.gather(
            normalized,
            1,
            source_indices[..., None, None, None].expand(-1, -1, *normalized.shape[2:]),
        )
        reconstruction = self.decoder(source_images, source_camera, target_camera)
        return {
            "images": reconstruction,
            "camera": camera,
            "uses_gt_camera": self.use_gt_camera,
            "reconstruction_camera": reconstruction_camera,
            "source_camera": source_camera,
            "target_camera": target_camera,
        }

    def optimizer_parameter_groups(self, weight_decay: float) -> list[dict[str, Any]]:
        pretrained_ids = {id(p) for p in self.decoder.pretrained_parameters()}
        coupling_ids = set()
        groups = {
            (kind, decay): []
            for kind in ("encoder_pretrained", "new")
            for decay in (True, False)
        }
        for name, parameter in self.named_parameters():
            if not parameter.requires_grad:
                continue
            kind = "encoder_pretrained" if id(parameter) in pretrained_ids else "new"
            decay = id(parameter) not in coupling_ids and uses_weight_decay(
                name, additional_no_decay_suffixes=()
            )
            groups[kind, decay].append(parameter)
        return [
            {
                "params": parameters,
                "group_name": f"{kind}_{('decay' if decay else 'no_decay')}",
                "lr_group": kind,
                "weight_decay": float(weight_decay) if decay else 0.0,
            }
            for ((kind, decay), parameters) in groups.items()
        ]

    def pose_scale_statistics(self) -> dict[str, Tensor]:
        return {}
