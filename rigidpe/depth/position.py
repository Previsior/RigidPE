"""Camera PE adapters for UniMatch's paired, single-head feature attention.

PRoPE: liruilong940607/prope/prope/torch.py.
URoPE: Applied-Intuition-Open-Source/URoPE/urope/urope.py.
RayRoPE: Lucas-707/RayRoPE/pos_enc/rayrope_cross_attention.py.
The rotary equations follow the existing rigidpe.models.decoder_only_rec port.
Full intrinsics (including off-center principal points) are used throughout.
"""

from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F
from rigidpe.models.rigid_position import DenseRigidPositionEncoding

RAYROPE_FREQUENCY_COUNTS = (6, 6, 4, 6, 6, 6, 6, 6, 6, 4, 4, 4)


def swap_views(x):
    """Batch layout is [all ref images, all target images], as in UniMatch."""
    return torch.cat(x.chunk(2, 0)[::-1], 0)


def inverse_pose(pose):
    rotation = pose[..., :3, :3].transpose(-1, -2)
    translation = -(rotation @ pose[..., :3, 3:4])
    out = torch.cat((rotation, translation), -1)
    bottom = pose.new_tensor([0.0, 0.0, 0.0, 1.0]).expand(*pose.shape[:-2], 1, 4)
    return torch.cat((out, bottom), -2)


def rotary_coefficients(xy, dim):
    frequency = 100.0 ** (
        -torch.arange(dim // 4, device=xy.device).float() / (dim // 4)
    )
    angles = xy[..., None] * frequency
    return tuple(
        ((angles[..., axis, :].cos(), angles[..., axis, :].sin()) for axis in (0, 1))
    )


def rotate(x, coeffs, inverse=False):
    (cos, sin) = coeffs
    (a, b) = x.chunk(2, -1)
    if inverse:
        return torch.cat((cos * a - sin * b, sin * a + cos * b), -1)
    return torch.cat((cos * a + sin * b, -sin * a + cos * b), -1)


def rotate_xy(x, coeffs, inverse=False):
    return torch.cat(
        [rotate(a, c, inverse) for (a, c) in zip(x.chunk(2, -1), coeffs)], -1
    )


def project_features(x, matrix):
    shape = x.shape
    return torch.einsum(
        "bij,bnkj->bnki", matrix, x.reshape(*shape[:-1], -1, 4)
    ).reshape(shape)


def patch_rotation(rays):
    """Minimal rotation from +Z to the patch-center ray, in the existing RigidPE gauge."""
    unit = F.normalize(rays, dim=-1)
    (x, y, z) = unit.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, zero, x, zero, zero, y, -x, -y, zero), -1).unflatten(
        -1, (3, 3)
    )
    return (
        torch.eye(3, device=rays.device) + skew + skew @ skew / (1 + z)[..., None, None]
    )


class GeometryEncoding(nn.Module):
    def __init__(self, method, representation):
        super().__init__()
        if method not in {"rigidpe", "prope", "rayrope", "urope"}:
            raise ValueError(f"Unknown positional encoding: {method}")
        self.method = method
        if method == "rigidpe":
            if representation not in {"low_order", "higher_order"}:
                raise ValueError(
                    "RigidPE representation must be low_order or higher_order"
                )
            self.rigidpe = DenseRigidPositionEncoding(
                num_heads=2, head_dim=64, representation=representation
            )
        if method == "rayrope":
            frequencies = []
            for period in (4.0, 8.0, 80.0):
                lo = torch.tensor(2 * math.pi / period).log()
                hi = torch.tensor(2 * math.pi / (period / 3.0**5)).log()
                frequencies.append(torch.linspace(lo, hi, 6).exp())
            self.register_buffer(
                "frequencies", torch.stack(frequencies), persistent=False
            )
            indices = [
                12 * f + c
                for f in range(6)
                for (c, count) in enumerate(RAYROPE_FREQUENCY_COUNTS)
                if f < count
            ]
            self.register_buffer(
                "frequency_indices", torch.tensor(indices), persistent=False
            )

    def prepare(self, intrinsics, pose, h, w, image_size):
        with torch.autocast(device_type=pose.device.type, enabled=False):
            return self._prepare(intrinsics.float(), pose.float(), h, w, image_size)

    def _prepare(self, intrinsics, pose, h, w, image_size):
        b = pose.shape[0]
        (image_h, image_w) = image_size
        scale = intrinsics.new_tensor([image_w / w, image_h / h])
        (y, x) = torch.meshgrid(
            torch.arange(h, device=pose.device),
            torch.arange(w, device=pose.device),
            indexing="ij",
        )
        grid = torch.stack((x, y), -1).reshape(-1, 2).float()
        pixels = (grid + 0.5) * scale
        corners = (
            grid[:, None] + grid.new_tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        ) * scale
        k = torch.cat((intrinsics, intrinsics), 0)
        k_inv = torch.linalg.inv(k)
        rays = torch.einsum("bij,nj->bni", k_inv, F.pad(pixels, (0, 1), value=1))
        c2w = torch.cat(
            (torch.eye(4, device=pose.device).expand(b, 4, 4), inverse_pose(pose)), 0
        )
        (rotation, center) = (c2w[:, :3, :3], c2w[:, :3, 3])
        if self.method == "rigidpe":
            token_r = rotation[:, None] @ patch_rotation(rays)
            token_t = center[:, None].expand(-1, h * w, -1)
            dense = self.rigidpe.prepare(token_r, token_t)
            return dense
        normalizer = k.new_tensor(
            [[1 / image_w, 0, -0.5], [0, 1 / image_h, -0.5], [0, 0, 1]]
        )
        kn = normalizer @ k
        if self.method == "prope":
            lifted = torch.eye(4, device=pose.device).expand(2 * b, 4, 4).clone()
            lifted[:, :3, :3] = kn
            projection = lifted @ inverse_pose(c2w)
            return dict(
                projection=projection,
                inverse=torch.linalg.inv(projection),
                rotary=rotary_coefficients(grid[None], 64),
            )
        relative = inverse_pose(c2w) @ swap_views(c2w)
        other_center = relative[:, :3, 3]
        other_direction = torch.einsum(
            "bij,bnj->bni", relative[:, :3, :3], swap_views(rays)
        )
        corner_rays = torch.einsum(
            "bij,nrj->bnri", k_inv, F.pad(corners, (0, 1), value=1)
        )
        other_corners = torch.einsum(
            "bij,bnrj->bnri", relative[:, :3, :3], swap_views(corner_rays)
        )
        return dict(
            query_direction=torch.einsum("bij,bnrj->bnri", kn, corner_rays),
            key_direction=torch.einsum("bij,bnrj->bnri", kn, other_corners),
            key_center=other_center,
            key_projected_center=torch.einsum("bij,bj->bi", kn, other_center),
        )

    def ray_coefficients(self, raw, direction, center, projected_center):
        (logd, sigma) = raw.unbind(-1)
        depths = (
            torch.stack((logd - sigma, logd + sigma))
            .clamp(max=3)
            .exp()
            .clamp(0.01, 100.0)
        )
        inv_depth = depths.reciprocal()[..., None, None]
        points = direction[None] + projected_center[None, :, None, None] * inv_depth
        unit = points / (points.norm(dim=-1, keepdim=True) + 1e-06)
        z = (points[..., 2:3].square() + 1e-09).sqrt().clamp_min(0.0001)
        disparity = (inv_depth.clamp_min(0.0001) / z).squeeze(-1).clamp(0, 20)
        positions = (
            center[:, None].expand(-1, raw.shape[1], -1),
            unit[..., :2].flatten(-2),
            disparity,
        )
        (cs, ss) = ([], [])
        for i, pos in enumerate(positions):
            angles = pos[..., None, :] * self.frequencies[i, :, None]
            if i:
                (a, b) = angles.unbind(0)
                close = torch.isclose(a, b, atol=0.01, rtol=0)
                delta = torch.where(close, torch.ones_like(a), b - a)
                c = torch.where(close, a.cos(), (b.sin() - a.sin()) / delta)
                s = torch.where(close, a.sin(), (a.cos() - b.cos()) / delta)
            else:
                (c, s) = (angles.cos(), angles.sin())
            cs.append(c)
            ss.append(s)
        return tuple(
            (
                torch.cat(values, -1)
                .flatten(-2)
                .index_select(-1, self.frequency_indices)
                for values in (cs, ss)
            )
        )

    def encode(self, q, k, v, cache, cross, depths=None):
        if self.method == "rigidpe":
            if cross:
                (k, v) = (swap_views(k), swap_views(v))
            (q, k, v) = self.rigidpe.transform_qkv(
                *(x.unflatten(-1, (2, 64)) for x in (q, k, v)), cache
            )
            (q, k, v) = (x.flatten(-2) for x in (q, k, v))
            return (
                q,
                swap_views(k) if cross else k,
                swap_views(v) if cross else v,
                None,
            )
        if self.method == "prope":

            def transform(x, matrix):
                (a, b) = x.chunk(2, -1)
                return torch.cat(
                    (project_features(a, matrix), rotate_xy(b, cache["rotary"])), -1
                )

            matrix = swap_views(cache["inverse"]) if cross else cache["inverse"]
            return (
                transform(q, cache["projection"].transpose(-1, -2)),
                transform(k, matrix),
                transform(v, matrix),
                None,
            )
        zero = torch.zeros_like(cache["key_center"])
        qc = self.ray_coefficients(depths[0], cache["query_direction"], zero, zero)
        kc = self.ray_coefficients(
            depths[1],
            cache["key_direction"],
            cache["key_center"],
            cache["key_projected_center"],
        )
        return (rotate(q, qc), rotate(k, kc), rotate(v, kc), qc)

    def decode(self, x, cache, output_factors):
        if self.method == "rigidpe":
            return self.rigidpe(x.unflatten(-1, (2, 64)), cache, "output").flatten(-2)
        if self.method == "prope":
            (a, b) = x.chunk(2, -1)
            return torch.cat(
                (
                    project_features(a, cache["projection"]),
                    rotate_xy(b, cache["rotary"], True),
                ),
                -1,
            )
        return rotate(x, output_factors, True)
