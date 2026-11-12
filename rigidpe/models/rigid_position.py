from __future__ import annotations
import itertools
import math
from dataclasses import dataclass
from functools import lru_cache
import torch
from torch import Tensor, nn
from .geometry import compose_c2w, so3_exp_map
from rigidpe.utils.config import representation_blocks


def patch_grid_xy(
    height: int, width: int, *, device, special_tokens: int = 0
) -> Tensor:
    """PRoPE patch coordinates; CLS/register tokens use the image center."""
    (y, x) = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.float32),
        torch.arange(width, device=device, dtype=torch.float32),
        indexing="ij",
    )
    patches = torch.stack((x, y), -1).reshape(-1, 2)
    center = patches.new_tensor(((width - 1) / 2, (height - 1) / 2))
    return torch.cat((center.expand(special_tokens, 2), patches))


def smooth_bound_vector_norm(vector: Tensor, maximum_norm: float) -> Tensor:
    """Smoothly map an unconstrained vector to an open ball of the given radius."""
    if not math.isfinite(maximum_norm) or maximum_norm <= 0.0:
        raise ValueError("maximum_norm must be finite and positive")
    vector_f = vector.float()
    scale = torch.rsqrt(
        1.0 + vector_f.square().sum(dim=-1, keepdim=True) / maximum_norm**2
    )
    return vector_f * scale


def compose_local_pose_update(
    rotation: Tensor,
    center: Tensor,
    update: Tensor,
    rotation_update_tau: float,
    translation_update_tau: float,
) -> tuple[Tensor, Tensor]:
    """Right-compose a bounded local Lie-rotation/translation pose update."""
    if update.shape[-1] != 6:
        raise ValueError(
            f"Expected a 6D [axis-angle, translation] update, got {tuple(update.shape)}"
        )
    with torch.autocast(device_type=rotation.device.type, enabled=False):
        (rotation_f, center_f, update_f) = (
            rotation.float(),
            center.float(),
            update.float(),
        )
        delta_rotation = so3_exp_map(
            smooth_bound_vector_norm(update_f[..., :3], rotation_update_tau)
        )
        delta_center = smooth_bound_vector_norm(
            update_f[..., 3:], translation_update_tau
        )
        return (
            rotation_f @ delta_rotation,
            center_f + torch.einsum("...ij,...j->...i", rotation_f, delta_center),
        )


def signed_permutation_rotations(device: torch.device | None = None) -> Tensor:
    """The 24 orientation-preserving signed permutation matrices, identity first."""
    matrices: list[Tensor] = []
    for permutation in itertools.permutations(range(3)):
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            matrix = torch.zeros(3, 3)
            for column, row in enumerate(permutation):
                matrix[row, column] = signs[column]
            if torch.linalg.det(matrix) > 0.5:
                matrices.append(matrix)
    identity = torch.eye(3)
    matrices.sort(key=lambda matrix: 0 if torch.equal(matrix, identity) else 1)
    result = torch.stack(matrices)
    if result.shape != (24, 3, 3):
        raise RuntimeError(
            f"Expected 24 signed-permutation rotations, got {tuple(result.shape)}"
        )
    return result.to(device=device)


def make_latent_canonical_rotations(latent_count: int) -> Tensor:
    latent_count = int(latent_count)
    if latent_count <= 0 or latent_count % 25:
        raise ValueError(
            f"Latent count must be a positive multiple of 25, got {latent_count}"
        )
    part_count = latent_count // 25
    identity_count = 2 * part_count
    other_count = part_count
    rotations = signed_permutation_rotations()
    values = []
    for index, rotation in enumerate(rotations):
        count = identity_count if index == 0 else other_count
        values.extend([rotation] * count)
    result = torch.stack(values)
    if result.shape != (latent_count, 3, 3):
        raise RuntimeError(
            f"Canonical latent construction produced {tuple(result.shape)}, expected ({latent_count}, 3, 3)"
        )
    return result


def patch_rays_and_poses(
    rotation: Tensor,
    center: Tensor,
    focal: Tensor,
    *,
    image_size: int,
    patch_size: int,
    pixel_center_offset: float = 0.5,
) -> tuple[Tensor, Tensor, Tensor]:
    """Lift patch centers to camera rays and c2w token poses.

    Returns local unit directions, token rotations, and token centers in row-major
    patch order.  OpenCV camera axes and a centered principal point are assumed.
    """
    if image_size % patch_size:
        raise ValueError("image_size must be divisible by patch_size")
    with torch.autocast(device_type=rotation.device.type, enabled=False):
        rotation_f = rotation.float()
        center_f = center.float()
        focal_f = focal.float()
        patch_center = (float(patch_size) - 1.0) * 0.5 + float(pixel_center_offset)
        coordinate = torch.arange(
            0, image_size, patch_size, device=rotation.device, dtype=torch.float32
        )
        (y, x) = torch.meshgrid(
            coordinate + patch_center, coordinate + patch_center, indexing="ij"
        )
        x = x - float(image_size) / 2.0
        y = y - float(image_size) / 2.0
        if focal_f.shape[-1] not in (1, 2):
            raise ValueError(
                f"Expected one or two focal axes, got {tuple(focal_f.shape)}"
            )
        x = x / focal_f[..., 0, None, None]
        y = y / focal_f[..., -1, None, None]
        direction = torch.stack((x, y, torch.ones_like(x)), dim=-1)
        direction = torch.nn.functional.normalize(direction, dim=-1, eps=1e-08)
        (dx, dy, dz) = direction.unbind(dim=-1)
        zero = torch.zeros_like(dx)
        skew = torch.stack(
            (
                torch.stack((zero, zero, dx), dim=-1),
                torch.stack((zero, zero, dy), dim=-1),
                torch.stack((-dx, -dy, zero), dim=-1),
            ),
            dim=-2,
        )
        identity = torch.eye(3, dtype=skew.dtype, device=skew.device)
        local_rotation = identity + skew + skew @ skew / (1.0 + dz)[..., None, None]
        token_rotation = torch.einsum(
            "...ij,...hwjk->...hwik", rotation_f, local_rotation
        )
        token_center = center_f[..., None, None, :].expand(*direction.shape[:-1], 3)
        patch_count = (image_size // patch_size) ** 2
        return (
            direction.reshape(*direction.shape[:-3], patch_count, 3),
            token_rotation.reshape(*token_rotation.shape[:-4], patch_count, 3, 3),
            token_center.reshape(*token_center.shape[:-3], patch_count, 3),
        )


def local_direction_map(
    focal: Tensor, image_size: int, pixel_center_offset: float = 0.5
) -> Tensor:
    """Return normalized camera-frame pinhole directions as [B,N,3,H,W]."""
    with torch.autocast(device_type=focal.device.type, enabled=False):
        focal_f = focal.float()
        coordinate = torch.arange(image_size, dtype=torch.float32, device=focal.device)
        (y, x) = torch.meshgrid(coordinate, coordinate, indexing="ij")
        x = x + float(pixel_center_offset) - float(image_size) / 2.0
        y = y + float(pixel_center_offset) - float(image_size) / 2.0
        x = x / focal_f[..., 0, None, None]
        y = y / focal_f[..., -1, None, None]
        direction = torch.stack((x, y, torch.ones_like(x)), dim=-1)
        direction = torch.nn.functional.normalize(direction, dim=-1, eps=1e-08)
        return direction.permute(0, 1, 4, 2, 3).contiguous()


@lru_cache(maxsize=None)
def _wigner_3j(a: int, b: int, c: int) -> Tensor:
    from e3nn import o3

    return o3.wigner_3j(a, b, c, dtype=torch.float64, device="cpu")


def coupling_basis(a: int, b: int) -> Tensor:
    """K[k,i,j], with C_01=t^T, C_10=t and C_11=[t]_x."""
    if min(a, b) < 0 or abs(a - b) > 1 or a + b == 0:
        raise ValueError("Require a,b >= 0, |a-b| <= 1 and a+b >= 1")
    scale = math.sqrt(b * (b + 1) * (2 * b + 1) if a == b else 2 * max(a, b) + 1)
    return (scale * _wigner_3j(1, b, a).permute(0, 2, 1)).contiguous()


class PolynomialSE3(nn.Module):
    """Cache constants once; compute each distinct D_l and C_ab once per pose.

    D_l = A_l (R tensor D_{l-1}) A_l^T, where rows of A_l are
    orthonormal Clebsch-Gordan coefficients for 1 x (l-1) -> l.
    Ascending/descending couplings share a matrix through a transpose view.
    Low-order couplings use explicit dot/cross kernels in rigid_position.py.
    """

    def __init__(
        self,
        blocks: tuple[tuple[int, int, int], ...],
        *,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.max_degree = max((max(a, b) for (a, b, _) in blocks))
        self.pairs = tuple(
            sorted({(min(a, b), max(a, b)) for (a, b, _) in blocks if max(a, b) > 1})
        )
        self.sizes = tuple(((2 * a + 1) * (2 * b + 1) for (a, b) in self.pairs))
        for degree in range(2, self.max_degree + 1):
            projection = math.sqrt(2 * degree + 1) * _wigner_3j(1, degree - 1, degree)
            self.register_buffer(
                f"cg_{degree}",
                projection.permute(2, 0, 1).contiguous().to(dtype=dtype),
                persistent=False,
            )
        packed = (
            torch.cat([coupling_basis(a, b).flatten(1) for (a, b) in self.pairs], dim=1)
            if self.pairs
            else torch.empty(3, 0, dtype=torch.float64)
        )
        self.register_buffer(
            "coupling_coefficients", packed.to(dtype=dtype), persistent=False
        )

    def rotations(self, rotation: Tensor, *, matmul=None) -> tuple[Tensor, ...]:
        """Return D_2,...,D_max; D_0=1 and D_1=R need no construction."""
        previous = rotation
        result = []
        for degree in range(2, self.max_degree + 1):
            projection = getattr(self, f"cg_{degree}").to(dtype=rotation.dtype)
            if matmul is None:
                partial = torch.einsum("aiu,...ij->...aju", projection, rotation)
                partial = torch.einsum("...aju,...uv->...ajv", partial, previous)
                previous = partial.flatten(-2) @ projection.flatten(1).T
            else:
                (a, _, u) = projection.shape
                partial = matmul(
                    projection.permute(0, 2, 1).reshape(a * u, 3), rotation
                )
                partial = partial.reshape(*rotation.shape[:-2], a, u, 3).transpose(
                    -1, -2
                )
                partial = matmul(
                    partial.reshape(*rotation.shape[:-2], a * 3, u), previous
                )
                previous = matmul(
                    partial.reshape(*rotation.shape[:-2], a, 3 * u),
                    projection.flatten(1).T,
                )
            result.append(previous)
        return tuple(result)

    def forward(
        self, rotation: Tensor, center: Tensor
    ) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...]]:
        rotations = self.rotations(rotation)
        packed = center @ self.coupling_coefficients.to(dtype=center.dtype)
        couplings = tuple(
            (
                value.reshape(*center.shape[:-1], 2 * a + 1, 2 * b + 1)
                for (value, (a, b)) in zip(packed.split(self.sizes, dim=-1), self.pairs)
            )
        )
        return (rotations, couplings)


def poses_to_homogeneous(rotation: Tensor, center: Tensor) -> Tensor:
    return compose_c2w(rotation, center)


@dataclass(frozen=True)
class DenseRigidPositionEncodingFactors:
    """A forward and an inverse representation matrix for each position."""

    matrices: tuple[tuple[Tensor, Tensor], ...]

    @property
    def sequence_length(self) -> int:
        return self.matrices[0][0].shape[1]

    def map_tensors(self, function):
        return DenseRigidPositionEncodingFactors(
            tuple((tuple((function(x) for x in pair)) for pair in self.matrices))
        )


class DenseRigidPositionEncoding(nn.Module):
    """SE(3) positional encoding with dense matrices shared across attention heads.

    Q is transformed by rho(g)^(-T), K/V by rho(g), and the aggregated
    value by rho(g)^(-1). Geometry is constructed in FP32, then represented
    in the feature computation dtype. Each cache lives for one forward pass.
    """

    def __init__(
        self,
        *,
        representation: str = "higher_order",
        num_heads: int = 12,
        head_dim: int = 64,
    ):
        super().__init__()
        self.representation = representation
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.rope2d_dim = 32 if representation == "low_order_rope2d" else 0
        self.blocks = (
            ((1, 1, 2), (1, 0, 3), (0, 1, 2))
            if self.rope2d_dim
            else representation_blocks(representation)
        )
        if (
            sum(((2 * a + 2 * b + 2) * copies for (a, b, copies) in self.blocks))
            + self.rope2d_dim
            != head_dim
        ):
            raise ValueError("Representation dimensions must fill the attention head")
        self.register_buffer(
            "representation_layout", torch.tensor(self.blocks, dtype=torch.int64)
        )
        self.polynomial = PolynomialSE3(self.blocks)
        self.coupling_indices = {
            pair: i for (i, pair) in enumerate(self.polynomial.pairs)
        }
        self.pairs = tuple(sorted({(a, b) for (a, b, _) in self.blocks}))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        layout = state_dict.get(prefix + "representation_layout")
        if layout is not None and (
            not torch.equal(layout.cpu(), self.representation_layout.cpu())
        ):
            raise RuntimeError("SE(3) representation layout differs from checkpoint")
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def prepare(
        self, rotation: Tensor, center: Tensor, *, patch_xy: Tensor | None = None
    ):
        if (
            rotation.ndim != 4
            or rotation.shape[-2:] != (3, 3)
            or center.shape != rotation.shape[:-1]
        ):
            raise ValueError("Expected rotation [B,S,3,3] and center [B,S,3]")
        dtype = (
            torch.get_autocast_dtype(rotation.device.type)
            if torch.is_autocast_enabled(rotation.device.type)
            else rotation.dtype
        )
        with torch.autocast(device_type=rotation.device.type, enabled=False):
            (r, t) = (rotation.float(), center.float())
            (wigner, coupling) = self.polynomial(r, t)

            def d(degree):
                return (
                    r.new_ones(*r.shape[:-2], 1, 1)
                    if degree == 0
                    else r
                    if degree == 1
                    else wigner[degree - 2]
                )

            blocks = {}
            for a, b in self.pairs:
                (da, db) = (d(a), d(b))
                if (a, b) == (0, 1):
                    c = t.unsqueeze(-2)
                elif (a, b) == (1, 0):
                    c = t.unsqueeze(-1)
                elif (a, b) == (1, 1):
                    (x, y, z) = t.unbind(-1)
                    zero = torch.zeros_like(x)
                    c = torch.stack(
                        (zero, -z, y, z, zero, -x, -y, x, zero), -1
                    ).reshape(*t.shape[:-1], 3, 3)
                else:
                    c = coupling[self.coupling_indices[min(a, b), max(a, b)]]
                    if a > b:
                        c = c.transpose(-1, -2)
                zeros = r.new_zeros(*r.shape[:-2], db.shape[-1], da.shape[-1])
                blocks[a, b] = (
                    torch.cat(
                        (torch.cat((da, c @ db), -1), torch.cat((zeros, db), -1)), -2
                    ).to(dtype),
                    torch.cat(
                        (
                            torch.cat(
                                (da.transpose(-1, -2), -da.transpose(-1, -2) @ c), -1
                            ),
                            torch.cat((zeros, db.transpose(-1, -2)), -1),
                        ),
                        -2,
                    ).to(dtype),
                )
            rotary = None
            if self.rope2d_dim:
                if patch_xy is None:
                    raise ValueError("Hybrid encoding requires patch coordinates")
                xy = patch_xy.float()
                if xy.ndim == 2:
                    xy = xy.unsqueeze(0)
                if (
                    xy.ndim != 3
                    or xy.shape[0] not in (1, r.shape[0])
                    or xy.shape[1:] != (r.shape[1], 2)
                ):
                    raise ValueError("Expected patch coordinates [S,2] or [B,S,2]")
                frequencies = 100.0 ** (-torch.arange(8, device=r.device).float() / 8)
                angles = xy[..., None] * frequencies
                (cosine, sine) = (
                    torch.diag_embed(angles.cos()),
                    torch.diag_embed(angles.sin()),
                )
                axes = torch.cat(
                    (torch.cat((cosine, sine), -1), torch.cat((-sine, cosine), -1)), -2
                )
                rotary = torch.cat(
                    (
                        torch.nn.functional.pad(axes[..., 0, :, :], (0, 16)),
                        torch.nn.functional.pad(axes[..., 1, :, :], (16, 0)),
                    ),
                    -2,
                )
                rotary = rotary.to(dtype).expand(r.shape[0], -1, -1, -1)
            result = []
            for direction in range(2):
                rows = []
                offset = 0
                for a, b, copies in self.blocks:
                    matrix = blocks[a, b][direction]
                    size = matrix.shape[-1]
                    for _ in range(copies):
                        rows.append(
                            torch.nn.functional.pad(
                                matrix, (offset, self.head_dim - offset - size)
                            )
                        )
                        offset += size
                if rotary is not None:
                    matrix = rotary if direction == 0 else rotary.transpose(-1, -2)
                    rows.append(torch.nn.functional.pad(matrix, (offset, 0)))
                result.append(torch.cat(rows, -2))
            return DenseRigidPositionEncodingFactors((tuple(result),))

    @staticmethod
    def concatenate_factors(first, second):
        return DenseRigidPositionEncodingFactors(
            (
                tuple(
                    (
                        torch.cat((a, b), 1)
                        for (a, b) in zip(first.matrices[0], second.matrices[0])
                    )
                ),
            )
        )

    @staticmethod
    def _bmm(matrix, values):
        (b, s, h, d) = values.shape
        matrix = matrix.to(values.dtype)
        if matrix.shape[0] == 1 and b != 1:
            columns = values.permute(1, 3, 0, 2).reshape(s, d, b * h)
            output = torch.bmm(matrix[0], columns)
            return output.reshape(s, d, b, h).permute(2, 0, 3, 1).contiguous()
        output = torch.bmm(
            matrix.reshape(b * s, d, d), values.reshape(b * s, h, d).transpose(1, 2)
        )
        return output.transpose(1, 2).reshape(b, s, h, d).contiguous()

    def transform_qkv(self, query, key, value, factors, *, transform_value=True):
        for x in (query, key, value):
            if x.shape[1] != factors.sequence_length or x.shape[-2:] != (
                self.num_heads,
                self.head_dim,
            ):
                raise ValueError("Invalid Q/K/V shape for positional matrices")
        with torch.autocast(device_type=query.device.type, enabled=False):
            (matrix, inverse) = factors.matrices[0]
            q = self._bmm(inverse.transpose(-1, -2), query)
            if transform_value:
                (k, v) = self._bmm(matrix, torch.cat((key, value), 2)).split(
                    key.shape[2], 2
                )
            else:
                (k, v) = (self._bmm(matrix, key), value)
            return (q, k, v)

    def forward(self, values, factors, mode):
        if mode != "output" or values.shape[1] != factors.sequence_length:
            raise ValueError(
                "Expected the attention output with matching positional matrices"
            )
        with torch.autocast(device_type=values.device.type, enabled=False):
            return self._bmm(factors.matrices[0][1], values)
