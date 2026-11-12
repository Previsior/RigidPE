from __future__ import annotations
import torch
import torch.nn.functional as F
from torch import Tensor


def so3_exp_map(rotation_vector: Tensor) -> Tensor:
    """Exponentiate an axis-angle vector to SO(3) in FP32.

    Uses the Rodrigues coefficients' Taylor expansions close to zero, where
    their direct trigonometric forms suffer from cancellation.  The returned
    matrix is token/camera-to-world under this project's column-vector
    convention when right-composed onto a c2w rotation.
    """
    if rotation_vector.shape[-1] != 3:
        raise ValueError(
            f"Expected axis-angle vectors [...,3], got {tuple(rotation_vector.shape)}"
        )
    with torch.autocast(device_type=rotation_vector.device.type, enabled=False):
        omega = rotation_vector.float()
        theta_squared = omega.square().sum(dim=-1, keepdim=True)
        theta_fourth = theta_squared.square()
        theta = theta_squared.clamp_min(1e-08).sqrt()
        small = theta_squared < 0.0001
        first_small = 1.0 - theta_squared / 6.0 + theta_fourth / 120.0
        second_small = 0.5 - theta_squared / 24.0 + theta_fourth / 720.0
        first_large = torch.sin(theta) / theta.clamp_min(0.0001)
        second_large = (1.0 - torch.cos(theta)) / theta_squared.clamp_min(1e-08)
        first = torch.where(small, first_small, first_large)
        second = torch.where(small, second_small, second_large)
        zero = torch.zeros_like(omega[..., 0])
        (wx, wy, wz) = omega.unbind(dim=-1)
        skew = torch.stack(
            (zero, -wz, wy, wz, zero, -wx, -wy, wx, zero), dim=-1
        ).reshape(*omega.shape[:-1], 3, 3)
        identity = torch.eye(3, dtype=omega.dtype, device=omega.device)
        return identity + first[..., None] * skew + second[..., None] * (skew @ skew)


def rotation_6d_to_matrix(rotation_6d: Tensor, eps: float = 1e-06) -> Tensor:
    """Map two c2w column vectors to SO(3) using FP32 Gram--Schmidt."""
    with torch.autocast(device_type=rotation_6d.device.type, enabled=False):
        values = rotation_6d.float()
        (a1, a2) = (values[..., 0:3], values[..., 3:6])
        b1 = F.normalize(a1, dim=-1, eps=float(eps))
        b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
        b2 = F.normalize(b2, dim=-1, eps=float(eps))
        b3 = torch.cross(b1, b2, dim=-1)
        return torch.stack((b1, b2, b3), dim=-1)


class _SO3SVDProjection(torch.autograd.Function):
    """Closest-SO(3) SVD projection with its analytic VJP.

    The backward differentiates the combined projection instead of the
    individual SVD factors. This remains well-conditioned at repeated positive
    singular values (including the identity). Only genuinely non-unique
    projection directions are clipped by a scale-relative threshold.
    """

    @staticmethod
    def forward(ctx, matrix: Tensor, relative_eps: float) -> Tensor:
        if matrix.shape[-2:] != (3, 3):
            raise ValueError(f"Expected matrices [...,3,3], got {tuple(matrix.shape)}")
        if not matrix.is_floating_point():
            raise TypeError(
                f"SO(3) projection requires floating-point input, got {matrix.dtype}"
            )
        input_dtype = matrix.dtype
        compute_dtype = torch.float64 if input_dtype == torch.float64 else torch.float32
        values = matrix.to(dtype=compute_dtype)
        (u, singular_values, vh) = torch.linalg.svd(values, full_matrices=False)
        determinant = torch.linalg.det(u @ vh)
        orientation = torch.where(
            determinant >= 0.0,
            torch.ones_like(determinant),
            -torch.ones_like(determinant),
        )
        diagonal = torch.stack(
            (torch.ones_like(orientation), torch.ones_like(orientation), orientation),
            dim=-1,
        )
        rotation = u * diagonal.unsqueeze(-2) @ vh
        ctx.save_for_backward(u, singular_values, vh, diagonal)
        ctx.relative_eps = float(relative_eps)
        ctx.input_dtype = input_dtype
        return rotation.to(dtype=input_dtype)

    @staticmethod
    def backward(ctx, grad_rotation: Tensor) -> tuple[Tensor | None, None]:
        if grad_rotation is None or not ctx.needs_input_grad[0]:
            return (None, None)
        (u, singular_values, vh, diagonal) = ctx.saved_tensors
        gradient = grad_rotation.to(dtype=u.dtype)
        v = vh.transpose(-1, -2)
        signed_values = singular_values * diagonal
        transformed = u.transpose(-1, -2) @ gradient @ v
        transformed = diagonal.unsqueeze(-1) * transformed
        denominator = signed_values.unsqueeze(-1) + signed_values.unsqueeze(-2)
        scale = singular_values[..., 0] + singular_values[..., 1]
        threshold = (ctx.relative_eps * scale).unsqueeze(-1).unsqueeze(-1)
        threshold = threshold.clamp_min(torch.finfo(singular_values.dtype).tiny)
        inverse = torch.sign(denominator) / denominator.abs().clamp_min(threshold)
        inverse = torch.where(denominator == 0.0, torch.zeros_like(inverse), inverse)
        diagonal_mask = torch.eye(3, dtype=torch.bool, device=denominator.device)
        inverse = inverse.masked_fill(diagonal_mask, 0.0)
        skew_basis = (transformed - transformed.transpose(-1, -2)) * inverse
        grad_matrix = u @ (diagonal.unsqueeze(-1) * skew_basis) @ vh
        return (grad_matrix.to(dtype=ctx.input_dtype), None)


def project_to_so3_svd(matrix: Tensor, relative_eps: float = 1e-06) -> Tensor:
    """Project arbitrary 3x3 matrices to SO(3) with a stable custom backward."""
    if float(relative_eps) <= 0.0:
        raise ValueError(f"relative_eps must be positive, got {relative_eps}")
    return _SO3SVDProjection.apply(matrix, float(relative_eps))


def compose_c2w(rotation: Tensor, center: Tensor) -> Tensor:
    shape = rotation.shape[:-2]
    transform = torch.zeros(*shape, 4, 4, dtype=rotation.dtype, device=rotation.device)
    transform[..., :3, :3] = rotation
    transform[..., :3, 3] = center
    transform[..., 3, 3] = 1.0
    return transform


def ground_truth_camera(
    batch: dict[str, Tensor], dataset_kind: str
) -> dict[str, Tensor]:
    """Use raw GT poses with a fixed unit conversion, never per-sample scaling."""
    divisors = {"dl3dv": 3.2, "objaverse": 8.0}
    divisor = divisors[dataset_kind.lower()]
    c2w = batch["c2w_raw"].detach().float().clone()
    c2w[..., :3, 3] /= divisor
    focal = batch["focal"].detach().float()
    return {
        "rotation": c2w[..., :3, :3],
        "center": c2w[..., :3, 3],
        "c2w": c2w,
        "focal": focal,
        "log_focal": focal.log(),
    }


def require_gt_camera(
    camera: dict[str, Tensor] | None, images: Tensor
) -> dict[str, Tensor]:
    if camera is None:
        raise ValueError(
            "model.use_gt_camera=true requires gt_camera from the batch's c2w_raw"
        )
    if camera["c2w"].shape != (*images.shape[:2], 4, 4):
        raise ValueError("GT cameras must match the image batch and union view count")
    return camera


def lift_to_plucker_rays(
    rotation: Tensor,
    center: Tensor,
    focal: Tensor,
    height: int,
    width: int,
    pixel_center_offset: float = 0.5,
) -> Tensor:
    """Return OpenCV-camera rays in world coordinates with channels [d, m]."""
    rotation = rotation.float()
    center = center.float()
    focal = focal.float()
    (y, x) = torch.meshgrid(
        torch.arange(height, dtype=torch.float32, device=rotation.device),
        torch.arange(width, dtype=torch.float32, device=rotation.device),
        indexing="ij",
    )
    offset = float(pixel_center_offset)
    x = x + offset - float(width) / 2.0
    y = y + offset - float(height) / 2.0
    if focal.shape[-1] not in (1, 2):
        raise ValueError(f"Expected one or two focal axes, got {tuple(focal.shape)}")
    focal_x = focal[..., 0, None, None]
    focal_y = focal[..., -1, None, None]
    x = x / focal_x
    y = y / focal_y
    one = torch.ones_like(x)
    direction_camera = torch.stack((x, y, one), dim=-1)
    direction_camera = F.normalize(direction_camera, dim=-1, eps=1e-08)
    direction_world = torch.einsum("...ij,...hwj->...hwi", rotation, direction_camera)
    moment = torch.cross(
        center[..., None, None, :].expand_as(direction_world), direction_world, dim=-1
    )
    return (
        torch.cat((direction_world, moment), dim=-1).permute(0, 1, 4, 2, 3).contiguous()
    )


def lift_to_plucker_patch_rays(
    rotation: Tensor,
    center: Tensor,
    focal: Tensor,
    height: int,
    width: int,
    patch_size: int,
    pixel_center_offset: float = 0.5,
) -> Tensor:
    """Lift patch centers to world-space Plucker rays ``[d, m]``.

    The returned shape is ``[..., H/P * W/P, 6]`` in row-major patch order,
    matching the token order produced by the ViT patch embedding.
    """
    if height % patch_size or width % patch_size:
        raise ValueError(
            f"Image size {(height, width)} must be divisible by patch size {patch_size}"
        )
    rotation = rotation.float()
    center = center.float()
    focal = focal.float()
    patch_center = (float(patch_size) - 1.0) * 0.5 + float(pixel_center_offset)
    (y, x) = torch.meshgrid(
        torch.arange(0, height, patch_size, dtype=torch.float32, device=rotation.device)
        + patch_center,
        torch.arange(0, width, patch_size, dtype=torch.float32, device=rotation.device)
        + patch_center,
        indexing="ij",
    )
    x = x - float(width) / 2.0
    y = y - float(height) / 2.0
    if focal.shape[-1] not in (1, 2):
        raise ValueError(f"Expected one or two focal axes, got {tuple(focal.shape)}")
    x = x / focal[..., 0, None, None]
    y = y / focal[..., -1, None, None]
    direction_camera = torch.stack((x, y, torch.ones_like(x)), dim=-1)
    direction_camera = F.normalize(direction_camera, dim=-1, eps=1e-08)
    direction_world = torch.einsum("...ij,...hwj->...hwi", rotation, direction_camera)
    moment = torch.cross(
        center[..., None, None, :].expand_as(direction_world), direction_world, dim=-1
    )
    rays = torch.cat((direction_world, moment), dim=-1)
    return rays.flatten(-3, -2).contiguous()


def pairwise_relative(rotation: Tensor, center: Tensor) -> tuple[Tensor, Tensor]:
    """All ordered relative rotations and translations, indexed [B, a, j]."""
    relative_rotation = torch.einsum("baqi,bjqk->bajik", rotation, rotation)
    difference = center[:, None, :, :] - center[:, :, None, :]
    relative_translation = torch.einsum("baqi,bajq->baji", rotation, difference)
    return (relative_rotation, relative_translation)


def pairwise_translation_mean_square(relative_translation: Tensor) -> Tensor:
    """Per-sample mean squared norm over all ordered off-diagonal camera pairs."""
    if relative_translation.ndim != 4 or relative_translation.shape[-1] != 3:
        raise ValueError(
            f"Expected pairwise translations [B,N,N,3], got {tuple(relative_translation.shape)}"
        )
    num_views = relative_translation.shape[1]
    if relative_translation.shape[2] != num_views or num_views < 2:
        raise ValueError(
            f"Expected a square pair matrix with N>=2, got {tuple(relative_translation.shape)}"
        )
    pair_mask = ~torch.eye(
        num_views, dtype=torch.bool, device=relative_translation.device
    )
    squared_baseline = relative_translation.square().sum(dim=-1)[:, pair_mask]
    return squared_baseline.mean(dim=-1)


def pairwise_translation_rms(relative_translation: Tensor) -> Tensor:
    """Per-sample RMS norm over all ordered off-diagonal camera pairs."""
    return torch.sqrt(pairwise_translation_mean_square(relative_translation))


def upper_pair_indices(num_views: int, device: torch.device) -> tuple[Tensor, Tensor]:
    return torch.triu_indices(num_views, num_views, offset=1, device=device).unbind(0)


def rotation_angle(error_rotation: Tensor) -> Tensor:
    """Stable SO(3) angle via atan2(||vee(skew(R))||, (trace(R)-1)/2)."""
    trace = error_rotation.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    cosine = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0)
    vector = 0.5 * torch.stack(
        (
            error_rotation[..., 2, 1] - error_rotation[..., 1, 2],
            error_rotation[..., 0, 2] - error_rotation[..., 2, 0],
            error_rotation[..., 1, 0] - error_rotation[..., 0, 1],
        ),
        dim=-1,
    )
    sine = torch.linalg.vector_norm(vector, dim=-1)
    return torch.atan2(sine, cosine)


def normalize_gt_centers(centers: Tensor, eps: float = 1e-08) -> tuple[Tensor, Tensor]:
    differences = centers[:, None, :, :] - centers[:, :, None, :]
    squared = differences.square().sum(dim=-1)
    num_views = centers.shape[1]
    mask = ~torch.eye(num_views, dtype=torch.bool, device=centers.device)
    scale = torch.sqrt(squared[:, mask].mean(dim=-1)).clamp_min(float(eps))
    return (centers / scale[:, None, None], scale)
