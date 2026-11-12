from __future__ import annotations
from contextlib import nullcontext
from pathlib import Path
import scipy.io
import torch
import torch.nn.functional as F
from omegaconf import DictConfig
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint
from .geometry import (
    pairwise_relative,
    pairwise_translation_mean_square,
    rotation_angle,
)


def huber_from_residual(residual: Tensor, delta: float) -> Tensor:
    absolute = residual.abs()
    delta_tensor = torch.as_tensor(delta, dtype=absolute.dtype, device=absolute.device)
    return torch.where(
        absolute <= delta_tensor,
        0.5 * absolute.square(),
        delta_tensor * (absolute - 0.5 * delta_tensor),
    )


class CameraLoss(nn.Module):
    def __init__(self, config: DictConfig):
        super().__init__()
        self.lambda_rotation = float(config.rotation.weight)
        self.lambda_translation = float(config.translation.weight)
        self.lambda_focal = float(config.focal.weight)
        self.delta_rotation = float(config.rotation.huber_delta)
        self.delta_translation = float(config.translation.huber_delta)
        self.delta_focal = float(config.focal.huber_delta)
        self.normalize_prediction_rms = bool(
            config.translation.normalize_prediction_rms
        )
        self.prediction_rms_eps = float(config.translation.prediction_rms_eps)

    def forward(
        self, prediction: dict[str, Tensor], target: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        with torch.autocast(
            device_type=prediction["rotation"].device.type, enabled=False
        ):
            pred_rotation = prediction["rotation"].float()
            pred_center = prediction["center"].float()
            pred_log_focal = prediction["log_focal"].float()
            gt_rotation = target["c2w"].float()[..., :3, :3]
            gt_centers = target["c2w"].float()[..., :3, 3]
            gt_log_focal = target["log_focal"].float()
            if gt_log_focal.ndim == pred_log_focal.ndim - 1:
                gt_log_focal = gt_log_focal.unsqueeze(-1)
            if gt_log_focal.shape != pred_log_focal.shape:
                raise ValueError(
                    f"Predicted/GT log-focal shape mismatch: {tuple(pred_log_focal.shape)} vs {tuple(gt_log_focal.shape)}"
                )
            (pred_relative_rotation, pred_relative_translation) = pairwise_relative(
                pred_rotation, pred_center
            )
            (gt_relative_rotation, gt_relative_translation) = pairwise_relative(
                gt_rotation, gt_centers
            )
            num_views = pred_rotation.shape[1]
            pair_mask = ~torch.eye(
                num_views, dtype=torch.bool, device=pred_rotation.device
            )
            pred_scene_mean_square = pairwise_translation_mean_square(
                pred_relative_translation
            )
            pred_scene_scale = torch.sqrt(pred_scene_mean_square.detach())
            if self.normalize_prediction_rms:
                scale = torch.sqrt(
                    pred_scene_mean_square.clamp_min(self.prediction_rms_eps**2)
                )
                pred_relative_translation = (
                    pred_relative_translation / scale[:, None, None, None]
                )
            error_rotation = torch.matmul(
                gt_relative_rotation.transpose(-1, -2), pred_relative_rotation
            )
            angles = rotation_angle(error_rotation)[:, pair_mask]
            rotation_loss = huber_from_residual(angles, self.delta_rotation).mean()
            translation_residual = torch.linalg.vector_norm(
                pred_relative_translation - gt_relative_translation, dim=-1
            )[:, pair_mask]
            translation_loss = huber_from_residual(
                translation_residual, self.delta_translation
            ).mean()
            focal_residual = pred_log_focal - gt_log_focal
            focal_loss = huber_from_residual(focal_residual, self.delta_focal).mean()
            total = (
                self.lambda_rotation * rotation_loss
                + self.lambda_translation * translation_loss
                + self.lambda_focal * focal_loss
            )
        return {
            "loss": total,
            "loss_rotation": rotation_loss,
            "loss_translation": translation_loss,
            "loss_focal": focal_loss,
            "gt_scene_scale": target["scene_scale"].float().mean(),
            "pred_scene_scale": pred_scene_scale.mean(),
        }


class LVSMPerceptualLoss(nn.Module):
    """Exact MatConvNet VGG19 perceptual loss used by LVSM scene training."""

    CONVOLUTION_INDICES = (0, 2, 5, 7, 10, 12, 14, 16, 19, 21, 23, 25, 28, 30, 32, 34)
    FILTER_SIZES = (
        64,
        64,
        128,
        128,
        256,
        256,
        256,
        256,
        512,
        512,
        512,
        512,
        512,
        512,
        512,
        512,
    )
    OUTPUT_INDICES = (0, 4, 9, 14, 23, 32)
    FEATURE_SCALES = (1.0 / 2.6, 1.0 / 4.8, 1.0 / 3.7, 1.0 / 5.6, 10.0 / 1.5)

    def __init__(
        self, weights_path: Path, *, chunk_size: int, activation_checkpointing: bool
    ):
        super().__init__()
        if not weights_path.is_file():
            raise FileNotFoundError(
                f"Missing LVSM MatConvNet VGG19 weights: {weights_path}. Set loss.perceptual.weights_path to the persistent MatConvNet VGG19 weight file."
            )
        configuration: list[int | str] = [
            64,
            64,
            "M",
            128,
            128,
            "M",
            256,
            256,
            256,
            256,
            "M",
            512,
            512,
            512,
            512,
            "M",
            512,
            512,
            512,
            512,
            "M",
        ]
        features: list[nn.Module] = []
        input_channels = 3
        for item in configuration:
            if item == "M":
                features.append(nn.MaxPool2d(kernel_size=2, stride=2))
            else:
                width = int(item)
                features.extend(
                    (
                        nn.Conv2d(input_channels, width, kernel_size=3, padding=1),
                        nn.ReLU(inplace=True),
                    )
                )
                input_channels = width
        feature_extractor = nn.Sequential(*features)
        for index, layer in enumerate(feature_extractor):
            if isinstance(layer, nn.MaxPool2d):
                feature_extractor[index] = nn.AvgPool2d(kernel_size=2, stride=2)
        data = scipy.io.loadmat(weights_path, variable_names=["layers"])
        layers = data["layers"][0]
        with torch.no_grad():
            for layer_index, width in zip(self.CONVOLUTION_INDICES, self.FILTER_SIZES):
                weights = torch.from_numpy(layers[layer_index][0][0][2][0][0]).permute(
                    3, 2, 0, 1
                )
                biases = torch.from_numpy(layers[layer_index][0][0][2][0][1]).view(
                    width
                )
                convolution = feature_extractor[layer_index]
                if not isinstance(convolution, nn.Conv2d):
                    raise TypeError(f"VGG feature {layer_index} is not Conv2d")
                convolution.weight.copy_(weights)
                convolution.bias.copy_(biases)
        del data, layers
        feature_layers = list(feature_extractor.children())
        self.blocks = nn.ModuleList(
            (
                nn.Sequential(*feature_layers[start:end])
                for (start, end) in zip(
                    self.OUTPUT_INDICES[:-1], self.OUTPUT_INDICES[1:]
                )
            )
        )
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        self.eval()
        self.register_buffer(
            "matconvnet_mean",
            torch.tensor([123.68, 116.779, 103.939]).reshape(1, 3, 1, 1),
            persistent=False,
        )
        self.chunk_size = int(chunk_size)
        self.activation_checkpointing = bool(activation_checkpointing)
        if self.chunk_size <= 0:
            raise ValueError("Perceptual chunk_size must be positive")

    def train(self, mode: bool = True):
        return super().train(False)

    def _chunk(self, prediction: Tensor, target: Tensor) -> Tensor:
        prediction_feature = prediction * 255.0 - self.matconvnet_mean
        target_feature = target * 255.0 - self.matconvnet_mean
        total = (prediction_feature - target_feature).abs().mean()
        for block, scale in zip(self.blocks, self.FEATURE_SCALES):
            with torch.no_grad():
                target_feature = block(target_feature)
            if self.activation_checkpointing and prediction_feature.requires_grad:
                prediction_feature = checkpoint(
                    block, prediction_feature, use_reentrant=False
                )
            else:
                prediction_feature = block(prediction_feature)
            total = (
                total
                + float(scale) * (prediction_feature - target_feature).abs().mean()
            )
        return total / 255.0

    def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
        if prediction.shape != target.shape or prediction.ndim != 4:
            raise ValueError(
                f"Expected matching [M,3,H,W] images, got {tuple(prediction.shape)}, {tuple(target.shape)}"
            )
        count = prediction.shape[0]
        total = prediction.new_zeros(())
        for start in range(0, count, self.chunk_size):
            end = min(start + self.chunk_size, count)
            total = total + self._chunk(prediction[start:end], target[start:end]) * (
                end - start
            )
        return total / count


class ReconstructionLoss(nn.Module):
    def __init__(self, config: DictConfig, weights_path: Path):
        super().__init__()
        self.camera_weight = float(config.camera_weight)
        disable_step = config.get("camera_loss_disable_step")
        if disable_step is not None and (
            isinstance(disable_step, bool)
            or not isinstance(disable_step, int)
            or disable_step < 0
        ):
            raise ValueError(
                "loss.camera_loss_disable_step must be a non-negative integer or null"
            )
        self.camera_loss_disable_step = disable_step
        self.camera = CameraLoss(config.camera)
        self.perceptual_force_fp32 = bool(config.perceptual.get("force_fp32", True))
        self.l2_weight = float(config.reconstruction.l2_weight)
        self.perceptual_weight = float(config.reconstruction.perceptual_weight)
        self.perceptual = LVSMPerceptualLoss(
            weights_path,
            chunk_size=int(config.perceptual.chunk_size),
            activation_checkpointing=bool(config.perceptual.activation_checkpointing),
        )

    @staticmethod
    def _pred_scene_scale(camera: dict[str, Tensor]) -> Tensor:
        with torch.autocast(device_type=camera["center"].device.type, enabled=False):
            rotation = camera["rotation"].float()
            center = camera["center"].float()
            (_, relative_translation) = pairwise_relative(rotation, center)
            mean_square = pairwise_translation_mean_square(relative_translation)
            return torch.sqrt(mean_square.detach()).mean()

    def forward(
        self, prediction: dict, target: dict[str, Tensor], *, step: int | None = None
    ) -> dict[str, Tensor]:
        reconstruction = prediction["images"]
        target_images = target["target_images"]
        if reconstruction.shape != target_images.shape:
            raise ValueError(
                f"Reconstruction/target shape mismatch: {tuple(reconstruction.shape)} vs {tuple(target_images.shape)}"
            )
        flat_prediction = reconstruction.flatten(0, 1)
        flat_target = target_images.flatten(0, 1)
        l2 = F.mse_loss(flat_prediction, flat_target)
        if self.perceptual_force_fp32:
            with torch.autocast(device_type=flat_prediction.device.type, enabled=False):
                perceptual = self.perceptual(
                    flat_prediction.float(), flat_target.float()
                )
        else:
            perceptual = self.perceptual(flat_prediction, flat_target)
        reconstruction_loss = self.l2_weight * l2 + self.perceptual_weight * perceptual
        counts = target.get("num_union_views")
        if counts is not None and (
            not bool(torch.all(counts == prediction["camera"]["rotation"].shape[1]))
        ):
            raise RuntimeError(f"Camera loss received mixed Nu: {counts.tolist()}")
        uses_gt_camera = bool(prediction.get("uses_gt_camera", False))
        camera_supervision = (
            not uses_gt_camera
            and self.camera_weight > 0.0
            and (
                step is None
                or self.camera_loss_disable_step is None
                or step <= self.camera_loss_disable_step
            )
        )
        if uses_gt_camera:
            zero = reconstruction_loss.new_zeros(())
            camera = {
                "loss": zero,
                "loss_rotation": zero,
                "loss_translation": zero,
                "loss_focal": zero,
                "gt_scene_scale": target["scene_scale"].float().mean(),
                "pred_scene_scale": self._pred_scene_scale(prediction["camera"]),
            }
        else:
            with nullcontext() if camera_supervision else torch.no_grad():
                camera = self.camera(prediction["camera"], target)
        total = (
            reconstruction_loss + self.camera_weight * camera["loss"]
            if camera_supervision
            else reconstruction_loss
        )
        raw_pred_scene_scale = camera["pred_scene_scale"]
        reconstruction_camera = prediction.get("reconstruction_camera", None)
        pred_scene_scale = (
            self._pred_scene_scale(reconstruction_camera)
            if reconstruction_camera is not None
            else raw_pred_scene_scale
        )
        return {
            "loss": total,
            "loss_reconstruction": reconstruction_loss,
            "loss_l2": l2,
            "loss_perceptual": perceptual,
            "loss_camera": camera["loss"],
            "loss_rotation": camera["loss_rotation"],
            "loss_translation": camera["loss_translation"],
            "loss_focal": camera["loss_focal"],
            "gt_scene_scale": camera["gt_scene_scale"],
            "pred_scene_scale": pred_scene_scale,
            "raw_pred_scene_scale": raw_pred_scene_scale,
        }
