from __future__ import annotations
import math
import os
from pathlib import Path
from typing import Iterable
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig
from skimage.metrics import structural_similarity
from torch import Tensor, nn
from rigidpe.models.geometry import (
    pairwise_relative,
    pairwise_translation_rms,
    rotation_angle,
    upper_pair_indices,
)


def kabsch_ate(predicted: Tensor, target: Tensor) -> Tensor:
    """Rigid-only Kabsch alignment (proper rotation + translation, no scale)."""
    predicted = predicted.float()
    target = target.float()
    pred_mean = predicted.mean(dim=0, keepdim=True)
    target_mean = target.mean(dim=0, keepdim=True)
    pred_centered = predicted - pred_mean
    target_centered = target - target_mean
    covariance = pred_centered.transpose(0, 1) @ target_centered
    (u, _, vh) = torch.linalg.svd(covariance)
    rotation = vh.transpose(-1, -2) @ u.transpose(-1, -2)
    if torch.linalg.det(rotation) < 0:
        vh = vh.clone()
        vh[-1] *= -1
        rotation = vh.transpose(-1, -2) @ u.transpose(-1, -2)
    aligned = pred_centered @ rotation.transpose(0, 1) + target_mean
    return torch.sqrt((aligned - target).square().sum(dim=-1).mean())


def _direction_angle(predicted: Tensor, target: Tensor, eps: float) -> Tensor:
    pred_norm = torch.linalg.vector_norm(predicted, dim=-1)
    target_norm = torch.linalg.vector_norm(target, dim=-1)
    pred_unit = F.normalize(predicted, dim=-1, eps=eps)
    target_unit = F.normalize(target, dim=-1, eps=eps)
    cosine = (pred_unit * target_unit).sum(dim=-1).clamp(-1.0, 1.0)
    sine = torch.linalg.vector_norm(torch.cross(pred_unit, target_unit, dim=-1), dim=-1)
    angle = torch.atan2(sine, cosine)
    invalid = (pred_norm <= eps) | (target_norm <= eps)
    return torch.where(invalid, torch.full_like(angle, math.pi), angle)


def predicted_camera_scene_scale(prediction: dict[str, Tensor]) -> Tensor:
    """Pairwise translation RMS for reporting, without modifying its camera."""
    with (
        torch.no_grad(),
        torch.autocast(device_type=prediction["rotation"].device.type, enabled=False),
    ):
        rotation = prediction["rotation"].float()
        center = prediction["center"].float()
        (_, relative_translation) = pairwise_relative(rotation, center)
        return pairwise_translation_rms(relative_translation)


def camera_error_record(
    prediction: dict[str, Tensor],
    target: dict[str, Tensor],
    config: DictConfig,
    *,
    normalize_target_rms: bool = False,
) -> dict[str, list[float]]:
    with (
        torch.no_grad(),
        torch.autocast(device_type=prediction["rotation"].device.type, enabled=False),
    ):
        pred_rotation = prediction["rotation"].float()
        pred_center = prediction["center"].float()
        pred_focal = prediction["focal"].float()
        gt_rotation = target["c2w"].float()[..., :3, :3]
        gt_center = target["c2w"].float()[..., :3, 3]
        gt_focal = target["focal"].float()
        if gt_focal.ndim == pred_focal.ndim - 1:
            gt_focal = gt_focal.unsqueeze(-1)
        if gt_focal.shape != pred_focal.shape:
            raise ValueError(
                f"Predicted/GT focal shape mismatch: {tuple(pred_focal.shape)} vs {tuple(gt_focal.shape)}"
            )
        (pred_relative_rotation, pred_relative_translation) = pairwise_relative(
            pred_rotation, pred_center
        )
        (gt_relative_rotation, gt_relative_translation) = pairwise_relative(
            gt_rotation, gt_center
        )
        pred_scene_scale = pairwise_translation_rms(pred_relative_translation)
        if bool(config.loss.translation.normalize_prediction_rms):
            rms_eps = float(config.loss.translation.prediction_rms_eps)
            pred_denominator = pred_scene_scale.clamp_min(rms_eps)
            pred_relative_translation = (
                pred_relative_translation / pred_denominator[:, None, None, None]
            )
            pred_center_for_ate = pred_center / pred_denominator[:, None, None]
            if normalize_target_rms:
                target_scene_scale = pairwise_translation_rms(gt_relative_translation)
                target_denominator = target_scene_scale.clamp_min(rms_eps)
                gt_relative_translation = (
                    gt_relative_translation / target_denominator[:, None, None, None]
                )
                gt_center_for_ate = gt_center / target_denominator[:, None, None]
            else:
                gt_center_for_ate = gt_center
        else:
            pred_center_for_ate = pred_center
            gt_center_for_ate = gt_center
        (batch, views) = pred_rotation.shape[:2]
        (first, second) = upper_pair_indices(views, pred_rotation.device)
        error_matrix = torch.matmul(
            gt_relative_rotation.transpose(-1, -2), pred_relative_rotation
        )
        rotation_error = rotation_angle(error_matrix)[:, first, second]
        translation_pred = pred_relative_translation[:, first, second]
        translation_gt = gt_relative_translation[:, first, second]
        translation_angle = _direction_angle(
            translation_pred, translation_gt, float(config.evaluation.direction_eps)
        )
        translation_vector = torch.linalg.vector_norm(
            translation_pred - translation_gt, dim=-1
        )
        focal_log = (pred_focal.log() - gt_focal.log()).abs()
        focal_relative = (pred_focal - gt_focal).abs() / gt_focal.clamp_min(1e-08)
        width = float(config.data.image_size)
        fov_pred = 2.0 * torch.atan(width / (2.0 * pred_focal))
        fov_gt = 2.0 * torch.atan(width / (2.0 * gt_focal))
        fov_error = (fov_pred - fov_gt).abs()
        ate = torch.stack(
            [
                kabsch_ate(pred_center_for_ate[index], gt_center_for_ate[index])
                for index in range(batch)
            ]
        )
        to_degrees = 180.0 / math.pi
    return {
        "rotation_deg": (rotation_error * to_degrees).cpu().flatten().tolist(),
        "translation_angle_deg": (translation_angle * to_degrees)
        .cpu()
        .flatten()
        .tolist(),
        "translation_vector": translation_vector.cpu().flatten().tolist(),
        "ate": ate.cpu().flatten().tolist(),
        "focal_log": focal_log.cpu().flatten().tolist(),
        "focal_relative": focal_relative.cpu().flatten().tolist(),
        "fov_deg": (fov_error * to_degrees).cpu().flatten().tolist(),
        "pred_scene_scale": pred_scene_scale.cpu().flatten().tolist(),
    }


def _array(records: Iterable[dict[str, list[float]]], key: str) -> np.ndarray:
    values = [value for record in records for value in record[key]]
    return np.asarray(values, dtype=np.float64)


def _mean_median(summary: dict[str, float], prefix: str, values: np.ndarray) -> None:
    summary[f"mean_{prefix}"] = float(values.mean())
    summary[f"median_{prefix}"] = float(np.median(values))


def summarize_camera_errors(
    records: list[dict[str, list[float]]], config: DictConfig
) -> dict[str, float]:
    if not records:
        raise RuntimeError("No evaluation records were produced")
    rotation = _array(records, "rotation_deg")
    translation_angle = _array(records, "translation_angle_deg")
    translation_vector = _array(records, "translation_vector")
    ate = _array(records, "ate")
    focal_log = _array(records, "focal_log")
    focal_relative = _array(records, "focal_relative")
    fov = _array(records, "fov_deg")
    pred_scene_scale = _array(records, "pred_scene_scale")
    pose = np.maximum(rotation, translation_angle)
    detailed = bool(config.get("evaluation", {}).get("detailed_metrics", False))
    result: dict[str, float] = {}
    result["mean_rre_deg"] = float(rotation.mean())
    result["mean_rte_angle_deg"] = float(translation_angle.mean())
    result["mean_rte_vector"] = float(translation_vector.mean())
    result["mean_ate"] = float(ate.mean())
    result["mean_focal_log"] = float(focal_log.mean())
    result["mean_focal_relative"] = float(focal_relative.mean())
    result["mean_fov_deg"] = float(fov.mean())
    result["mean_pred_scene_scale"] = float(pred_scene_scale.mean())
    if detailed:
        _mean_median(result, "rre_deg", rotation)
        _mean_median(result, "rte_angle_deg", translation_angle)
        _mean_median(result, "rte_vector", translation_vector)
        _mean_median(result, "ate", ate)
        _mean_median(result, "focal_log", focal_log)
        _mean_median(result, "focal_relative", focal_relative)
        _mean_median(result, "fov_deg", fov)
        _mean_median(result, "pred_scene_scale", pred_scene_scale)
        for threshold_value in config.evaluation.accuracy_thresholds_deg:
            threshold = float(threshold_value)
            label = f"{threshold:g}deg"
            result[f"rra_at_{label}"] = float(np.mean(rotation < threshold))
            result[f"rta_at_{label}"] = float(np.mean(translation_angle < threshold))
        for threshold_value in config.evaluation.translation_vector_thresholds:
            threshold = float(threshold_value)
            result[f"rte_acc_at_{threshold:g}"] = float(
                np.mean(translation_vector < threshold)
            )
        for threshold_value in config.evaluation.focal_accuracy_thresholds:
            threshold = float(threshold_value)
            result[f"focal_acc_at_{100.0 * threshold:g}pct"] = float(
                np.mean(focal_relative < threshold)
            )
        for threshold_value in config.evaluation.auc_thresholds_deg:
            threshold = float(threshold_value)
            result[f"pose_auc_at_{threshold:g}deg"] = float(
                np.maximum(0.0, 1.0 - pose / threshold).mean()
            )
        result["num_pairs"] = float(rotation.size)
        focal_axes = int(config.model.decoder.focal_axes)
        result["num_views"] = float(focal_log.size // focal_axes)
        result["num_focal_values"] = float(focal_log.size)
        result["num_scenes"] = float(ate.size)
    return result


class ReconstructionMetrics(nn.Module):
    """Per-target-view PSNR/SSIM/LPIPS using LVSM's evaluation conventions."""

    def __init__(self, config: DictConfig):
        super().__init__()
        self.compute_lpips = bool(config.lpips)
        self.lpips_chunk_size = int(config.lpips_chunk_size)
        if self.compute_lpips:
            os.environ["TORCH_HOME"] = str(
                Path(str(config.torch_cache)).expanduser().resolve()
            )
            import lpips

            self.lpips_model = lpips.LPIPS(net=str(config.lpips_network)).eval()
            for parameter in self.lpips_model.parameters():
                parameter.requires_grad_(False)
        else:
            self.lpips_model = None

    @torch.no_grad()
    def forward(self, prediction: Tensor, target: Tensor) -> dict[str, list[float]]:
        prediction = prediction.float().clamp(0.0, 1.0)
        target = target.float().clamp(0.0, 1.0)
        mse = (prediction - target).square().flatten(1).mean(dim=1)
        psnr = -10.0 * torch.log10(mse.clamp_min(torch.finfo(mse.dtype).tiny))
        ssim = [
            float(
                structural_similarity(
                    target[index].cpu().numpy(),
                    prediction[index].cpu().numpy(),
                    win_size=11,
                    gaussian_weights=True,
                    channel_axis=0,
                    data_range=1.0,
                )
            )
            for index in range(prediction.shape[0])
        ]
        if self.lpips_model is not None:
            values = []
            for start in range(0, prediction.shape[0], self.lpips_chunk_size):
                end = min(start + self.lpips_chunk_size, prediction.shape[0])
                values.append(
                    self.lpips_model(
                        target[start:end], prediction[start:end], normalize=True
                    ).flatten()
                )
            lpips_values = torch.cat(values).cpu().tolist()
        else:
            lpips_values = [math.nan] * prediction.shape[0]
        return {"psnr": psnr.cpu().tolist(), "ssim": ssim, "lpips": lpips_values}

    def train(self, mode: bool = True):
        super().train(mode)
        if self.lpips_model is not None:
            self.lpips_model.eval()
        return self


def grouped_reconstruction_record(
    metrics: dict[str, list[float]], seen: Tensor
) -> dict[str, dict[str, list[float]]]:
    seen_list = [bool(value) for value in seen.cpu().flatten().tolist()]
    result = {group: {key: [] for key in metrics} for group in ("all", "seen", "novel")}
    for index, is_seen in enumerate(seen_list):
        for key, values in metrics.items():
            result["all"][key].append(float(values[index]))
            result["seen" if is_seen else "novel"][key].append(float(values[index]))
    return result


def summarize_reconstruction_records(
    records: list[dict[str, dict[str, list[float]]]], *, detailed: bool = False
) -> dict[str, float]:
    result: dict[str, float] = {}
    for group in ("all", "seen", "novel"):
        count = 0
        for metric in ("psnr", "ssim", "lpips"):
            values = np.asarray(
                [value for record in records for value in record[group][metric]],
                dtype=np.float64,
            )
            if metric == "psnr":
                count = int(values.size)
            result[f"{metric}_{group}"] = (
                float(values.mean()) if values.size else math.nan
            )
        if detailed:
            result[f"num_views_{group}"] = float(count)
    return result
