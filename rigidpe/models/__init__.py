from typing import Sequence
from omegaconf import DictConfig
from .camera_estimator import CameraEstimator
from .losses import CameraLoss, LVSMPerceptualLoss, ReconstructionLoss
from .rope2d_camera_estimator import Rope2DCameraEstimator
from .rec import RigidPEReconstructionModel, build_reconstruction_model
from .plucker_rec import PluckerReconstructionModel
from .sinusoidal_rec import SinusoidalReconstructionModel
from .rope2d_rec import Rope2DReconstructionModel
from .decoder_only_rec import DecoderOnlyReconstructionModel


def build_camera_estimator(
    config: DictConfig, canonical_focal_px: float | Sequence[float]
):
    variant = str(config.get("variant", "none")).lower()
    if variant == "none":
        return CameraEstimator(config, canonical_focal_px)
    if variant == "rigidpe_local":
        return CameraEstimator(config, canonical_focal_px, local_rigidpe=True)
    if variant == "sinusoidal":
        return CameraEstimator(config, canonical_focal_px, sinusoidal=True)
    if variant == "rope2d_local":
        return Rope2DCameraEstimator(config, canonical_focal_px)
    raise ValueError(f"Unsupported camera-estimator variant: {variant}")


__all__ = [
    "CameraEstimator",
    "Rope2DCameraEstimator",
    "build_camera_estimator",
    "CameraLoss",
    "RigidPEReconstructionModel",
    "PluckerReconstructionModel",
    "SinusoidalReconstructionModel",
    "Rope2DReconstructionModel",
    "DecoderOnlyReconstructionModel",
    "build_reconstruction_model",
    "LVSMPerceptualLoss",
    "ReconstructionLoss",
]
