"""Shared RGB/pinhole reader for metadata that already uses OpenCV camera axes."""
from __future__ import annotations
from pathlib import Path
from typing import Any
import numpy as np
import torch
from PIL import Image

def load_opencv_frame(scene_directory: Path, frame: dict[str, Any], config: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    image_path = scene_directory / str(frame['file_path'])
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    with Image.open(image_path) as source:
        image = source.convert('RGB')
        (width, height) = image.size
        side = min(width, height)
        left = (width - side) // 2
        top = (height - side) // 2
        image = image.crop((left, top, left + side, top + side))
        image = image.resize((int(config.data.image_size), int(config.data.image_size)), resample=Image.Resampling.LANCZOS)
        pixels = torch.from_numpy(np.array(image, dtype=np.uint8, copy=True)).permute(2, 0, 1).float() / 255.0
    scale = float(config.data.image_size) / float(side)
    focal_x = float(frame['fx']) * scale
    focal_y = float(frame['fy']) * scale
    center_x = (float(frame['cx']) - left) * scale
    center_y = (float(frame['cy']) - top) * scale
    if focal_x <= 0.0 or focal_y <= 0.0:
        raise ValueError(f'Non-positive focal in {image_path}: {(focal_x, focal_y)}')
    principal_relative_error = max(abs(center_x - float(config.data.image_size) / 2.0), abs(center_y - float(config.data.image_size) / 2.0)) / float(config.data.image_size)
    outlier = principal_relative_error > float(config.data.intrinsics.principal_point_rel_tolerance)
    if outlier and bool(config.data.intrinsics.reject_outliers):
        raise ValueError(f'Principal point outside configured assumption in {image_path}: relative error={principal_relative_error:.3g}')
    w2c = torch.as_tensor(frame['w2c'], dtype=torch.float64)
    if w2c.shape != (4, 4):
        raise ValueError(f'Expected a 4x4 OpenCV w2c matrix in {image_path}')
    c2w = torch.linalg.inv(w2c).float()
    focal = torch.tensor([focal_x, focal_y], dtype=torch.float32)
    return (pixels, focal, c2w, outlier)
