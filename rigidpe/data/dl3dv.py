from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Sequence
import numpy as np
import torch
from PIL import Image
from torch import Tensor
from rigidpe.models.geometry import normalize_gt_centers
from rigidpe.utils.config import resolve_path
from .re10k import RE10KSceneDataset

def _camera_value(metadata: dict[str, Any], frame: dict[str, Any], key: str, default: float=0.0) -> float:
    value = frame.get(key, metadata.get(key, default))
    return float(value)

class SceneScaleOutOfRange(ValueError):
    """A sampled camera group needs resampling, not an image-loading retry."""

    def __init__(self, scene_name: str, scale: float, reason: str, bounds: tuple[float, float]):
        self.reason = reason
        super().__init__(f'Scene {scene_name}: sampled camera scale {scale:g} ({reason}), expected {bounds}')

def check_scene_scale(frames: Sequence[dict[str, Any]], scene_name: str, bounds: tuple[float, float]) -> None:
    """Check unnormalized union-view RMS in the loader's float32 convention."""
    poses = torch.as_tensor([frame['transform_matrix'] for frame in frames], dtype=torch.float64)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or len(poses) < 2:
        raise ValueError(f'Expected at least two 4x4 camera poses in {scene_name}')
    poses = poses.float()
    if not torch.isfinite(poses).all():
        raise SceneScaleOutOfRange(scene_name, 1e309 - 1e309, 'nonfinite', bounds)
    centers = poses[:, :3, 3]
    differences = centers[None, :, :] - centers[:, None, :]
    mask = ~torch.eye(len(poses), dtype=torch.bool)
    scale = differences.square().sum(dim=-1)[mask].mean().sqrt()
    reason = 'nonfinite' if not torch.isfinite(scale) else 'low' if scale < bounds[0] else 'high' if scale > bounds[1] else None
    if reason is not None:
        raise SceneScaleOutOfRange(scene_name, float(scale), reason, bounds)

class DL3DVSceneDataset(RE10KSceneDataset):
    """DL3DV Nerfstudio loader with dual-focal pinhole supervision.

    Lens distortion is deliberately ignored. Nerfstudio OpenGL c2w rotations
    are converted to the OpenCV camera-axis convention used by the RigidPE plucker.
    """

    def __init__(self, records: Sequence[dict[str, Any]], config: Any, *, normalize_images: bool=True):
        super().__init__(records, config)
        self.normalize_images = bool(normalize_images)

    def _scene_directory(self, record: dict[str, Any]) -> Path:
        path = resolve_path(self.config.data.root, must_exist=True) / str(record['scene_relpath'])
        if not path.is_dir():
            raise FileNotFoundError(path)
        return path

    def _metadata(self, record: dict[str, Any]) -> tuple[dict[str, Any], Path]:
        scene_directory = self._scene_directory(record)
        path = scene_directory / 'transforms.json'
        with path.open('r', encoding='utf-8') as handle:
            return (json.load(handle), scene_directory)

    def _preprocess_dl3dv_frame(self, frame: dict[str, Any], metadata: dict[str, Any], scene_directory: Path) -> tuple[Tensor, Tensor, Tensor, bool]:
        image_path = scene_directory / str(self.config.data.image_directory) / Path(str(frame['file_path'])).name
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        with Image.open(image_path) as source:
            image = source.convert('RGB')
            (width, height) = image.size
            side = min(width, height)
            left = (width - side) // 2
            top = (height - side) // 2
            image = image.crop((left, top, left + side, top + side))
            image = image.resize((self.image_size, self.image_size), resample=Image.Resampling.LANCZOS)
            pixels = torch.from_numpy(np.array(image, dtype=np.uint8, copy=True)).permute(2, 0, 1).float() / 255.0
        metadata_width = _camera_value(metadata, frame, 'w')
        metadata_height = _camera_value(metadata, frame, 'h')
        if metadata_width <= 0.0 or metadata_height <= 0.0:
            raise ValueError(f"Invalid metadata dimensions in {scene_directory / 'transforms.json'}")
        source_scale_x = float(width) / metadata_width
        source_scale_y = float(height) / metadata_height
        resize_scale = float(self.image_size) / float(side)
        focal_x = _camera_value(metadata, frame, 'fl_x') * source_scale_x * resize_scale
        focal_y = _camera_value(metadata, frame, 'fl_y') * source_scale_y * resize_scale
        if focal_x <= 0.0 or focal_y <= 0.0:
            raise ValueError(f'Non-positive DL3DV focal in {image_path}: {(focal_x, focal_y)}')
        center_x = (_camera_value(metadata, frame, 'cx') * source_scale_x - left) * resize_scale
        center_y = (_camera_value(metadata, frame, 'cy') * source_scale_y - top) * resize_scale
        principal_relative_error = max(abs(center_x - self.image_size / 2.0), abs(center_y - self.image_size / 2.0)) / float(self.image_size)
        outlier = principal_relative_error > float(self.config.data.intrinsics.principal_point_rel_tolerance)
        if outlier and bool(self.config.data.intrinsics.reject_outliers):
            raise ValueError(f'Principal point outside configured assumption in {image_path}: relative error={principal_relative_error:.3g}')
        nerfstudio_c2w = torch.as_tensor(frame['transform_matrix'], dtype=torch.float64)
        if nerfstudio_c2w.shape != (4, 4):
            raise ValueError(f'Expected a 4x4 transform_matrix in {image_path}')
        camera_axis_flip = torch.diag(torch.tensor([1.0, -1.0, -1.0, 1.0], dtype=torch.float64))
        opencv_c2w = (nerfstudio_c2w @ camera_axis_flip).float()
        if self.normalize_images:
            pixels = self.normalize(pixels)
        focal = torch.tensor([focal_x, focal_y], dtype=torch.float32)
        return (pixels, focal, opencv_c2w, outlier)

    def load_scene(self, record: dict[str, Any], frame_indices: Sequence[int], span: int, *, scene_scale_range: tuple[float, float] | None=None) -> dict[str, Any]:
        (metadata, scene_directory) = self._metadata(record)
        frames = metadata.get('frames', [])
        if any((index < 0 or index >= len(frames) for index in frame_indices)):
            raise IndexError(f"Frame index outside scene {record['scene_name']} with {len(frames)} frames")
        if scene_scale_range is not None:
            check_scene_scale([frames[index] for index in frame_indices], str(record['scene_name']), scene_scale_range)
        loaded = [self._preprocess_dl3dv_frame(frames[index], metadata, scene_directory) for index in frame_indices]
        images = torch.stack([item[0] for item in loaded])
        focal = torch.stack([item[1] for item in loaded])
        c2w_raw = torch.stack([item[2] for item in loaded])
        translation_loss = self.config.loss.camera.translation if 'camera' in self.config.loss else self.config.loss.translation
        (normalized_centers, scene_scale) = normalize_gt_centers(c2w_raw[None, :, :3, 3], eps=float(translation_loss.scale_eps))
        c2w = c2w_raw.clone()
        c2w[:, :3, 3] = normalized_centers[0]
        return {'images': images, 'c2w': c2w, 'c2w_raw': c2w_raw, 'log_focal': focal.log(), 'focal': focal, 'scene_scale': scene_scale[0], 'scene_name': str(record['scene_name']), 'frame_indices': torch.tensor(frame_indices, dtype=torch.int64), 'frame_span': torch.tensor(int(span), dtype=torch.int64), 'num_views': torch.tensor(len(frame_indices), dtype=torch.int64), 'intrinsics_outlier_fraction': torch.tensor(sum((bool(item[3]) for item in loaded)) / len(loaded), dtype=torch.float32)}

class DL3DVManifestDataset(DL3DVSceneDataset):

    def __init__(self, samples: Sequence[dict[str, Any]], config: Any):
        root = resolve_path(config.data.root, must_exist=True)
        records = [{'scene_name': sample['scene_name'], 'scene_relpath': sample['scene_relpath'], 'scene_path': str((root / str(sample['scene_relpath'])).resolve()), 'num_frames': sample['num_frames']} for sample in samples]
        super().__init__(records, config)
        self.samples = list(samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        item = self.load_scene(self.records[index], sample['frame_indices'], int(sample['frame_span']))
        item['sample_id'] = sample['sample_id']
        return item
import json
from pathlib import Path
from typing import Any, Sequence
import torch
from torch.utils.data import Dataset
from rigidpe.data.opencv import load_opencv_frame
from rigidpe.models.geometry import normalize_gt_centers

class RayZerDL3DVBenchmarkDataset(Dataset):
    """RayZer's fixed DL3DV benchmark or an exact frame-matched counterpart.

    The benchmark union has historically been loaded in frame-index order;
    strict temporal mode additionally orders the source and target selections
    before they are passed to the model.
    """

    def __init__(self, root: Path, index_path: Path, config: Any, *, expected_num_scenes: int=140, expected_num_source_views: int=16, expected_num_target_views: int=8, strict_temporal_order: bool=False):
        self.root = Path(root)
        self.config = config
        self.num_source_views = int(expected_num_source_views)
        self.num_target_views = int(expected_num_target_views)
        self.num_union_views = self.num_source_views + self.num_target_views
        self.strict_temporal_order = bool(strict_temporal_order)
        if self.num_source_views < 1 or self.num_target_views < 1:
            raise ValueError('Benchmark source and target view counts must be positive')
        with Path(index_path).open('r', encoding='utf-8') as handle:
            indices = json.load(handle)
        if not isinstance(indices, dict) or len(indices) != int(expected_num_scenes):
            raise RuntimeError(f"Expected {expected_num_scenes} benchmark scenes in {index_path}, found {(len(indices) if isinstance(indices, dict) else 'non-object JSON')}")
        self.samples = [(str(scene), indices[scene]) for scene in sorted(indices)]

    def __len__(self) -> int:
        return len(self.samples)

    def _load_frame(self, scene_directory: Path, frame: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
        return load_opencv_frame(scene_directory, frame, self.config)

    def __getitem__(self, index: int) -> dict[str, Any]:
        (scene_name, selection) = self.samples[index]
        scene_directory = self.root / scene_name
        camera_path = scene_directory / 'opencv_cameras.json'
        with camera_path.open('r', encoding='utf-8') as handle:
            metadata = json.load(handle)
        if str(metadata.get('scene_name', scene_name)) != scene_name:
            raise RuntimeError(f'Scene-name mismatch in {camera_path}')
        frames: Sequence[dict[str, Any]] = metadata['frames']
        source_frames = [int(value) for value in selection['context']]
        target_frames = [int(value) for value in selection['target']]
        if len(source_frames) != self.num_source_views or len(target_frames) != self.num_target_views:
            raise RuntimeError(f'Benchmark requires {self.num_source_views} context and {self.num_target_views} target views: {scene_name}')
        if set(source_frames) & set(target_frames):
            raise RuntimeError(f'Overlapping context/target views in {scene_name}')
        if self.strict_temporal_order:
            source_frames.sort()
            target_frames.sort()
        frame_indices = sorted(source_frames + target_frames)
        if len(frame_indices) != self.num_union_views or frame_indices[-1] >= len(frames):
            raise RuntimeError(f'Invalid fixed view indices for {scene_name}')
        position = {frame_index: offset for (offset, frame_index) in enumerate(frame_indices)}
        source_positions = [position[value] for value in source_frames]
        target_positions = [position[value] for value in target_frames]
        loaded = [self._load_frame(scene_directory, frames[value]) for value in frame_indices]
        reported_frame_indices = [int(frames[value].get('rayzer_benchmark_frame_index', value)) for value in frame_indices]
        images = torch.stack([value[0] for value in loaded])
        focal = torch.stack([value[1] for value in loaded])
        c2w_raw = torch.stack([value[2] for value in loaded])
        camera_loss = self.config.loss.get('camera', self.config.loss)
        (normalized_centers, scene_scale) = normalize_gt_centers(c2w_raw[None, :, :3, 3], eps=float(camera_loss.translation.scale_eps))
        c2w = c2w_raw.clone()
        c2w[:, :3, 3] = normalized_centers[0]
        source_tensor = torch.tensor(source_positions, dtype=torch.int64)
        target_tensor = torch.tensor(target_positions, dtype=torch.int64)
        return {'images': images, 'target_images': images.index_select(0, target_tensor), 'c2w': c2w, 'c2w_raw': c2w_raw, 'log_focal': focal.log(), 'focal': focal, 'scene_scale': scene_scale[0], 'scene_name': scene_name, 'sample_id': scene_name, 'frame_indices': torch.tensor(reported_frame_indices, dtype=torch.int64), 'frame_span': torch.tensor(reported_frame_indices[-1] - reported_frame_indices[0], dtype=torch.int64), 'num_views': torch.tensor(self.num_union_views, dtype=torch.int64), 'source_indices': source_tensor, 'target_indices': target_tensor, 'target_seen': torch.zeros(self.num_target_views, dtype=torch.bool), 'num_source_views': torch.tensor(self.num_source_views, dtype=torch.int64), 'num_target_views': torch.tensor(self.num_target_views, dtype=torch.int64), 'num_union_views': torch.tensor(self.num_union_views, dtype=torch.int64), 'candidate_views': torch.tensor(self.num_union_views, dtype=torch.int64), 'intrinsics_outlier_fraction': torch.tensor(sum((bool(value[3]) for value in loaded)) / len(loaded), dtype=torch.float32)}
