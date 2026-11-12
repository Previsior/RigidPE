from __future__ import annotations
import json
from typing import Any, Sequence
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from rigidpe.data.opencv import load_opencv_frame
from rigidpe.models.geometry import normalize_gt_centers
from rigidpe.utils.config import canonical_focal_values, resolve_path

class ObjaverseSceneDataset(Dataset):
    """Rendered objects with OpenCV w2c and pixel-space fx/fy/cx/cy.

    World coordinates remain Blender Z-up. Camera axes are already OpenCV:
    +X right, +Y down, +Z forward; do not apply the DL3DV OpenGL axis flip.
    Reconstruction models normalize RGB internally, so return RGB in [0, 1].
    """

    def __init__(self, records: Sequence[dict[str, Any]], config: Any, *, normalize_images: bool=False):
        if normalize_images:
            raise ValueError('Objaverse reconstruction expects unnormalized RGB')
        self.records = list(records)
        self.config = config
        self.root = resolve_path(config.data.root, must_exist=True)
        self.sample_retries = int(config.data.loader.sample_retries)

    def __len__(self) -> int:
        return len(self.records)

    def load_scene(self, record: dict[str, Any], frame_indices: Sequence[int], span: int) -> dict[str, Any]:
        directory = self.root / str(record['scene_relpath'])
        camera_path = directory / 'opencv_cameras.json'
        with camera_path.open(encoding='utf-8') as handle:
            metadata = json.load(handle)
        if metadata['scene_name'] != record['scene_name']:
            raise ValueError(f'Object UID mismatch: {camera_path}')
        if not str(metadata.get('camera_convention', '')).startswith('OpenCV:'):
            raise ValueError(f'Expected rendered OpenCV cameras: {camera_path}')
        frames = metadata['frames']
        if len(frames) != int(record['num_frames']):
            raise ValueError(f'Frame count differs from frozen catalog: {camera_path}')
        if not frame_indices or any((index < 0 or index >= len(frames) for index in frame_indices)):
            raise IndexError(f"Frame index outside object {record['scene_name']}")
        loaded = [load_opencv_frame(directory, frames[index], self.config) for index in frame_indices]
        images = torch.stack([item[0] for item in loaded])
        focal = torch.stack([item[1] for item in loaded])
        c2w_raw = torch.stack([item[2] for item in loaded])
        camera_loss = self.config.loss.get('camera', self.config.loss)
        (centers, scene_scale) = normalize_gt_centers(c2w_raw[None, :, :3, 3], eps=float(camera_loss.translation.scale_eps))
        c2w = c2w_raw.clone()
        c2w[:, :3, 3] = centers[0]
        return {'images': images, 'c2w': c2w, 'c2w_raw': c2w_raw, 'focal': focal, 'log_focal': focal.log(), 'scene_scale': scene_scale[0], 'scene_name': str(record['scene_name']), 'frame_indices': torch.tensor(frame_indices, dtype=torch.int64), 'frame_span': torch.tensor(span, dtype=torch.int64), 'num_views': torch.tensor(len(frame_indices), dtype=torch.int64), 'intrinsics_outlier_fraction': torch.tensor(sum((bool(item[3]) for item in loaded)) / len(loaded), dtype=torch.float32)}

class ObjaverseCameraDataset(Dataset):
    """Use the reconstruction view selections/GT with camera-only normalized RGB."""

    def __init__(self, dataset: Dataset, config: Any):
        self.dataset = dataset
        self.mean = torch.tensor(config.data.normalize_mean).view(1, 3, 1, 1)
        self.std = torch.tensor(config.data.normalize_std).view(1, 3, 1, 1)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index) -> dict[str, Any]:
        item = self.dataset[index]
        result = {key: item[key] for key in ('images', 'c2w', 'c2w_raw', 'focal', 'log_focal', 'scene_scale', 'scene_name', 'frame_indices', 'frame_span', 'num_views', 'intrinsics_outlier_fraction')}
        result['images'] = (result['images'] - self.mean) / self.std
        return result

def build_camera_training_loader(config, context, start_step: int):
    from .rec import ObjaverseReconstructionDataset, ReconstructionEpochBatchSampler
    from .re10k import _loader_options, load_catalog
    records = load_catalog(resolve_path(config.data.train_catalog, must_exist=True))
    dataset = ObjaverseCameraDataset(ObjaverseReconstructionDataset(records, config), config)
    sampler = ReconstructionEpochBatchSampler(records, config, context, start_step)
    return (DataLoader(dataset, batch_sampler=sampler, **_loader_options(config)), canonical_focal_values(config))

def build_camera_evaluation_loader(config, context, *, proxy: bool):
    from .rec import build_rayzer_benchmark_loader
    from .re10k import _loader_options
    if proxy:
        raise ValueError('Objaverse camera evaluation uses the full frozen even/random sets, not a proxy')
    datasets = [build_rayzer_benchmark_loader(config, context, split=split).dataset for split in ('even', 'random')]
    dataset = ObjaverseCameraDataset(ConcatDataset(datasets), config)
    return DataLoader(dataset, batch_size=1, shuffle=False, **_loader_options(config, evaluation=True))
