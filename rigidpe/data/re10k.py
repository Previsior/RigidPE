from __future__ import annotations
import json
import math
import random
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from typing import Any, Iterator, Sequence
import numpy as np
import torch
from omegaconf import DictConfig
from PIL import Image
from torch import Tensor
from torch.utils.data import BatchSampler, DataLoader, Dataset, DistributedSampler, Sampler
with redirect_stdout(StringIO()):
    from torchvision.transforms import Normalize as make_normalize_transform
from rigidpe.models.geometry import normalize_gt_centers
from rigidpe.utils.config import canonical_focal_values, resolve_path
from rigidpe.utils.distributed import DistributedContext
from rigidpe.utils.schedule import max_frame_distance_at_step

def _mixed_seed(base: int, *values: int) -> int:
    state = int(base) & 18446744073709551615
    for value in values:
        state ^= int(value) + 11400714819323198485 + (state << 6) + (state >> 2) & 18446744073709551615
    return state & 9223372036854775807

def _read_json(path: Path) -> Any:
    with path.open('r', encoding='utf-8') as handle:
        return json.load(handle)

def load_catalog(path: Path) -> list[dict[str, Any]]:
    payload = _read_json(path)
    scenes = payload.get('scenes') if isinstance(payload, dict) else None
    if not isinstance(scenes, list) or not scenes:
        raise RuntimeError(f'Catalog has no scenes: {path}')
    return scenes

def sample_frame_indices(num_frames: int, num_views: int, max_frame_distance: int, sampling: DictConfig, rng: random.Random) -> tuple[list[int], int]:
    minimum = int(sampling.min_frame_distance)
    maximum = min(int(max_frame_distance), int(num_frames) - 1)
    if maximum < minimum:
        raise ValueError(f'Scene with {num_frames} frames cannot satisfy distance [{minimum}, {maximum}]')
    distance = rng.randint(minimum, maximum)
    if distance - 1 < num_views - 2:
        raise ValueError(f'Frame distance {distance} has too few interior frames for {num_views} views')
    start = rng.randint(0, num_frames - distance - 1)
    end = start + distance
    if bool(sampling.keep_endpoints):
        indices = [start, end]
        indices.extend(rng.sample(range(start + 1, end), num_views - 2))
    else:
        indices = rng.sample(range(start, end + 1), num_views)
    if bool(sampling.shuffle_views):
        rng.shuffle(indices)
    return (indices, distance)

class EpochDistributedBatchSampler(Sampler[list[tuple[int, int, int, int]]]):
    """Shard a shuffled, no-replacement scene epoch and attach step-dependent view requests."""

    def __init__(self, records: Sequence[dict[str, Any]], config: DictConfig, context: DistributedContext, start_step: int):
        self.config = config
        self.context = context
        self.start_step = int(start_step)
        self.total_steps = int(config.train.total_steps)
        self.batch_size = int(config.train.batch_size_per_device)
        minimum_frames = int(config.data.sampling.min_frame_distance) + 1
        self.eligible = [index for (index, record) in enumerate(records) if int(record['num_frames']) >= minimum_frames]
        if not self.eligible:
            raise RuntimeError(f'No training scene has at least {minimum_frames} frames')
        sampling = config.data.sampling
        self.drop_last = bool(config.data.loader.drop_last)
        self.scene_sampler = DistributedSampler(self.eligible, num_replicas=context.world_size, rank=context.rank, shuffle=bool(sampling.shuffle_scenes), seed=int(config.experiment.seed), drop_last=self.drop_last)
        self.scene_batches = BatchSampler(self.scene_sampler, batch_size=self.batch_size, drop_last=self.drop_last)
        self.steps_per_epoch = len(self.scene_batches)
        if self.steps_per_epoch == 0:
            raise RuntimeError(f'No full training batch: {len(self.scene_sampler)} samples/rank, batch size {self.batch_size}')

    @property
    def num_eligible_scenes(self) -> int:
        return len(self.eligible)

    @property
    def samples_per_rank(self) -> int:
        return len(self.scene_sampler)

    @property
    def global_samples_used_per_epoch(self) -> int:
        if self.drop_last:
            return self.steps_per_epoch * self.batch_size * self.context.world_size
        return self.samples_per_rank * self.context.world_size

    @property
    def dropped_scenes_per_epoch(self) -> int:
        return max(self.num_eligible_scenes - self.global_samples_used_per_epoch, 0)

    @property
    def padded_scenes_per_epoch(self) -> int:
        return max(self.global_samples_used_per_epoch - self.num_eligible_scenes, 0)

    def position_at_step(self, step: int) -> tuple[int, int]:
        """Return the zero-based (epoch, batch-in-epoch) for an optimizer step."""
        if step < 0:
            raise ValueError(f'step must be non-negative, got {step}')
        return divmod(int(step), self.steps_per_epoch)

    def __iter__(self) -> Iterator[list[tuple[int, int, int, int]]]:
        sampling = self.config.data.sampling
        base_seed = int(self.config.experiment.seed)
        step = self.start_step
        (epoch, first_batch) = self.position_at_step(step)
        while step < self.total_steps:
            self.scene_sampler.set_epoch(epoch)
            for (batch_in_epoch, eligible_positions) in enumerate(self.scene_batches):
                if batch_in_epoch < first_batch:
                    continue
                shared_rng = random.Random(_mixed_seed(base_seed, step, 78))
                num_views = shared_rng.randint(int(sampling.min_views), int(sampling.max_views))
                max_distance = max_frame_distance_at_step(step, sampling)
                batch = []
                for (item, eligible_position) in enumerate(eligible_positions):
                    scene_index = self.eligible[int(eligible_position)]
                    sample_seed = _mixed_seed(base_seed, step, self.context.rank, item, scene_index)
                    batch.append((scene_index, num_views, max_distance, sample_seed))
                yield batch
                step += 1
                if step >= self.total_steps:
                    return
            epoch += 1
            first_batch = 0

    def __len__(self) -> int:
        return max(self.total_steps - self.start_step, 0)

class RE10KSceneDataset(Dataset[dict[str, Any]]):

    def __init__(self, records: Sequence[dict[str, Any]], config: DictConfig, *, normalize_images: bool=True):
        self.records = list(records)
        self.config = config
        self.normalize_images = bool(normalize_images)
        model = config.get('model', {})
        camera = model.get('camera_estimator', model)
        self.focal_axes = int(camera.get('decoder', {}).get('focal_axes', 1))
        self.image_size = int(config.data.image_size)
        self.normalize = make_normalize_transform(mean=tuple((float(value) for value in config.data.normalize_mean)), std=tuple((float(value) for value in config.data.normalize_std)))
        self.sample_retries = int(config.data.loader.sample_retries)
        minimum_frames = int(config.data.sampling.get('min_frame_distance', 0)) + 1
        self.eligible = [index for (index, record) in enumerate(self.records) if int(record['num_frames']) >= minimum_frames]

    def __len__(self) -> int:
        return len(self.records)

    def _resolve_metadata_path(self, record: dict[str, Any]) -> Path:
        root=resolve_path(self.config.data.processed_root,must_exist=True)
        path=root/str(record.get('split','train'))/'metadata'/f"{record['scene_name']}.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    def _preprocess_frame(self, frame: dict[str, Any]) -> tuple[Tensor, Tensor, Tensor, bool]:
        image_path = Path(str(frame['image_path']))
        if not image_path.is_absolute():
            image_path = resolve_path(self.config.data.processed_root, must_exist=True) / image_path
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        with Image.open(image_path) as source:
            image = source.convert('RGB')
            (width, height) = image.size
            if bool(self.config.data.require_landscape) and width < height:
                raise ValueError(f'Portrait frame is outside the documented RE10K preprocessing: {image_path}')
            side = min(width, height)
            left = (width - side) // 2
            top = (height - side) // 2
            image = image.crop((left, top, left + side, top + side))
            image = image.resize((self.image_size, self.image_size), resample=Image.Resampling.LANCZOS)
            pixels = torch.from_numpy(np.array(image, dtype=np.uint8, copy=True)).permute(2, 0, 1).float() / 255.0
        intrinsics = np.asarray(frame['fxfycxcy'], dtype=np.float64)
        if intrinsics.shape != (4,):
            raise ValueError(f'Expected fxfycxcy with four values in {image_path}')
        (fx, fy, cx, cy) = intrinsics.tolist()
        scale = float(self.image_size) / float(side)
        focal = torch.tensor([fy * scale] if self.focal_axes == 1 else [fx * scale, fy * scale], dtype=torch.float32)
        if not torch.isfinite(focal).all() or (focal <= 0).any():
            raise ValueError(f'Invalid focal in {image_path}')
        cx_processed = (cx - left) * scale
        cy_processed = (cy - top) * scale
        focal_rel = abs(fx - fy) / max(0.5 * (abs(fx) + abs(fy)), 1e-12)
        principal_rel = max(abs(cx_processed - self.image_size / 2.0), abs(cy_processed - self.image_size / 2.0)) / float(self.image_size)
        outlier = focal_rel > float(self.config.data.intrinsics.square_pixel_rel_tolerance) or principal_rel > float(self.config.data.intrinsics.principal_point_rel_tolerance)
        if outlier and bool(self.config.data.intrinsics.reject_outliers):
            raise ValueError(f'Intrinsics outside configured assumptions in {image_path}: square-pixel rel={focal_rel:.3g}, principal rel={principal_rel:.3g}')
        w2c = torch.as_tensor(frame['w2c'], dtype=torch.float64)
        if w2c.shape != (4, 4):
            raise ValueError(f'Expected a 4x4 w2c matrix in {image_path}')
        c2w = torch.linalg.inv(w2c).float()
        if not torch.isfinite(c2w).all():
            raise ValueError(f'Non-finite camera in {image_path}')
        if self.normalize_images:
            pixels = self.normalize(pixels)
        return (pixels, focal, c2w, outlier)

    def load_scene(self, record: dict[str, Any], frame_indices: Sequence[int], span: int) -> dict[str, Any]:
        metadata = _read_json(self._resolve_metadata_path(record))
        frames = metadata['frames']
        if any((index < 0 or index >= len(frames) for index in frame_indices)):
            raise IndexError(f"Frame index outside scene {record['scene_name']} with {len(frames)} frames")
        loaded = [self._preprocess_frame(frames[index]) for index in frame_indices]
        images = torch.stack([item[0] for item in loaded])
        focal = torch.stack([item[1] for item in loaded])
        c2w_raw = torch.stack([item[2] for item in loaded])
        camera_loss = self.config.loss.get('camera', self.config.loss)
        (normalized_centers, scene_scale) = normalize_gt_centers(c2w_raw[None, :, :3, 3], eps=float(camera_loss.translation.scale_eps))
        c2w = c2w_raw.clone()
        c2w[:, :3, 3] = normalized_centers[0]
        return {'images': images, 'c2w': c2w, 'c2w_raw': c2w_raw, 'log_focal': focal.log(), 'focal': focal, 'scene_scale': scene_scale[0], 'scene_name': str(record['scene_name']), 'frame_indices': torch.tensor(frame_indices, dtype=torch.int64), 'frame_span': torch.tensor(int(span), dtype=torch.int64), 'num_views': torch.tensor(len(frame_indices), dtype=torch.int64), 'intrinsics_outlier_fraction': torch.tensor(sum((bool(item[3]) for item in loaded)) / len(loaded), dtype=torch.float32)}

    def __getitem__(self, request: tuple[int, int, int, int]) -> dict[str, Any]:
        (scene_index, num_views, max_distance, seed) = map(int, request)
        retry_rng = random.Random(seed)
        last_error: Exception | None = None
        for attempt in range(self.sample_retries + 1):
            candidate = scene_index if attempt == 0 else self.eligible[retry_rng.randrange(len(self.eligible))]
            record = self.records[candidate]
            try:
                (indices, span) = sample_frame_indices(int(record['num_frames']), num_views, max_distance, self.config.data.sampling, retry_rng)
                return self.load_scene(record, indices, span)
            except (OSError, ValueError, KeyError, IndexError, RuntimeError) as error:
                last_error = error
        raise RuntimeError(f'Failed to load a valid training sample after {self.sample_retries + 1} attempts') from last_error

class RE10KManifestDataset(RE10KSceneDataset):

    def __init__(self, samples: Sequence[dict[str, Any]], config: DictConfig, split: str='test'):
        root = resolve_path(config.data.processed_root, must_exist=True)
        records = [{'scene_name': sample['scene_name'], 'num_frames': sample['num_frames'], 'split': split} for sample in samples]
        super().__init__(records, config)
        self.samples = list(samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        item = self.load_scene(self.records[index], sample['frame_indices'], int(sample['frame_span']))
        item['sample_id'] = sample['sample_id']
        return item

class SyntheticSceneDataset(Dataset[dict[str, Any]]):

    def __init__(self, config: DictConfig, records: Sequence[dict[str, Any]]):
        self.config = config
        self.records = list(records)
        self.size = int(config.data.image_size)

    def __len__(self) -> int:
        return len(self.records)

    def make_item(self, record: dict[str, Any], indices: Sequence[int], span: int, seed: int) -> dict[str, Any]:
        generator = torch.Generator().manual_seed(int(seed))
        images = torch.randn(len(indices), 3, self.size, self.size, generator=generator)
        c2w_raw = torch.eye(4).repeat(len(indices), 1, 1)
        for (output_index, frame_index) in enumerate(indices):
            angle = 0.6 * float(frame_index) / max(int(record['num_frames']) - 1, 1)
            (cosine, sine) = (math.cos(angle), math.sin(angle))
            c2w_raw[output_index, :3, :3] = torch.tensor([[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]])
            c2w_raw[output_index, :3, 3] = torch.tensor([0.4 * sine, 0.03 * output_index, 0.4 * cosine])
        (centers, scale) = normalize_gt_centers(c2w_raw[None, :, :3, 3], eps=float(self.config.loss.translation.scale_eps))
        c2w = c2w_raw.clone()
        c2w[:, :3, 3] = centers[0]
        canonical = canonical_focal_values(self.config)
        focal = torch.tensor(canonical, dtype=torch.float32).reshape(1, -1).expand(len(indices), -1)
        return {'images': images, 'c2w': c2w, 'c2w_raw': c2w_raw, 'log_focal': focal.log(), 'focal': focal, 'scene_scale': scale[0], 'scene_name': str(record['scene_name']), 'frame_indices': torch.tensor(indices), 'frame_span': torch.tensor(span), 'num_views': torch.tensor(len(indices)), 'intrinsics_outlier_fraction': torch.tensor(0.0)}

    def __getitem__(self, request: tuple[int, int, int, int]) -> dict[str, Any]:
        (scene_index, num_views, max_distance, seed) = map(int, request)
        record = self.records[scene_index]
        rng = random.Random(seed)
        (indices, span) = sample_frame_indices(int(record['num_frames']), num_views, max_distance, self.config.data.sampling, rng)
        return self.make_item(record, indices, span, seed)

class SyntheticEvalDataset(SyntheticSceneDataset):

    def __init__(self, config: DictConfig, context: DistributedContext):
        total = int(config.data.synthetic.eval_samples)
        frames = int(config.data.synthetic.frames_per_scene)
        all_indices = list(range(total))[context.rank::context.world_size]
        records = [{'scene_name': f'synthetic_eval_{index:04d}', 'num_frames': frames} for index in all_indices]
        super().__init__(config, records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        num_views = min(2 + index % 2, int(self.config.data.sampling.max_views))
        indices = torch.linspace(0, int(record['num_frames']) - 1, num_views).round().long().tolist()
        item = self.make_item(record, indices, indices[-1] - indices[0], _mixed_seed(99, index))
        item['sample_id'] = str(record['scene_name'])
        return item

def _loader_options(config: DictConfig, *, evaluation: bool=False) -> dict[str, Any]:
    loader_config = config.evaluation.loader if evaluation else config.data.loader
    workers = int(loader_config.num_workers)
    options: dict[str, Any] = {'num_workers': workers, 'pin_memory': bool(loader_config.pin_memory), 'persistent_workers': bool(loader_config.persistent_workers) and workers > 0}
    if workers > 0:
        options['prefetch_factor'] = int(loader_config.prefetch_factor)
    return options

def build_training_loader(config: DictConfig, context: DistributedContext, start_step: int) -> tuple[DataLoader, tuple[float, ...]]:
    if str(config.data.kind).lower() == 'objaverse':
        from .objaverse import build_camera_training_loader
        return build_camera_training_loader(config, context, start_step)
    if str(config.data.kind) == 'synthetic':
        records = [{'scene_name': f'synthetic_{index:05d}', 'num_frames': int(config.data.synthetic.frames_per_scene)} for index in range(int(config.data.synthetic.num_scenes))]
        dataset: Dataset = SyntheticSceneDataset(config, records)
        canonical_focal = canonical_focal_values(config)
    else:
        catalog_path = resolve_path(config.data.train_catalog, must_exist=True)
        records = load_catalog(catalog_path)
        if str(config.data.kind).lower() == 'dl3dv':
            from .dl3dv import DL3DVSceneDataset
            dataset = DL3DVSceneDataset(records, config)
        else:
            dataset = RE10KSceneDataset(records, config)
        canonical_focal = canonical_focal_values(config)
    sampler = EpochDistributedBatchSampler(records, config, context, start_step)
    loader = DataLoader(dataset, batch_sampler=sampler, **_loader_options(config))
    return (loader, canonical_focal)

def build_evaluation_loader(config: DictConfig, context: DistributedContext, *, proxy: bool) -> DataLoader:
    if str(config.data.kind).lower() == 'objaverse':
        from .objaverse import build_camera_evaluation_loader
        return build_camera_evaluation_loader(config, context, proxy=proxy)
    if str(config.data.kind) == 'synthetic':
        dataset: Dataset = SyntheticEvalDataset(config, context)
    else:
        manifest_path = resolve_path(config.data.proxy_manifest if proxy else config.data.test_manifest, must_exist=True)
        payload = _read_json(manifest_path)
        samples = payload['samples'][context.rank::context.world_size]
        if str(config.data.kind).lower() == 'dl3dv':
            from .dl3dv import DL3DVManifestDataset
            dataset = DL3DVManifestDataset(samples, config)
        else:
            dataset = RE10KManifestDataset(samples, config)
    return DataLoader(dataset, batch_size=1, shuffle=False, **_loader_options(config, evaluation=True))
