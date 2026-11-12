from __future__ import annotations
import json
import random
from pathlib import Path
from typing import Any, Iterator, Sequence
import torch
from omegaconf import DictConfig
from torch.utils.data import BatchSampler, DataLoader, DistributedSampler, Sampler, default_collate
from rigidpe.data.dl3dv import DL3DVSceneDataset, SceneScaleOutOfRange
from rigidpe.data.dl3dv import RayZerDL3DVBenchmarkDataset
from rigidpe.data.objaverse import ObjaverseSceneDataset
from rigidpe.data.re10k import RE10KSceneDataset, _loader_options, _mixed_seed, load_catalog
from rigidpe.utils.config import canonical_focal_values, resolve_path
from rigidpe.utils.distributed import DistributedContext
from rigidpe.utils.schedule import frame_distance_range_at_step

def sample_rayzer_views(num_frames: int, min_frame_distance: int, max_frame_distance: int, rng: random.Random, *, num_source_views: int, num_target_views: int, strict_temporal_order: bool=False) -> tuple[list[int], tuple[int, ...], tuple[int, ...], int]:
    """Endpoint-window protocol with disjoint source and target views.

    The default preserves the historical sampler's random middle-frame order.
    Strict temporal mode sorts the sampled union by its original frame index and
    remaps source/target positions accordingly.
    """
    num_source = int(num_source_views)
    num_target = int(num_target_views)
    num_union = num_source + num_target
    if num_source < 2 or num_target < 1:
        raise ValueError('Endpoint-window sampling requires at least 2 source and 1 target views')
    minimum = min(int(min_frame_distance), int(num_frames) - 1)
    minimum = max(minimum, num_union - 1)
    maximum = min(int(max_frame_distance), int(num_frames) - 1)
    if maximum < minimum:
        raise ValueError(f'Scene with {num_frames} frames cannot satisfy [{minimum},{maximum}]')
    span = rng.randint(minimum, maximum)
    start = rng.randint(0, num_frames - span - 1)
    end = start + span
    union = [start, *rng.sample(range(start + 1, end), num_union - 2), end]
    source = [0, num_union - 1, *rng.sample(range(1, num_union - 1), num_source - 2)]
    source.sort()
    source_set = set(source)
    target = [position for position in range(num_union) if position not in source_set]
    if strict_temporal_order:
        temporal_order = sorted(range(num_union), key=union.__getitem__)
        remap = {old: new for (new, old) in enumerate(temporal_order)}
        union = [union[old] for old in temporal_order]
        source = sorted((remap[position] for position in source))
        target = sorted((remap[position] for position in target))
    return (union, tuple(source), tuple(target), span)

def minimum_training_frames(sampling):
    return int(sampling.final_min_frame_distance) + 1
ReconstructionRequest = tuple[int, int, int, int, tuple[int, ...], tuple[int, ...]]

class ReconstructionEpochBatchSampler(Sampler[list[ReconstructionRequest]]):
    """No-replacement scene epochs with one shared S/T template per update."""

    def __init__(self, records: Sequence[dict[str, Any]], config: DictConfig, context: DistributedContext, start_step: int):
        self.records = list(records)
        self.config = config
        self.context = context
        self.start_step = int(start_step)
        self.total_steps = int(config.train.total_steps)
        self.batch_size = int(config.train.batch_size_per_device)
        minimum_frames = minimum_training_frames(config.data.sampling)
        self.eligible = [index for (index, record) in enumerate(records) if int(record['num_frames']) >= minimum_frames]
        if not self.eligible:
            raise RuntimeError('No eligible reconstruction training scenes')
        self.drop_last = bool(config.data.loader.drop_last)
        self.scene_sampler = DistributedSampler(self.eligible, num_replicas=context.world_size, rank=context.rank, shuffle=bool(config.data.sampling.shuffle_scenes), seed=int(config.experiment.seed), drop_last=self.drop_last)
        self.scene_batches = BatchSampler(self.scene_sampler, self.batch_size, self.drop_last)
        self.steps_per_epoch = len(self.scene_batches)
        if self.steps_per_epoch == 0:
            raise RuntimeError('No full distributed training batch')

    @property
    def num_eligible_scenes(self) -> int:
        return len(self.eligible)

    @property
    def samples_per_rank(self) -> int:
        return len(self.scene_sampler)

    @property
    def global_samples_used_per_epoch(self) -> int:
        return self.steps_per_epoch * self.batch_size * self.context.world_size

    @property
    def dropped_scenes_per_epoch(self) -> int:
        return max(self.num_eligible_scenes - self.global_samples_used_per_epoch, 0)

    def position_at_step(self, step: int) -> tuple[int, int]:
        return divmod(int(step), self.steps_per_epoch)

    def __iter__(self) -> Iterator[list[ReconstructionRequest]]:
        sampling = self.config.data.sampling
        seed = int(self.config.experiment.seed)
        step = self.start_step
        (epoch, first_batch) = self.position_at_step(step)
        while step < self.total_steps:
            self.scene_sampler.set_epoch(epoch)
            for (batch_index, positions) in enumerate(self.scene_batches):
                if batch_index < first_batch:
                    continue
                (min_distance, max_distance) = frame_distance_range_at_step(step, sampling)
                requests = []
                for (item, position) in enumerate(positions):
                    scene_index = self.eligible[int(position)]
                    item_seed = _mixed_seed(seed, step, self.context.rank, item, scene_index)
                    item_rng = random.Random(item_seed)
                    rayzer = sampling.rayzer
                    (_, source_positions, target_positions, _) = sample_rayzer_views(int(self.records[scene_index]['num_frames']), min_distance, max_distance, item_rng, num_source_views=int(rayzer.num_source_views), num_target_views=int(rayzer.num_target_views), strict_temporal_order=bool(sampling.rayzer.get('strict_temporal_order', False)))
                    requests.append((scene_index, min_distance, max_distance, item_seed, source_positions, target_positions))
                yield requests
                step += 1
                if step >= self.total_steps:
                    return
            epoch += 1
            first_batch = 0

    def __len__(self) -> int:
        return max(self.total_steps - self.start_step, 0)

class ReconstructionSamplingMixin:
    """Shared view requests, retry policy and source/target assembly."""

    def __init__(self, records: Sequence[dict[str, Any]], config: DictConfig):
        super().__init__(records, config, normalize_images=False)
        scale_filter = config.data.sampling.get('scene_scale_filter', {})
        self.scene_scale_range = None
        self.scene_scale_retries = 0
        if str(config.data.kind).lower() == 'dl3dv' and bool(scale_filter.get('enabled', False)):
            self.scene_scale_range = (float(scale_filter['min']), float(scale_filter['max']))
            self.scene_scale_retries = int(scale_filter['same_scene_retries'])
        minimum_frames = minimum_training_frames(config.data.sampling)
        self.eligible = [index for (index, record) in enumerate(self.records) if int(record['num_frames']) >= minimum_frames]

    def _assemble(self, record: dict[str, Any], union: Sequence[int], source_positions: Sequence[int], target_positions: Sequence[int], span: int, candidate_count: int, *, scene_scale_range: tuple[float, float] | None=None) -> dict[str, Any]:
        if scene_scale_range is None:
            item = self.load_scene(record, union, span)
        else:
            item = self.load_scene(record, union, span, scene_scale_range=scene_scale_range)
        source_tensor = torch.tensor(source_positions, dtype=torch.int64)
        target_tensor = torch.tensor(target_positions, dtype=torch.int64)
        source_set = set((int(value) for value in source_positions))
        item.update({'source_indices': source_tensor, 'target_indices': target_tensor, 'target_images': item['images'].index_select(0, target_tensor), 'target_seen': torch.tensor([int(value) in source_set for value in target_positions], dtype=torch.bool), 'num_source_views': torch.tensor(len(source_positions)), 'num_target_views': torch.tensor(len(target_positions)), 'num_union_views': torch.tensor(len(union)), 'candidate_views': torch.tensor(int(candidate_count))})
        return item

    def __getitem__(self, request: ReconstructionRequest) -> dict[str, Any]:
        (scene_index, min_distance, max_distance, seed, source_positions, target_positions) = request
        (scene_index, min_distance, max_distance, seed) = map(int, (scene_index, min_distance, max_distance, seed))
        source_positions = tuple(map(int, source_positions))
        target_positions = tuple(map(int, target_positions))
        occupied = set(source_positions) | set(target_positions)
        if not occupied or occupied != set(range(max(occupied) + 1)):
            raise ValueError(f'Invalid source/target union template: {request}')
        num_union = len(occupied)
        rng = random.Random(seed)
        last_error: Exception | None = None
        rejections = {f'scene_scale_reject_{reason}': 0 for reason in ('low', 'high', 'nonfinite')}
        for attempt in range(self.sample_retries + 1):
            candidate = scene_index if attempt == 0 else self.eligible[rng.randrange(len(self.eligible))]
            record = self.records[candidate]
            for _ in range(self.scene_scale_retries + 1):
                try:
                    rayzer = self.config.data.sampling.rayzer
                    (union, sampled_source, sampled_target, span) = sample_rayzer_views(int(record['num_frames']), min_distance, max_distance, rng, num_source_views=int(rayzer.num_source_views), num_target_views=int(rayzer.num_target_views), strict_temporal_order=bool(self.config.data.sampling.rayzer.get('strict_temporal_order', False)))
                    (source_positions, target_positions) = (sampled_source, sampled_target)
                    candidate_count = int(rayzer.num_union_views)
                    item = self._assemble(record, union, source_positions, target_positions, span, candidate_count, scene_scale_range=self.scene_scale_range)
                    if self.scene_scale_range is not None:
                        item.update({key: torch.tensor(value) for (key, value) in rejections.items()})
                        item['sample_scene_retries'] = torch.tensor(attempt)
                    return item
                except SceneScaleOutOfRange as error:
                    last_error = error
                    rejections[f'scene_scale_reject_{error.reason}'] += 1
                except (OSError, ValueError, KeyError, IndexError, RuntimeError) as error:
                    last_error = error
                    break
        raise RuntimeError('Failed to load a reconstruction sample') from last_error

class DL3DVReconstructionDataset(ReconstructionSamplingMixin, DL3DVSceneDataset):
    pass

class ObjaverseReconstructionDataset(ReconstructionSamplingMixin, ObjaverseSceneDataset):
    pass

class RE10KReconstructionDataset(ReconstructionSamplingMixin, RE10KSceneDataset):
    pass

class RE10KReconstructionManifestDataset(RE10KReconstructionDataset):
    """Read frozen 8x4 selections directly from the original RE10K test split."""

    def __init__(self, samples: Sequence[dict[str, Any]], config: DictConfig):
        root = resolve_path(config.data.rayzer_benchmark.root, must_exist=True)
        records = [dict(scene_name=s['scene_name'], num_frames=s['num_frames'], split='test', metadata_path=str(root / 'metadata' / f"{s['scene_name']}.json")) for s in samples]
        super().__init__(records, config)
        self.samples = list(samples)
        for sample in self.samples:
            (frames, source, target) = (sample[key] for key in ('frame_indices', 'source_indices', 'target_indices'))
            if len(frames) != 12 or len(set(frames)) != 12 or min(frames) < 0 or (max(frames) >= sample['num_frames']) or (len(source) != 8) or (len(target) != 4) or (set(source) & set(target)) or (set(source) | set(target) != set(range(12))) or (max(frames) - min(frames) != sample['frame_span']):
                raise ValueError(f"Invalid frozen RE10K 8x4 selection: {sample['scene_name']}")

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        item = self._assemble(self.records[index], sample['frame_indices'], sample['source_indices'], sample['target_indices'], sample['frame_span'], 12)
        item['sample_id'] = sample['sample_id']
        return item

def _read_samples(path: Path) -> list[dict[str, Any]]:
    with path.open('r', encoding='utf-8') as handle:
        payload = json.load(handle)
    samples = payload.get('samples', [])
    if not samples:
        raise RuntimeError(f'Reconstruction manifest has no samples: {path}')
    return samples

def reconstruction_collate(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate fixed-shape view samples; indices may differ between scenes."""
    if not items:
        raise ValueError('Cannot collate an empty reconstruction batch')
    first = items[0]
    count = int(first['num_union_views'])
    source_shape = first['source_indices'].shape
    target_shape = first['target_indices'].shape
    for item in items:
        if int(item['num_union_views']) != count:
            raise RuntimeError('A reconstruction batch contains mixed Nu')
        if item['source_indices'].shape != source_shape:
            raise RuntimeError('A reconstruction batch contains mixed source counts')
        if item['target_indices'].shape != target_shape:
            raise RuntimeError('A reconstruction batch contains mixed target counts')
        if item['images'].shape[0] != count:
            raise RuntimeError(f"Union image axis {item['images'].shape[0]} does not match Nu={count}")
    return default_collate(items)

def build_reconstruction_training_loader(config: DictConfig, context: DistributedContext, start_step: int) -> tuple[DataLoader, tuple[float, ...]]:
    records = load_catalog(resolve_path(config.data.train_catalog, must_exist=True))
    kind = str(config.data.kind).lower()
    dataset_types = {'dl3dv': DL3DVReconstructionDataset, 'objaverse': ObjaverseReconstructionDataset, 're10k': RE10KReconstructionDataset}
    if kind not in dataset_types:
        raise ValueError(f'Unsupported reconstruction dataset: {kind!r}')
    dataset = dataset_types[kind](records, config)
    sampler = ReconstructionEpochBatchSampler(records, config, context, start_step)
    return (DataLoader(dataset, batch_sampler=sampler, collate_fn=reconstruction_collate, **_loader_options(config)), canonical_focal_values(config))

def build_rayzer_benchmark_loader(config: DictConfig, context: DistributedContext, *, split: str) -> DataLoader:
    split = str(split).lower()
    if split not in {'even', 'random'}:
        raise ValueError(f'Unknown RayZer benchmark split: {split!r}')
    benchmark = config.data.rayzer_benchmark
    root = resolve_path(benchmark.root, must_exist=True)
    index_path = resolve_path(benchmark[f'{split}_index'], must_exist=True)
    if str(config.data.kind).lower() == 're10k':
        samples = _read_samples(index_path)
        expected = benchmark.get('expected_num_scenes')
        if expected is not None and len(samples) != int(expected):
            raise RuntimeError(f'Expected {expected} RE10K scenes in {index_path}, found {len(samples)}')
        dataset = RE10KReconstructionManifestDataset(samples[context.rank::context.world_size], config)
        return DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=reconstruction_collate, **_loader_options(config, evaluation=True))
    dataset = RayZerDL3DVBenchmarkDataset(root, index_path, config, expected_num_scenes=int(benchmark.get('expected_num_scenes', 140)), expected_num_source_views=int(benchmark.get('num_source_views', 16)), expected_num_target_views=int(benchmark.get('num_target_views', 8)), strict_temporal_order=bool(config.data.sampling.rayzer.get('strict_temporal_order', False)))
    samples = dataset.samples[context.rank::context.world_size]
    dataset.samples = samples
    return DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=reconstruction_collate, **_loader_options(config, evaluation=True))
