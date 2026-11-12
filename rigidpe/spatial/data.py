from __future__ import annotations
from functools import lru_cache
import json
import math
from pathlib import Path
import random
import numpy as np
from PIL import Image
import torch
from torch.utils.data import BatchSampler, DataLoader, DistributedSampler, Sampler
from rigidpe.data.dl3dv import (
    DL3DVSceneDataset,
    SceneScaleOutOfRange,
    _camera_value,
    check_scene_scale,
)
from rigidpe.data.re10k import _mixed_seed
from rigidpe.spatial.config import (
    fingerprint,
    protocol_config,
    scene_scale_filter_settings,
)
from rigidpe.utils.config import resolve_path


def sample_pool(num_frames, sampling, rng):
    """Uniform spaced subset: sample compressed indices, then expand the gaps."""
    span = rng.randint(sampling.min_window_span, sampling.max_window_span)
    start = rng.randrange(num_frames - span)
    (count, gap) = (int(sampling.pool_size), int(sampling.min_frame_gap))
    compressed = sorted(rng.sample(range(span + 1 - (gap - 1) * (count - 1)), count))
    return (
        [start + value + (gap - 1) * i for (i, value) in enumerate(compressed)],
        start,
        span,
    )


def constant_intrinsics(metadata, pool, rtol):
    values = [
        [
            _camera_value(metadata, metadata["frames"][i], key)
            for key in ("fl_x", "fl_y", "cx", "cy", "w", "h")
        ]
        for i in pool
    ]
    values = np.asarray(values, dtype=np.float64)
    return bool(
        np.isfinite(values).all()
        and (values[:, [0, 1, 4, 5]] > 0).all()
        and np.allclose(values, values[:1], rtol=rtol, atol=1e-06)
    )


def view_sample(group, views):
    frames = [group["bad_frame"], *group["references"][: views - 1]]
    if len(frames) != views:
        raise ValueError("Candidate pool does not contain enough references")
    order = group.get("orders", {}).get(str(views))
    if order is None:
        order = list(range(views))
        random.Random(_mixed_seed(group["order_seed"], views)).shuffle(order)
    poses = [group["donor_frame"], *frames[1:]]
    return ([frames[i] for i in order], [poses[i] for i in order], order.index(0))


def sample_group(metadata, cfg, rng, *, scene_scale_range=None, scene_name=""):
    """Assign roles only AFTER candidate-wide checks; no bad-pair rejection."""
    for _ in range(cfg.data.loader.sample_retries):
        (pool, start, span) = sample_pool(
            len(metadata["frames"]), cfg.data.sampling, rng
        )
        if not constant_intrinsics(metadata, pool, cfg.data.intrinsics.constant_rtol):
            continue
        poses = np.asarray(
            [metadata["frames"][i]["transform_matrix"] for i in pool], dtype=np.float64
        )
        if poses.shape != (len(pool), 4, 4) or not np.isfinite(poses).all():
            continue
        rotations = poses[:, :3, :3]
        if not (
            np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=0.001)
            and np.allclose(np.linalg.det(rotations), 1, atol=0.001)
        ):
            continue
        if scene_scale_range is not None:
            check_scene_scale(
                [metadata["frames"][i] for i in pool], scene_name, scene_scale_range
            )
        break
    else:
        raise ValueError(
            "No valid constant-intrinsics candidate pool within retry budget"
        )
    (bad_slot, donor_slot) = rng.sample(range(len(pool)), 2)
    references = [i for (j, i) in enumerate(pool) if j not in (bad_slot, donor_slot)]
    rng.shuffle(references)
    (a, b) = (poses[bad_slot], poses[donor_slot])
    angle = math.degrees(
        math.acos(float(np.clip((np.sum(a[:3, :3] * b[:3, :3]) - 1) / 2, -1, 1)))
    )
    centers = poses[:, :3, 3]
    rms = math.sqrt(
        float(2 * np.square(centers - centers.mean(0)).sum() / (len(pool) - 1))
    )
    distance = float(np.linalg.norm(a[:3, 3] - b[:3, 3]))
    group = dict(
        pool=pool,
        window_start=start,
        window_span=span,
        bad_frame=pool[bad_slot],
        donor_frame=pool[donor_slot],
        references=references,
        order_seed=rng.getrandbits(63),
        rotation_error_deg=angle,
        translation_error=distance / cfg.data.translation_divisor,
        translation_error_relative=distance / max(rms, 1e-08),
        replacement_frame_gap=abs(pool[bad_slot] - pool[donor_slot]),
    )
    group["orders"] = {}
    for views in cfg.evaluation.views:
        order = list(range(views))
        random.Random(_mixed_seed(group["order_seed"], views)).shuffle(order)
        group["orders"][str(views)] = order
    return group


def load_manifest(cfg):
    path = resolve_path(cfg.data.manifest)
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing; run python -m rigidpe.data.prepare_spatial first"
        )
    payload = json.loads(path.read_text())
    digest = payload.pop("fingerprint")
    if fingerprint(payload) != digest:
        raise ValueError("Spatial manifest checksum does not match its contents")
    if payload["protocol"] != protocol_config(cfg):
        raise ValueError(
            "Sampling/preprocessing differs from the prepared manifest; prepare a new manifest path"
        )
    payload["fingerprint"] = digest
    sets = [
        set((r["scene_name"] for r in payload["records"][s]))
        for s in ("train", "validation", "test")
    ]
    if any((sets[a] & sets[b] for (a, b) in ((0, 1), (0, 2), (1, 2)))):
        raise ValueError("Spatial train/validation/test scenes overlap")
    return payload


class SpatialDataset(DL3DVSceneDataset):
    def __init__(self, records, cfg, *, groups=None, views=None):
        super().__init__(records, cfg, normalize_images=False)
        (self.groups, self.views) = (groups, views)
        self.root = resolve_path(cfg.data.root, must_exist=True)
        scale_filter = scene_scale_filter_settings(cfg)
        self.scene_scale_range = None
        self.scene_scale_retries = 0
        if groups is None and scale_filter["enabled"]:
            self.scene_scale_range = (
                float(scale_filter["min"]),
                float(scale_filter["max"]),
            )
            self.scene_scale_retries = int(scale_filter["same_scene_retries"])

    @lru_cache(maxsize=32)
    def metadata(self, relative):
        directory = self.root / relative
        return (json.loads((directory / "transforms.json").read_text()), directory)

    def __len__(self):
        return len(self.groups) if self.groups is not None else len(self.records)

    def __getitem__(self, request):
        if self.groups is not None:
            group = self.groups[request]
            record = self.records[group["scene_index"]]
            (metadata, directory) = self.metadata(record["scene_relpath"])
            return self.load_group(
                record, metadata, directory, group, self.views, group["sample_id"]
            )
        (index, views, seed) = request
        rng = random.Random(seed)
        errors = []
        last_error = None
        rejections = {
            f"scene_scale_reject_{reason}": 0 for reason in ("low", "high", "nonfinite")
        }
        for attempt in range(self.sample_retries + 1):
            candidate = (
                index
                if attempt == 0
                else self.eligible[rng.randrange(len(self.eligible))]
            )
            record = self.records[candidate]
            for _ in range(self.scene_scale_retries + 1):
                try:
                    (metadata, directory) = self.metadata(record["scene_relpath"])
                    group = sample_group(
                        metadata,
                        self.config,
                        rng,
                        scene_scale_range=self.scene_scale_range,
                        scene_name=record["scene_name"],
                    )
                    item = self.load_group(
                        record, metadata, directory, group, views, f"train_{seed}"
                    )
                    item["sample_retry_count"] = attempt
                    item.update(rejections)
                    item["sample_retry_errors"] = json.dumps(errors) if errors else ""
                    return item
                except SceneScaleOutOfRange as error:
                    last_error = error
                    rejections[f"scene_scale_reject_{error.reason}"] += 1
                    errors.append(
                        dict(
                            scene_name=record["scene_name"],
                            error=f"{type(error).__name__}: {error}",
                        )
                    )
                except (OSError, ValueError, KeyError, IndexError) as error:
                    last_error = error
                    errors.append(
                        dict(
                            scene_name=record["scene_name"],
                            error=f"{type(error).__name__}: {error}",
                        )
                    )
                    break
        raise RuntimeError(
            f"Failed to load spatial training sample train_{seed} after {self.sample_retries + 1} attempts; last error: {last_error}"
        ) from last_error

    def image_path(self, frame, directory):
        return (
            directory / self.config.data.image_directory / Path(frame["file_path"]).name
        )

    def load_group(self, record, metadata, directory, group, views, sample_id):
        (frames, pose_frames, label) = view_sample(group, views)
        loaded = []
        for i in frames:
            frame = metadata["frames"][i]
            try:
                loaded.append(self._preprocess_dl3dv_frame(frame, metadata, directory))
            except OSError as error:
                raise OSError(
                    f"Cannot read image {self.image_path(frame, directory)}: {error}"
                ) from error
        poses = torch.tensor(
            [metadata["frames"][i]["transform_matrix"] for i in pose_frames],
            dtype=torch.float32,
        )
        rotation = poses[:, :3, :3] * torch.tensor([1.0, -1.0, -1.0])[None, None]
        result = dict(
            images=torch.stack([x[0] for x in loaded]),
            rotation=rotation,
            center=poses[:, :3, 3] / self.config.data.translation_divisor,
            focal=torch.stack([x[1] for x in loaded]),
            label=torch.tensor(label),
            scene_name=record["scene_name"],
            sample_id=sample_id,
            frame_indices=torch.tensor(frames),
            pose_frame_indices=torch.tensor(pose_frames),
            frame_span=max(frames) - min(frames),
        )
        for key in (
            "window_span",
            "rotation_error_deg",
            "translation_error",
            "translation_error_relative",
            "replacement_frame_gap",
        ):
            result[key] = group[key]
        return result


class SpatialEvaluationImageCheck(SpatialDataset):
    """Check all actual 17-view inputs once, so 5/9/17 share the same exclusions."""

    def __getitem__(self, index):
        group = self.groups[index]
        record = self.records[group["scene_index"]]
        path = self.root / record["scene_relpath"] / "transforms.json"
        try:
            (metadata, directory) = self.metadata(record["scene_relpath"])
            (frames, _, _) = view_sample(group, max(self.config.evaluation.views))
            for i in frames:
                path = self.image_path(metadata["frames"][i], directory)
                with Image.open(path) as source:
                    source.convert("RGB").load()
        except OSError as error:
            return dict(
                index=index,
                sample_id=group["sample_id"],
                scene_name=record["scene_name"],
                path=str(path),
                error=f"{type(error).__name__}: {error}",
            )
        return dict(index=index, error="")


class SpatialBatchSampler(Sampler):
    """Same N on every rank/update, exact step-addressed data on resume."""

    def __init__(
        self, records, cfg, context, start_step=0, *, sampling_world_size=None
    ):
        (self.cfg, self.context, self.start_step) = (cfg, context, start_step)
        self.sampling_world_size = (
            context.world_size
            if sampling_world_size is None
            else int(sampling_world_size)
        )
        global_batch = cfg.train.batch_size_per_device * context.world_size
        if self.sampling_world_size < 1 or global_batch % self.sampling_world_size:
            raise ValueError(
                "Sampling world size must be positive and divide the global batch"
            )
        self.sampler = DistributedSampler(
            records,
            num_replicas=context.world_size,
            rank=context.rank,
            shuffle=True,
            seed=cfg.data.sampling.seed,
            drop_last=True,
        )
        self.batches = BatchSampler(
            self.sampler, cfg.train.batch_size_per_device, drop_last=True
        )
        if not len(self.batches):
            raise ValueError("Training scenes are fewer than one global batch")

    def __len__(self):
        return max(0, self.cfg.train.total_steps - self.start_step)

    def __iter__(self):
        step = self.start_step
        (epoch, skip) = divmod(step, len(self.batches))
        s = self.cfg.data.sampling
        while step < self.cfg.train.total_steps:
            self.sampler.set_epoch(epoch)
            for batch_index, indices in enumerate(self.batches):
                if batch_index < skip:
                    continue
                views = random.Random(_mixed_seed(s.seed, step, 1447642455)).randint(
                    s.min_views, s.max_views
                )
                requests = []
                for slot, i in enumerate(indices):
                    global_slot = slot * self.context.world_size + self.context.rank
                    (original_slot, original_rank) = divmod(
                        global_slot, self.sampling_world_size
                    )
                    requests.append(
                        (
                            i,
                            views,
                            _mixed_seed(s.seed, step, original_rank, original_slot, i),
                        )
                    )
                yield requests
                step += 1
                if step >= self.cfg.train.total_steps:
                    return
            (epoch, skip) = (epoch + 1, 0)


def loader_options(cfg, *, evaluation=False):
    workers = cfg.evaluation.num_workers if evaluation else cfg.data.loader.num_workers
    options = dict(
        num_workers=workers,
        pin_memory=cfg.data.loader.pin_memory and torch.cuda.is_available(),
    )
    if workers:
        options.update(
            multiprocessing_context="spawn",
            prefetch_factor=cfg.data.loader.prefetch_factor,
            timeout=cfg.data.loader.timeout_seconds,
            persistent_workers=not evaluation,
        )
    options["generator"] = torch.Generator().manual_seed(cfg.data.sampling.seed)
    return options


def training_loader(cfg, manifest, context, start_step=0, *, sampling_world_size=None):
    records = manifest["records"]["train"]
    return DataLoader(
        SpatialDataset(records, cfg),
        batch_sampler=SpatialBatchSampler(
            records, cfg, context, start_step, sampling_world_size=sampling_world_size
        ),
        **loader_options(cfg),
    )
