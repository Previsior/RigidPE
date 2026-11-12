from __future__ import annotations
import logging
import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.utils.data import DataLoader
from rigidpe.spatial.config import fingerprint
from rigidpe.spatial.data import (
    SpatialDataset,
    SpatialEvaluationImageCheck,
    loader_options,
)
from rigidpe.utils.config import dump_json_atomic
from rigidpe.utils.distributed import gather_objects

MODEL_INPUTS = ("images", "rotation", "center", "focal")
LOG = logging.getLogger("spatial")


def model_inputs(batch, device):
    return {key: batch[key].to(device, non_blocking=True) for key in MODEL_INPUTS}


def autocast(cfg, device):
    return torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=cfg.train.amp_dtype == "bfloat16",
    )


def evaluation_loaders(cfg, manifest, subset, context, *, report_path=None):
    (records, groups) = (manifest["records"][subset], manifest["groups"][subset])
    checks = SpatialEvaluationImageCheck(records, cfg, groups=groups)
    check_loader = DataLoader(
        checks,
        batch_size=None,
        sampler=range(context.rank, len(checks), context.world_size),
        **loader_options(cfg, evaluation=True),
    )
    if context.is_main:
        LOG.info(
            "Checking %s images for %d paired evaluation groups", subset, len(groups)
        )
    excluded = [row for row in check_loader if row["error"]]
    excluded = sorted(
        (row for rows in gather_objects(excluded) for row in rows),
        key=lambda row: row["index"],
    )
    excluded_indices = {row["index"] for row in excluded}
    retained = [group for (i, group) in enumerate(groups) if i not in excluded_indices]
    scene_indices = sorted({group["scene_index"] for group in retained})
    scene_mapping = {old: new for (new, old) in enumerate(scene_indices)}
    filtered_records = [records[i] for i in scene_indices]
    filtered_groups = [
        dict(group, scene_index=scene_mapping[group["scene_index"]])
        for group in retained
    ]
    report = dict(
        subset=subset,
        manifest_fingerprint=manifest["fingerprint"],
        original_num_samples=len(groups),
        num_samples=len(retained),
        original_num_scenes=len(records),
        num_scenes=len(filtered_records),
        excluded_samples=excluded,
        excluded_scenes=[
            r["scene_name"] for (i, r) in enumerate(records) if i not in scene_mapping
        ],
        retained_sample_ids=[group["sample_id"] for group in retained],
    )
    report["fingerprint"] = fingerprint(
        dict(
            manifest=manifest["fingerprint"],
            subset=subset,
            retained_sample_ids=report["retained_sample_ids"],
        )
    )
    if context.is_main:
        LOG.info(
            "%s: retained %d/%d groups, %d/%d scenes; excluded %d unreadable groups; fingerprint=%s",
            subset,
            len(retained),
            len(groups),
            len(filtered_records),
            len(records),
            len(excluded),
            report["fingerprint"],
        )
        if report_path is not None:
            dump_json_atomic(report, report_path)
    if not retained:
        raise RuntimeError(
            f"No readable spatial {subset} groups remain after image checks"
        )
    loaders = {}
    for views in cfg.evaluation.views:
        dataset = SpatialDataset(
            filtered_records, cfg, groups=filtered_groups, views=views
        )
        dataset.image_check_report = report
        loaders[views] = DataLoader(
            dataset,
            batch_size=cfg.evaluation.batch_size_per_device,
            sampler=range(context.rank, len(dataset), context.world_size),
            **loader_options(cfg, evaluation=True),
        )
    return loaders


@torch.no_grad()
def evaluate(model, cfg, loaders, context, *, output=None):
    was_training = model.training
    model.eval()
    (metrics, predictions) = ({}, {})
    for views, loader in loaders.items():
        scenes = loader.dataset.records
        lookup = {r["scene_name"]: i for (i, r) in enumerate(scenes)}
        totals = torch.zeros(len(scenes), 3, dtype=torch.float64, device=context.device)
        rows = []
        for batch in loader:
            inputs = model_inputs(batch, context.device)
            labels = batch["label"].to(context.device, non_blocking=True)
            with autocast(cfg, context.device):
                logits = model(**inputs)
                losses = F.cross_entropy(logits, labels, reduction="none")
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Non-finite spatial evaluation logits")
            predicted = logits.argmax(-1)
            correct = predicted.eq(labels)
            indices = torch.tensor(
                [lookup[s] for s in batch["scene_name"]], device=context.device
            )
            totals.index_add_(
                0,
                indices,
                torch.stack(
                    (
                        losses.double(),
                        correct.double(),
                        torch.ones_like(losses).double(),
                    ),
                    -1,
                ),
            )
            if output is not None:
                probabilities = logits.softmax(-1).cpu().tolist()
                for i, name in enumerate(batch["sample_id"]):
                    row = dict(
                        sample_id=name,
                        scene_name=batch["scene_name"][i],
                        label=int(batch["label"][i]),
                        prediction=int(predicted[i]),
                        probabilities=probabilities[i],
                        frame_indices=batch["frame_indices"][i].tolist(),
                        pose_frame_indices=batch["pose_frame_indices"][i].tolist(),
                    )
                    for key in (
                        "frame_span",
                        "window_span",
                        "rotation_error_deg",
                        "translation_error",
                        "translation_error_relative",
                        "replacement_frame_gap",
                    ):
                        row[key] = batch[key][i].item()
                    rows.append(row)
        if dist.is_initialized():
            dist.all_reduce(totals)
        values = totals.cpu().numpy()
        if (values[:, 2] == 0).any() or int(values[:, 2].sum()) != len(loader.dataset):
            raise RuntimeError("Evaluation missed or duplicated samples")
        scene_accuracy = values[:, 1] / values[:, 2]
        rng = np.random.default_rng(cfg.data.sampling.seed)
        bootstrap = np.array(
            [
                rng.choice(scene_accuracy, len(scene_accuracy)).mean()
                for _ in range(1000)
            ]
        )
        (low, high) = np.quantile(bootstrap, [0.025, 0.975])
        prefix = f"views{views}"
        report = loader.dataset.image_check_report
        metrics.update(
            {
                f"{prefix}/accuracy": float(scene_accuracy.mean()),
                f"{prefix}/loss": float(values[:, 0].sum() / values[:, 2].sum()),
                f"{prefix}/ci95_low": float(low),
                f"{prefix}/ci95_high": float(high),
                f"{prefix}/num_samples": int(values[:, 2].sum()),
                f"{prefix}/num_scenes": len(scenes),
                f"{prefix}/num_excluded_samples": len(report["excluded_samples"]),
                f"{prefix}/num_excluded_scenes": len(report["excluded_scenes"]),
            }
        )
        if output is not None:
            gathered = gather_objects(rows)
            if context.is_main:
                predictions[str(views)] = sorted(
                    (row for rank_rows in gathered for row in rank_rows),
                    key=lambda row: row["sample_id"],
                )
    metrics["mean_accuracy"] = float(
        np.mean([metrics[f"views{n}/accuracy"] for n in loaders])
    )
    if output is not None and context.is_main:
        dump_json_atomic(
            dict(metrics=metrics, predictions=predictions, data_filter=report), output
        )
    model.train(was_training)
    return metrics
