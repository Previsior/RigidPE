"""Train and evaluate stereo depth estimation on DeMoN."""

from __future__ import annotations
import argparse
import json
import logging
import os
from pathlib import Path
import random
import time
import numpy as np
from omegaconf import OmegaConf
from rigidpe.utils.config import _load_config_tree
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.nn import functional as F
from torch.utils.data import DataLoader, DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from rigidpe.depth.data import (
    DemonDataset,
    Compose,
    RandomColor,
    RandomResize,
    RandomCrop,
    ToTensor,
    Normalize,
)
from rigidpe.depth.losses import depth_loss_func, depth_grad_loss_func, compute_errors
from rigidpe.depth.model import UniMatchDepth

ROOT = Path(__file__).resolve().parents[1]
(MEAN, STD) = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
ERROR_NAMES = ("abs_rel", "sq_rel", "rmse", "rmse_log", "a1", "a2", "a3")
LOG = logging.getLogger("depth")


def resolve_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def load_config(path, overrides=()):
    cfg = _load_config_tree(Path(path).resolve())
    OmegaConf.set_struct(cfg, True)
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    if cfg.model.method not in ("rigidpe", "prope", "rayrope", "none"):
        raise ValueError("model.method must be rigidpe / prope / rayrope / none")
    if cfg.model.rigidpe.representation not in ("low_order", "higher_order"):
        raise ValueError(
            "model.rigidpe.representation must be low_order / higher_order"
        )
    if (
        not 0 < cfg.model.min_depth < cfg.model.max_depth
        or cfg.model.num_depth_candidates < 2
    ):
        raise ValueError("Invalid depth matching range/candidate count")
    if not 0 < cfg.eval.min_depth < cfg.eval.max_depth:
        raise ValueError("Invalid evaluation depth range")
    if cfg.train.stop_after_steps is not None:
        stop = cfg.train.stop_after_steps
        if isinstance(stop, bool) or not isinstance(stop, int) or stop < 1:
            raise ValueError(
                "train.stop_after_steps must be null or a positive integer"
            )
    if cfg.data.num_workers < 0 or cfg.train.lr <= 0 or cfg.train.weight_decay < 0:
        raise ValueError("Invalid worker count, learning rate or weight decay")
    if (
        min(cfg.loss.depth_weight, cfg.loss.depth_grad_weight) < 0
        or max(cfg.loss.depth_weight, cfg.loss.depth_grad_weight) == 0
    ):
        raise ValueError(
            "Loss weights must be nonnegative with at least one positive weight"
        )
    for value in (
        cfg.train.batch_size_per_device,
        cfg.train.num_steps,
        cfg.model.attention_splits,
        cfg.train.log_every_steps,
        cfg.train.save_every_steps,
        cfg.train.save_latest_every_steps,
        cfg.eval.every_steps,
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(
                "Batch size, steps, attention splits and intervals must be positive integers"
            )
    if any((x % (8 * cfg.model.attention_splits) for x in cfg.data.image_size)):
        raise ValueError(
            "Training dimensions must be divisible by 8 * attention_splits"
        )
    if len(cfg.data.image_size) != 2 or min(cfg.data.image_size) < 32:
        raise ValueError("data.image_size must contain two dimensions >= 32")
    if cfg.eval.padding_factor % (8 * cfg.model.attention_splits):
        raise ValueError(
            "eval.padding_factor must be divisible by 8 * attention_splits"
        )
    if not cfg.eval.splits or any(
        (s not in ("rgbd", "sun3d", "scenes11") for s in cfg.eval.splits)
    ):
        raise ValueError("Evaluation splits must be rgbd, sun3d, scenes11")
    if cfg.experiment.name is None:
        suffix = (
            f"_{cfg.model.rigidpe.representation}"
            if cfg.model.method == "rigidpe"
            else ""
        )
        cfg.experiment.name = f"unimatch_{cfg.model.method}{suffix}_demon"
    return cfg


def checkpoint_model_config(model_config):
    """Compare geometry settings, including defaults absent in older checkpoints."""
    config = {
        k: v
        for (k, v) in model_config.items()
        if k not in ("pretrained", "pretrained_path")
    }
    return config


def build_dataset(cfg, split):
    transforms = []
    if split == "train":
        transforms = [
            RandomColor(),
            RandomResize(min_size=cfg.data.image_size),
            RandomCrop(crop_size=cfg.data.image_size),
        ]
    transforms += [ToTensor(), Normalize(mean=MEAN, std=STD)]
    dataset = DemonDataset(
        data_dir=str(resolve_path(cfg.data.root)),
        mode=split,
        transforms=Compose(transforms),
    )
    if not len(dataset):
        raise ValueError(
            f"No DeMoN samples for {split} in {resolve_path(cfg.data.root)}"
        )
    return dataset


def model_arguments(cfg):
    return dict(
        attn_type="swin",
        attn_splits_list=[cfg.model.attention_splits],
        prop_radius_list=[cfg.model.propagation_radius],
        min_depth=1.0 / cfg.model.max_depth,
        max_depth=1.0 / cfg.model.min_depth,
        num_depth_candidates=cfg.model.num_depth_candidates,
        task="depth",
    )


@torch.no_grad()
def evaluate(model, cfg, datasets, device, rank=0, world_size=1):
    """Exact upstream per-image metrics, sharded without padding/duplication."""
    was_training = model.training
    model.eval()
    metrics = {}
    for split, dataset in datasets.items():
        errors = np.zeros(len(ERROR_NAMES), dtype=np.float64)
        valid_samples = 0
        for i in range(rank, len(dataset), world_size):
            sample = dataset[i]
            ref = sample["img_ref"].unsqueeze(0).to(device)
            tgt = sample["img_tgt"].unsqueeze(0).to(device)
            k = sample["intrinsics"].unsqueeze(0).to(device)
            pose = sample["pose"].unsqueeze(0).to(device)
            gt = sample["depth"].to(device)
            mask = (
                (gt > cfg.eval.min_depth)
                & (gt < cfg.eval.max_depth)
                & (sample["valid"].to(device) > 0.5)
            )
            if not mask.any():
                continue
            (h, w) = ref.shape[-2:]
            (pad_h, pad_w) = (
                -h % cfg.eval.padding_factor,
                -w % cfg.eval.padding_factor,
            )
            left = pad_w // 2
            padding = (left, pad_w - left, 0, pad_h)
            (ref, tgt) = (F.pad(x, padding, mode="replicate") for x in (ref, tgt))
            pred = model(ref, tgt, intrinsics=k, pose=pose, **model_arguments(cfg))[
                "flow_preds"
            ][-1]
            pred = pred[0, :h, left : left + w]
            if not torch.isfinite(pred).all():
                raise FloatingPointError(
                    f"Non-finite prediction in {split}, sample {i}"
                )
            errors += np.asarray(
                compute_errors(gt[mask].cpu().numpy(), pred[mask].cpu().numpy())
            )
            valid_samples += 1
        totals = torch.tensor(
            [*errors, valid_samples], dtype=torch.float64, device=device
        )
        if world_size > 1:
            dist.all_reduce(totals)
        values = totals[:-1].cpu().numpy() / len(dataset)
        metrics.update(
            {
                f"{split}/{key}": float(value)
                for (key, value) in zip(ERROR_NAMES, values)
            }
        )
        metrics[f"{split}/samples"] = len(dataset)
        metrics[f"{split}/valid_samples"] = int(totals[-1].item())
    model.train(was_training)
    return metrics


def save_checkpoint(
    path, model, optimizer, scheduler, step, epoch, cfg, batch_in_epoch=0
):
    state = dict(
        model=model.state_dict(),
        optimizer=optimizer.state_dict(),
        scheduler=scheduler.state_dict(),
        step=step,
        epoch=epoch,
        batch_in_epoch=batch_in_epoch,
        config=OmegaConf.to_container(cfg, resolve=True),
    )
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def record(writer, output, group, step, values):
    writer.add_scalar(f"{group}/step", step, step)
    for key, value in values.items():
        writer.add_scalar(f"{group}/{key}", value, step)
    writer.flush()
    with (output / "metrics.jsonl").open("a") as stream:
        stream.write(json.dumps(dict(step=step, group=group, **values)) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/depth/rigidpe_depth_demon.yaml")
    parser.add_argument("--set", nargs="*", default=[])
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--eval", action="store_true", help="Evaluate all configured test splits"
    )
    parser.add_argument("--checkpoint", type=Path, help="Model checkpoint for --eval")
    args = parser.parse_args()
    cfg = load_config(resolve_path(args.config), args.set)
    if args.eval and (not args.checkpoint):
        parser.error("--eval requires --checkpoint")
    if args.resume and args.checkpoint:
        parser.error("Choose --resume or --checkpoint")
    if args.checkpoint and (not args.eval):
        parser.error(
            "--checkpoint requires --eval; training continuation uses --resume"
        )
    (rank, world_size) = (
        int(os.environ.get("RANK", 0)),
        int(os.environ.get("WORLD_SIZE", 1)),
    )
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = (
        torch.device("cuda", local_rank)
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if world_size > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    output = resolve_path(cfg.experiment.output_root) / cfg.experiment.name
    writer = None
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        (output / "checkpoints").mkdir(exist_ok=True)
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(message)s",
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler(output / "console.log"),
            ],
        )
        writer = SummaryWriter(str(output / "tensorboard"))
        if not args.eval:
            if not args.resume and (output / "config.yaml").exists():
                raise FileExistsError(
                    f"{output} already contains a run; use --resume or a new experiment.name"
                )
            OmegaConf.save(
                cfg, output / ("resume_config.yaml" if args.resume else "config.yaml")
            )
        LOG.info(
            "Method=%s, batch=%d x %d, FP32, no activation checkpointing",
            cfg.model.method,
            world_size,
            cfg.train.batch_size_per_device,
        )
    random.seed(cfg.train.seed + rank)
    np.random.seed(cfg.train.seed + rank)
    torch.manual_seed(cfg.train.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.train.seed)
        torch.backends.cudnn.benchmark = True
    model = UniMatchDepth(cfg.model.method, cfg.model.rigidpe.representation)
    checkpoint = None
    if args.resume or args.checkpoint:
        checkpoint = torch.load(
            args.resume or args.checkpoint, map_location="cpu", weights_only=False
        )
        saved = checkpoint.get("config", {}).get("model")
        if saved is not None:
            current = OmegaConf.to_container(cfg.model, resolve=True)
            if checkpoint_model_config(saved) != checkpoint_model_config(current):
                raise ValueError(
                    "Checkpoint model/geometry configuration differs from the requested configuration"
                )
        model.load_state_dict(checkpoint["model"], strict=True)
    elif cfg.model.pretrained:
        path = resolve_path(cfg.model.pretrained_path)
        if not path.is_file():
            raise FileNotFoundError(f"Missing GMFlow initialization: {path}")
        model.load_pretrained(path)
        LOG.info("Loaded GMFlow initialization: %s", path)
    model.to(device)
    eval_sets = {s: build_dataset(cfg, s + "_test") for s in cfg.eval.splits}
    if args.eval:
        metrics = evaluate(model, cfg, eval_sets, device, rank, world_size)
        if rank == 0:
            record(writer, output, "eval", checkpoint.get("step", 0), metrics)
            LOG.info("Evaluation: %s", json.dumps(metrics))
        if writer:
            writer.close()
        if world_size > 1:
            dist.destroy_process_group()
        return
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        cfg.train.lr,
        cfg.train.num_steps + 10,
        pct_start=0.05,
        cycle_momentum=False,
        anneal_strategy="cos",
    )
    (step, epoch, skip_batches) = (0, 0, 0)
    if args.resume:
        if checkpoint["config"]["train"]["num_steps"] != cfg.train.num_steps:
            raise ValueError(
                "Resume must retain train.num_steps to preserve the OneCycleLR schedule"
            )
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        (step, epoch) = (checkpoint["step"], checkpoint["epoch"])
        skip_batches = checkpoint.get("batch_in_epoch", 0)
        LOG.info("Resume step=%d, epoch=%d", step, epoch)
    wrapped = (
        DistributedDataParallel(
            model, device_ids=[local_rank] if device.type == "cuda" else None
        )
        if world_size > 1
        else model
    )
    dataset = build_dataset(cfg, "train")
    sampler = (
        DistributedSampler(dataset, num_replicas=world_size, rank=rank)
        if world_size > 1
        else None
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg.train.batch_size_per_device,
        shuffle=sampler is None,
        sampler=sampler,
        drop_last=True,
        num_workers=cfg.data.num_workers,
        pin_memory=device.type == "cuda",
    )
    if not len(loader):
        raise ValueError("Training set is smaller than one batch")
    LOG.info(
        "Training pairs=%d, test pairs=%s",
        len(dataset),
        {s: len(ds) for (s, ds) in eval_sets.items()},
    )
    limit = cfg.train.num_steps
    if cfg.train.stop_after_steps is not None:
        limit = min(limit, int(cfg.train.stop_after_steps))
    running = np.zeros(4)
    interval_start = time.perf_counter()
    while step < limit:
        wrapped.train()
        if sampler is not None:
            sampler.set_epoch(epoch)
        steps_before_epoch = step
        for batch_index, sample in enumerate(loader):
            if batch_index < skip_batches:
                continue
            sample = {k: v.to(device, non_blocking=True) for (k, v) in sample.items()}
            gt = sample["depth"]
            valid = (
                (gt >= cfg.model.min_depth)
                & (gt <= cfg.model.max_depth)
                & (gt == gt)
                & (sample["valid"] > 0.5)
            )
            optimizer.zero_grad(set_to_none=True)
            predictions = wrapped(
                sample["img_ref"],
                sample["img_tgt"],
                intrinsics=sample["intrinsics"],
                pose=sample["pose"],
                **model_arguments(cfg),
            )["flow_preds"]
            dl = depth_loss_func(predictions, gt, valid, gamma=cfg.loss.gamma)
            gl = depth_grad_loss_func(predictions, gt, valid, gamma=cfg.loss.gamma)
            loss = cfg.loss.depth_weight * dl + cfg.loss.depth_grad_weight * gl
            usable = torch.tensor(
                int(isinstance(loss, torch.Tensor) and bool(torch.isfinite(loss))),
                device=device,
            )
            if world_size > 1:
                dist.all_reduce(usable, op=dist.ReduceOp.MIN)
            if not usable.item():
                torch.nan_to_num(predictions[-1]).mul(0).sum().backward()
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            optimizer.step()
            scheduler.step()
            step += 1
            running += [float(dl), float(gl), loss.item(), 1]
            if step % cfg.train.log_every_steps == 0 or step == limit:
                statistics = torch.tensor(running, dtype=torch.float64, device=device)
                if world_size > 1:
                    dist.all_reduce(statistics)
                values = statistics.cpu().numpy()
                logs = dict(
                    zip(
                        ("loss_depth", "loss_depth_grad", "loss"),
                        values[:3] / values[3],
                    )
                )
                logs.update(
                    lr=scheduler.get_last_lr()[0],
                    step_time=(time.perf_counter() - interval_start) / running[3],
                )
                if rank == 0:
                    record(writer, output, "train", step, logs)
                    LOG.info(
                        "Step %d/%d: %s", step, cfg.train.num_steps, json.dumps(logs)
                    )
                running[:] = 0
                interval_start = time.perf_counter()
            if rank == 0:
                if step % cfg.train.save_every_steps == 0 or step == limit:
                    save_checkpoint(
                        output / "checkpoints" / f"step_{step:06d}.pth",
                        model,
                        optimizer,
                        scheduler,
                        step,
                        epoch,
                        cfg,
                        batch_index + 1,
                    )
                if step % cfg.train.save_latest_every_steps == 0 or step == limit:
                    save_checkpoint(
                        output / "checkpoints" / "latest.pth",
                        model,
                        optimizer,
                        scheduler,
                        step,
                        epoch,
                        cfg,
                        batch_index + 1,
                    )
            if step % cfg.eval.every_steps == 0 or step == cfg.train.num_steps:
                metrics = evaluate(model, cfg, eval_sets, device, rank, world_size)
                if rank == 0:
                    record(writer, output, "eval", step, metrics)
                    LOG.info(
                        "Full evaluation at step %d: %s", step, json.dumps(metrics)
                    )
                interval_start = time.perf_counter()
            if step >= limit:
                break
        if step == steps_before_epoch and (not skip_batches):
            raise RuntimeError("No valid training updates during an entire epoch")
        skip_batches = 0
        epoch += 1
    if writer:
        writer.close()
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
