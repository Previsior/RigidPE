"""Train or evaluate spatial cognition with Plucker/RigidPE/PRoPE/URoPE/RayRoPE."""

from __future__ import annotations
import argparse
import json
import logging
import os
import shutil
import time
from omegaconf import OmegaConf
import torch
import torch.distributed as dist
from torch.distributed.elastic.multiprocessing.errors import record as record_errors
from torch.nn.parallel import DistributedDataParallel
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter
from rigidpe.spatial.config import (
    load_config,
    protocol_config,
    scene_scale_filter_settings,
)
from rigidpe.spatial.data import load_manifest, training_loader
from rigidpe.spatial.evaluation import (
    autocast,
    evaluate,
    evaluation_loaders,
    model_inputs,
)
from rigidpe.spatial.model import SpatialCognitionModel
from rigidpe.data.re10k import _mixed_seed
from rigidpe.utils.checkpoint import (
    capture_rng_state,
    restore_rng_state,
    optimizer_to_device,
)
from rigidpe.utils.config import resolve_path
from rigidpe.utils.distributed import (
    barrier,
    cleanup_distributed,
    gather_objects,
    initialize_distributed,
    seed_everything,
)
from rigidpe.utils.optimizer import split_weight_decay_parameters
from rigidpe.utils.schedule import learning_rate_at_step, set_learning_rate

LOG = logging.getLogger("spatial")


def broadcast(value, context):
    objects = [value if context.is_main else None]
    if dist.is_initialized():
        dist.broadcast_object_list(objects, src=0)
    return objects[0]


def validate_checkpoint(payload, cfg, manifest, context, *, resume):
    if payload["manifest_fingerprint"] != manifest["fingerprint"]:
        raise ValueError("Checkpoint and requested data manifests differ")
    saved = OmegaConf.create(payload["config"])

    def semantic_model(config):
        return {
            k: v
            for (k, v) in OmegaConf.to_container(config.model, resolve=True).items()
            if k not in ("attention_backend", "activation_checkpointing")
        }

    if (
        semantic_model(saved) != semantic_model(cfg)
        or protocol_config(saved) != protocol_config(cfg)
        or saved.data.normalize_mean != cfg.data.normalize_mean
        or (saved.data.normalize_std != cfg.data.normalize_std)
    ):
        raise ValueError(
            "Checkpoint model or data protocol differs from requested configuration"
        )
    if resume:
        if scene_scale_filter_settings(saved) != scene_scale_filter_settings(cfg):
            raise ValueError(
                "Resume must preserve the training scene-scale filter; start a fresh training run"
            )

        def train_settings(config):
            return {
                k: v
                for (k, v) in OmegaConf.to_container(config.train, resolve=True).items()
                if k
                not in (
                    "stop_after_steps",
                    "log_every_steps",
                    "save_every_steps",
                    "batch_size_per_device",
                )
            }

        if (
            train_settings(saved) != train_settings(cfg)
            or saved.experiment.seed != cfg.experiment.seed
        ):
            raise ValueError(
                "Resume must preserve training schedule, optimizer settings and seed"
            )
        old_batch = int(saved.train.batch_size_per_device) * int(payload["world_size"])
        new_batch = int(cfg.train.batch_size_per_device) * context.world_size
        if old_batch != new_batch:
            raise ValueError(
                f"Resume must preserve global batch size: checkpoint={old_batch}, requested={new_batch}"
            )


def restore_training_rng(payload, cfg, context):
    if int(payload["world_size"]) == context.world_size:
        restore_rng_state(payload["rng_states"][context.rank])
    else:
        seed_everything(
            _mixed_seed(cfg.experiment.seed, payload["step"], 90457704320325),
            rank=context.rank,
        )


def save_checkpoint(
    output,
    model,
    optimizer,
    cfg,
    manifest,
    context,
    step,
    best_score,
    best_step,
    *,
    is_best=False,
    sampling_world_size=None,
):
    states = gather_objects(capture_rng_state())
    if context.is_main:
        directory = output / "checkpoints"
        directory.mkdir(parents=True, exist_ok=True)
        (temporary, latest) = (directory / ".latest.tmp", directory / "latest.pt")
        torch.save(
            dict(
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                step=step,
                best_score=best_score,
                best_step=best_step,
                rng_states=states,
                world_size=context.world_size,
                manifest_fingerprint=manifest["fingerprint"],
                sampling_world_size=context.world_size
                if sampling_world_size is None
                else sampling_world_size,
                config=OmegaConf.to_container(cfg, resolve=True),
            ),
            temporary,
        )
        os.replace(temporary, latest)
        if is_best:
            best_tmp = directory / ".best.tmp"
            if best_tmp.exists():
                best_tmp.unlink()
            try:
                os.link(latest, best_tmp)
            except OSError:
                shutil.copyfile(latest, best_tmp)
            os.replace(best_tmp, directory / "best.pt")
        LOG.info(
            "Saved step=%d, best validation accuracy=%.5f at step=%d",
            step,
            best_score,
            best_step,
        )
    barrier()


def record(writer, output, group, step, values):
    for key, value in values.items():
        writer.add_scalar(f"{group}/{key}", value, step)
    writer.flush()
    with (output / "metrics.jsonl").open("a") as stream:
        stream.write(json.dumps(dict(step=step, group=group, **values)) + "\n")
    LOG.info("%s step=%d: %s", group, step, json.dumps(values))


def require_finite(value, device, message):
    valid = torch.isfinite(value).all().to(device=device, dtype=torch.int32)
    if dist.is_initialized():
        dist.all_reduce(valid, op=dist.ReduceOp.MIN)
    if not valid.item():
        raise FloatingPointError(message)


def run(args, cfg, context):
    manifest = load_manifest(cfg)
    output = resolve_path(cfg.experiment.output_root) / cfg.experiment.name
    latest = output / "checkpoints" / "latest.pt"
    resume_path = None
    if not args.eval:
        if args.resume == "auto":
            resume_path = latest if latest.is_file() else None
        elif args.resume != "none":
            resume_path = resolve_path(args.resume, must_exist=True)
    checkpoint_path = (
        resolve_path(args.checkpoint, must_exist=True) if args.eval else resume_path
    )
    payload = (
        torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if checkpoint_path
        else None
    )
    if payload is not None:
        validate_checkpoint(payload, cfg, manifest, context, resume=not args.eval)
    error = None
    if context.is_main:
        try:
            if (
                not args.eval
                and resume_path is None
                and (output / "config.yaml").exists()
            ):
                raise FileExistsError(
                    f"{output} already has a config but no resume checkpoint; use a new experiment.name"
                )
            output.mkdir(parents=True, exist_ok=True)
            (output / "eval").mkdir(exist_ok=True)
            if not args.eval:
                OmegaConf.save(
                    cfg,
                    output / ("resume_config.yaml" if resume_path else "config.yaml"),
                )
                if resume_path and (not (output / "checkpoints" / "best.pt").exists()):
                    source_best = resume_path.parent / "best.pt"
                    if source_best.is_file():
                        (output / "checkpoints").mkdir(exist_ok=True)
                        shutil.copyfile(source_best, output / "checkpoints" / "best.pt")
        except Exception as exception:
            error = str(exception)
    error = broadcast(error, context)
    if error:
        raise RuntimeError(error)
    logfile = "console.log" if context.is_main else f"console_rank{context.rank}.log"
    logging.basicConfig(
        level=logging.INFO,
        format=f"%(asctime)s [rank{context.rank}] %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(output / logfile)],
        force=True,
    )
    LOG.setLevel(logging.DEBUG if args.debug else logging.INFO)
    LOG.info(
        "pid=%d device=%s CUDA_VISIBLE_DEVICES=%s",
        os.getpid(),
        context.device,
        os.environ.get("CUDA_VISIBLE_DEVICES", "<unset: all GPUs visible>"),
    )
    barrier()
    writer = SummaryWriter(str(output / "tensorboard")) if context.is_main else None
    try:
        seed_everything(cfg.experiment.seed)
        if context.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = bool(cfg.train.allow_tf32)
            torch.backends.cudnn.allow_tf32 = bool(cfg.train.allow_tf32)
        model = SpatialCognitionModel(
            cfg.model, cfg.data.normalize_mean, cfg.data.normalize_std
        ).to(context.device)
        if payload is not None:
            model.load_state_dict(payload["model"], strict=True)
        if context.is_main:
            LOG.info(
                "Method=%s, parameters=%d, global batch=%d (%d x %d), checkpointing=%s, scenes=%s",
                cfg.model.method,
                sum((p.numel() for p in model.parameters())),
                cfg.train.batch_size_per_device * context.world_size,
                context.world_size,
                cfg.train.batch_size_per_device,
                cfg.model.activation_checkpointing,
                {s: len(rows) for (s, rows) in manifest["records"].items()},
            )
        if args.eval:
            loaders = evaluation_loaders(
                cfg,
                manifest,
                args.subset,
                context,
                report_path=output / "eval" / f"{args.subset}_data_filter.json",
            )
            metrics = evaluate(
                model,
                cfg,
                loaders,
                context,
                output=output
                / "eval"
                / f"{args.subset}_step_{payload['step']:07d}.json",
            )
            if context.is_main:
                record(writer, output, args.subset, payload["step"], metrics)
            return
        (decay, no_decay) = split_weight_decay_parameters(
            model, additional_no_decay_names=("patch_position",)
        )
        optimizer = torch.optim.AdamW(
            [
                dict(params=decay, weight_decay=cfg.train.optimizer.weight_decay),
                dict(params=no_decay, weight_decay=0.0),
            ],
            lr=cfg.train.learning_rate.peak,
            betas=(cfg.train.optimizer.beta1, cfg.train.optimizer.beta2),
            eps=cfg.train.optimizer.eps,
            fused=context.device.type == "cuda",
        )
        (step, best_score, best_step) = (0, -1.0, 0)
        if payload is not None:
            optimizer.load_state_dict(payload["optimizer"])
            optimizer_to_device(optimizer, context.device)
            (step, best_score, best_step) = (
                payload["step"],
                payload["best_score"],
                payload["best_step"],
            )
        wrapped = (
            DistributedDataParallel(
                model,
                device_ids=[context.local_rank]
                if context.device.type == "cuda"
                else None,
                broadcast_buffers=False,
            )
            if context.world_size > 1
            else model
        )
        if payload is not None:
            restore_training_rng(payload, cfg, context)
            sampling_world_size = int(
                payload.get("sampling_world_size", payload["world_size"])
            )
            if context.is_main and int(payload["world_size"]) != context.world_size:
                LOG.info(
                    "Resuming step=%d with %d -> %d ranks, global batch=%d; retaining sampling world size=%d",
                    step,
                    payload["world_size"],
                    context.world_size,
                    cfg.train.batch_size_per_device * context.world_size,
                    sampling_world_size,
                )
        else:
            sampling_world_size = context.world_size
        del payload
        limit = cfg.train.stop_after_steps or cfg.train.total_steps
        if limit < step:
            raise ValueError("stop_after_steps precedes the resumed checkpoint")
        loader = training_loader(
            cfg, manifest, context, step, sampling_world_size=sampling_world_size
        )
        val_loaders = evaluation_loaders(
            cfg,
            manifest,
            "validation",
            context,
            report_path=output / "eval" / "validation_data_filter.json",
        )
        running = torch.zeros(6, dtype=torch.float64, device=context.device)
        (data_wait_total, data_wait_max, interval_steps) = (0.0, 0.0, 0)
        interval_start = time.perf_counter()
        LOG.info(
            "Starting training at step=%d; loader workers=%d, start_method=%s, prefetch=%d, timeout=%ss",
            step,
            loader.num_workers,
            "spawn" if loader.num_workers else "in-process",
            cfg.data.loader.prefetch_factor,
            cfg.data.loader.timeout_seconds if loader.num_workers else 0,
        )
        LOG.info("Training scene-scale filter: %s", scene_scale_filter_settings(cfg))
        batches = iter(loader) if step < limit else None
        while step < limit:
            LOG.debug("step=%d: waiting for batch", step + 1)
            data_start = time.perf_counter()
            try:
                batch = next(batches)
            except Exception as exception:
                raise RuntimeError(
                    f"Rank {context.rank}: reading training batch for step {step + 1} failed"
                ) from exception
            data_wait = time.perf_counter() - data_start
            data_wait_total += data_wait
            data_wait_max = max(data_wait_max, data_wait)
            interval_steps += 1
            LOG.debug(
                "step=%d: batch ready, views=%d, data_wait=%.3fs; entering forward",
                step + 1,
                batch["images"].shape[1],
                data_wait,
            )
            for sample_id, errors in zip(
                batch["sample_id"], batch["sample_retry_errors"]
            ):
                if errors:
                    LOG.warning(
                        "step=%d: resampled %s after data errors: %s",
                        step + 1,
                        sample_id,
                        errors,
                    )
            wrapped.train()
            lr = learning_rate_at_step(step, cfg.train)
            set_learning_rate(optimizer, lr)
            optimizer.zero_grad(set_to_none=True)
            labels = batch["label"].to(context.device, non_blocking=True)
            with autocast(cfg, context.device):
                logits = wrapped(**model_inputs(batch, context.device))
                loss = F.cross_entropy(logits, labels)
            LOG.debug(
                "step=%d: forward returned; entering loss finite all_reduce", step + 1
            )
            require_finite(loss, context.device, "Non-finite spatial training loss")
            LOG.debug("step=%d: loss finite; entering backward", step + 1)
            loss.backward()
            LOG.debug("step=%d: backward returned; entering gradient check", step + 1)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg.train.gradient_clip_norm
            )
            require_finite(
                grad_norm,
                context.device,
                f"Non-finite spatial gradients at step {step + 1}",
            )
            optimizer.step()
            step += 1
            LOG.debug("step=%d: optimizer returned", step)
            (size, views) = logits.shape
            running += torch.stack(
                (
                    loss.detach().double() * size,
                    logits.detach().argmax(-1).eq(labels).sum().double(),
                    grad_norm.detach().double(),
                    running.new_tensor(size),
                    running.new_tensor(1),
                    running.new_tensor(views),
                )
            )
            if step % cfg.train.log_every_steps == 0 or step == limit:
                statistics = running.clone()
                wait_statistics = torch.tensor(
                    [data_wait_total / interval_steps, data_wait_max],
                    dtype=torch.float64,
                    device=context.device,
                )
                if dist.is_initialized():
                    dist.all_reduce(statistics)
                    dist.all_reduce(wait_statistics, op=dist.ReduceOp.MAX)
                values = statistics.cpu().tolist()
                wait_values = wait_statistics.cpu().tolist()
                logs = dict(
                    loss=values[0] / values[3],
                    accuracy=values[1] / values[3],
                    gradient_norm=values[2] / values[4],
                    mean_views=values[5] / values[4],
                    lr=lr,
                    step_time=(time.perf_counter() - interval_start)
                    / (values[4] / context.world_size),
                    data_wait_time=wait_values[0],
                    data_wait_max=wait_values[1],
                    global_batch=size * context.world_size,
                )
                if context.device.type == "cuda":
                    logs["max_memory_gib"] = torch.cuda.max_memory_allocated() / 2**30
                if context.is_main:
                    record(writer, output, "train", step, logs)
                running.zero_()
                (data_wait_total, data_wait_max, interval_steps) = (0.0, 0.0, 0)
                interval_start = time.perf_counter()
            improved = False
            validate = (
                step % cfg.evaluation.interval_steps == 0
                or step == cfg.train.total_steps
            )
            if validate:
                eval_start = time.perf_counter()
                metrics = evaluate(
                    model,
                    cfg,
                    val_loaders,
                    context,
                    output=output / "eval" / f"validation_step_{step:07d}.json",
                )
                improved = metrics["mean_accuracy"] > best_score
                if improved:
                    (best_score, best_step) = (metrics["mean_accuracy"], step)
                if context.is_main:
                    record(writer, output, "validation", step, metrics)
                interval_start += time.perf_counter() - eval_start
            if validate or step % cfg.train.save_every_steps == 0 or step == limit:
                save_start = time.perf_counter()
                save_checkpoint(
                    output,
                    model,
                    optimizer,
                    cfg,
                    manifest,
                    context,
                    step,
                    best_score,
                    best_step,
                    is_best=improved,
                    sampling_world_size=sampling_world_size,
                )
                interval_start += time.perf_counter() - save_start
        if step == cfg.train.total_steps and cfg.evaluation.test_at_end:
            best_path = output / "checkpoints" / "best.pt"
            selected = torch.load(best_path, map_location="cpu", weights_only=False)
            model.load_state_dict(selected["model"], strict=True)
            selected_step = selected["step"]
            del selected
            test_loaders = evaluation_loaders(
                cfg,
                manifest,
                "test",
                context,
                report_path=output / "eval" / "test_data_filter.json",
            )
            metrics = evaluate(
                model,
                cfg,
                test_loaders,
                context,
                output=output / "eval" / f"test_best_step_{selected_step:07d}.json",
            )
            if context.is_main:
                record(writer, output, "test", selected_step, metrics)
    finally:
        if writer is not None:
            writer.close()


@record_errors
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="configs/spatial/rigidpe_spatial_dl3dv.yaml"
    )
    parser.add_argument("--set", nargs="*", default=[])
    parser.add_argument(
        "--resume", default="auto", help="auto / none / checkpoint path"
    )
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--checkpoint")
    parser.add_argument("--subset", choices=("validation", "test"), default="test")
    parser.add_argument(
        "--debug", action="store_true", help="Log every training stage on each rank"
    )
    args = parser.parse_args()
    if args.eval != bool(args.checkpoint):
        parser.error("--eval and --checkpoint must be supplied together")
    cfg = load_config(args.config, args.set)
    context = initialize_distributed()
    try:
        run(args, cfg, context)
    except BaseException:
        LOG.exception("Spatial task failed on rank %d", context.rank)
        raise
    else:
        cleanup_distributed()


if __name__ == "__main__":
    main()
