from __future__ import annotations
import argparse
import math
import os
import time
import traceback
from itertools import islice
from pathlib import Path
from typing import Any, TextIO
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel
from torch.optim import AdamW
from torch.utils.tensorboard import SummaryWriter
from rigidpe.data.rec import (
    ReconstructionEpochBatchSampler,
    build_rayzer_benchmark_loader,
    build_reconstruction_training_loader,
)
from rigidpe.evaluate_c import amp_context, move_batch
from rigidpe.evaluate_rec import run_reconstruction_evaluation
from rigidpe.models import ReconstructionLoss, build_reconstruction_model
from rigidpe.models.rec import reconstruction_camera_inputs
from rigidpe.train_c import (
    configure_math,
    has_existing_training_outputs,
    install_console_tee,
    make_run_directory,
    uninstall_console_tee,
)
from rigidpe.utils.checkpoint import (
    load_checkpoint,
    resolve_resume_checkpoint,
    save_checkpoints,
    save_latest_checkpoint,
    unwrap_model,
)
from rigidpe.utils.config import (
    canonical_focal_values,
    load_reconstruction_config,
    reconstruction_stop_step,
    resolve_path,
    save_resolved_config,
)
from rigidpe.utils.distributed import (
    DistributedContext,
    cleanup_distributed,
    gather_objects,
    initialize_distributed,
    reduce_max,
    reduce_scalar_dict,
    seed_everything,
)
from rigidpe.utils.metrics import ReconstructionMetrics
from rigidpe.utils.schedule import frame_distance_range_at_step


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the complete camera/encoder/decoder reconstruction model"
    )
    parser.add_argument("--config", default="configs/nvs/rigidpe_do_rec_dl3dv.yaml")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    return parser.parse_args()


def _learning_rate(
    step: int, total: int, warmup: int, peak: float, final: float
) -> float:
    if warmup > 0 and step < warmup:
        return peak * (step + 1) / warmup
    decay_steps = max(total - warmup - 1, 1)
    progress = min(max((step - warmup) / decay_steps, 0.0), 1.0)
    return final + (peak - final) * 0.5 * (1.0 + math.cos(math.pi * progress))


def _hf_learning_rate(
    step: int, total: int, warmup: int, peak: float, final: float
) -> float:
    """Open-Rayzer's transformers cosine scheduler, including its zero-LR first step."""
    if step < warmup:
        return peak * step / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return final + (peak - final) * max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))


def set_group_learning_rates(optimizer: AdamW, config, step: int) -> dict[str, float]:
    schedule = config.train.learning_rate
    learning_rate = (
        _hf_learning_rate
        if str(schedule.schedule) == "hf_warmup_cosine"
        else _learning_rate
    )
    values = {
        "encoder_pretrained": learning_rate(
            step,
            int(config.train.total_steps),
            int(schedule.warmup_steps),
            float(schedule.encoder_pretrained_peak),
            float(schedule.encoder_pretrained_final),
        ),
        "new": learning_rate(
            step,
            int(config.train.total_steps),
            int(schedule.warmup_steps),
            float(schedule.new_peak),
            float(schedule.new_final),
        ),
    }
    for group in optimizer.param_groups:
        group["lr"] = values[str(group["lr_group"])]
    return values


def _verify_shared_counts(
    batch: dict[str, Any], context: DistributedContext
) -> tuple[int, int, int]:
    keys = ("num_source_views", "num_target_views", "num_union_views")
    counts = tuple((int(batch[key].reshape(-1)[0]) for key in keys))
    for key, expected in zip(keys, counts):
        if not torch.all(batch[key] == expected):
            raise RuntimeError(f"Local batch has mixed {key}: {batch[key].tolist()}")
    across_ranks = gather_objects(counts)
    if any((tuple(value) != counts for value in across_ranks)):
        raise RuntimeError(f"DDP ranks sampled different (Ns,Nt,Nu): {across_ranks}")
    return counts


def _latent_scene_scale(center: torch.Tensor) -> torch.Tensor:
    centered = center.float() - center.float().mean(dim=1, keepdim=True)
    return torch.sqrt(2.0 * centered.square().sum(dim=-1).mean())


def _loss_scalars(losses: dict[str, torch.Tensor]) -> dict[str, float]:
    return {key: float(value.detach()) for (key, value) in losses.items()}


def _skip_optimizer_step_for_large_gradient(
    grad_norm: float, *, completed_step: int, config
) -> bool:
    return (
        config.train.gradient_skip_norm is not None
        and completed_step > int(config.train.gradient_skip_warmup_steps)
        and (grad_norm > float(config.train.gradient_skip_norm))
    )


def _training_reconstruction_targets(
    batch: dict[str, Any], mode: str
) -> tuple[torch.Tensor, dict[str, Any]]:
    mode = str(mode).lower()
    if mode == "target":
        return (batch["target_indices"], batch)
    if mode == "union":
        (batch_size, num_union_views) = batch["images"].shape[:2]
        decode_indices = (
            torch.arange(
                num_union_views,
                device=batch["source_indices"].device,
                dtype=batch["source_indices"].dtype,
            )
            .unsqueeze(0)
            .expand(batch_size, -1)
        )
        loss_target = dict(batch)
        loss_target["target_images"] = batch["images"]
        return (decode_indices, loss_target)
    raise ValueError(f"Unknown train.reconstruction_views: {mode!r}")


def _run_rayzer_benchmark_pair(
    *,
    model,
    loss_function,
    metric_function,
    loaders,
    config,
    context,
    step,
    run_directory,
    writer,
) -> float | None:
    results = {}
    for split in ("even", "random"):
        results[split] = run_reconstruction_evaluation(
            model=model,
            loss_function=loss_function,
            metric_function=metric_function,
            loader=loaders[split],
            config=config,
            context=context,
            step=step,
            subset=split,
            run_directory=run_directory,
            writer=writer,
        )
    if not context.is_main:
        return None
    mean_loss = sum(
        (float(results[split]["loss_reconstruction"]) for split in results)
    ) / len(results)
    if writer is not None:
        writer.add_scalar("test_mean/loss_reconstruction", mean_loss, step)
        writer.flush()
    print(f"[test:mean] step={step} loss_reconstruction={mean_loss:.6g}", flush=True)
    return mean_loss


def _run_selection_evaluation(
    *,
    model,
    loss_function,
    metric_function,
    rayzer_loaders,
    config,
    context,
    step,
    run_directory,
    writer,
) -> float | None:
    assert rayzer_loaders is not None
    return _run_rayzer_benchmark_pair(
        model=model,
        loss_function=loss_function,
        metric_function=metric_function,
        loaders=rayzer_loaders,
        config=config,
        context=context,
        step=step,
        run_directory=run_directory,
        writer=writer,
    )


def _save_selection_checkpoint(
    *, selection_loss, run_directory, step, model, optimizer, config, context
) -> None:
    save_checkpoints(
        run_directory=run_directory,
        step=step,
        evaluation_subset="rayzer",
        test_loss=selection_loss,
        model=model,
        optimizer=optimizer,
        config=config,
        context=context,
        selection_name="mean_even_random_reconstruction_loss_all",
        filename_label="mean_even_random_rec_loss_all",
        best_link_name="best_rec.pt",
    )


def main() -> None:
    args = parse_args()
    config = load_reconstruction_config(args.config, args.set)
    stop_step = reconstruction_stop_step(config.train)
    context = initialize_distributed()
    writer: SummaryWriter | None = None
    console_state: tuple[TextIO, TextIO, TextIO, Path] | None = None
    try:
        seed_everything(int(config.experiment.seed), context.rank)
        configure_math(config, context.device)
        run_directory = make_run_directory(config, context)
        if context.is_main:
            resume_path = resolve_resume_checkpoint(config, run_directory)
            state: list[object] = [
                str(resume_path) if resume_path is not None else None,
                has_existing_training_outputs(run_directory),
            ]
        else:
            state = [None, None]
        if dist.is_initialized():
            dist.broadcast_object_list(state, src=0)
        resume_path = Path(str(state[0])) if state[0] is not None else None
        if (
            resume_path is None
            and bool(state[1])
            and (not bool(config.experiment.unique_suffix))
            and (not bool(config.experiment.allow_existing_without_resume))
        ):
            raise RuntimeError(
                f"Refusing to start a fresh run inside non-empty {run_directory}. Use checkpoint.resume=auto/path, choose a new experiment.name, or explicitly allow reuse."
            )
        console_state = install_console_tee(run_directory, context)
        if context.is_main:
            print(
                f"per-rank console logs: {run_directory / 'logs' / 'console_rankXX.txt'}",
                flush=True,
            )
        model_config = OmegaConf.create(
            OmegaConf.to_container(config.model, resolve=True)
        )
        if resume_path is not None or (
            context.world_size > 1 and (not context.is_main)
        ):
            model_config.camera_estimator.pretrained = False
            if (
                str(
                    model_config.get("reconstruction_architecture", "encoder_decoder")
                ).lower()
                == "decoder_only"
            ):
                model_config.decoder.pretrained = False
            else:
                model_config.encoder.pretrained = False
        focal = canonical_focal_values(config)
        model = build_reconstruction_model(model_config, focal).to(context.device)
        weight_decay = float(config.train.optimizer.weight_decay)
        optimizer = AdamW(
            model.optimizer_parameter_groups(weight_decay),
            lr=float(config.train.learning_rate.new_peak),
            betas=(
                float(config.train.optimizer.beta1),
                float(config.train.optimizer.beta2),
            ),
            eps=float(config.train.optimizer.eps),
            weight_decay=0.0,
            fused=True
            if context.device.type == "cuda"
            and config.train.optimizer.get("fused", False)
            else None,
        )
        completed_steps = 0
        if resume_path is not None:
            completed_steps = load_checkpoint(
                resume_path, model, optimizer, context, config=config
            )
            if context.is_main:
                print(
                    f"resumed {resume_path} at completed step {completed_steps}",
                    flush=True,
                )
        if completed_steps > int(config.train.total_steps):
            raise RuntimeError("Checkpoint step exceeds configured total_steps")
        if completed_steps > stop_step:
            raise RuntimeError(
                f"Checkpoint step {completed_steps} exceeds stop_after_steps={stop_step}"
            )
        if context.is_main:
            save_resolved_config(config, run_directory / "config.yaml")
        if context.is_main and stop_step < int(config.train.total_steps):
            print(
                f"Stopping after step {stop_step}; LR schedule still uses {config.train.total_steps} steps",
                flush=True,
            )
        set_group_learning_rates(optimizer, config, completed_steps)
        total_parameters = sum((parameter.numel() for parameter in model.parameters()))
        trainable_parameters = sum(
            (
                parameter.numel()
                for parameter in model.parameters()
                if parameter.requires_grad
            )
        )
        if context.is_main:
            print(
                f"device={context.device}, world_size={context.world_size}, parameters={total_parameters:,}, trainable={trainable_parameters:,}, f0={list(focal)}px, camera={('gt_fixed_units' if model.use_gt_camera else 'estimated')}",
                flush=True,
            )
            for group in optimizer.param_groups:
                parameter_count = sum(
                    (parameter.numel() for parameter in group["params"])
                )
                print(
                    f"optimizer group={group['group_name']} parameters={parameter_count:,} lr={group['lr']:.6g} weight_decay={group['weight_decay']:.6g} betas={group['betas']} eps={group['eps']:.3g}",
                    flush=True,
                )
        if context.world_size > 1:
            model = DistributedDataParallel(
                model,
                device_ids=[context.local_rank]
                if context.device.type == "cuda"
                else None,
                output_device=context.local_rank
                if context.device.type == "cuda"
                else None,
                broadcast_buffers=False,
                find_unused_parameters=False,
                gradient_as_bucket_view=True,
            )
        weights_path = resolve_path(
            config.loss.perceptual.weights_path, must_exist=True
        )
        loss_function = ReconstructionLoss(config.loss, weights_path).to(context.device)
        metric_config = OmegaConf.create(
            OmegaConf.to_container(config.evaluation.metrics, resolve=True)
        )
        metric_config.torch_cache = str(resolve_path(metric_config.torch_cache))
        os.environ["TORCH_HOME"] = str(metric_config.torch_cache)
        metric_function = (
            ReconstructionMetrics(metric_config).to(context.device)
            if bool(config.evaluation.enabled)
            else None
        )
        model.train()
        loss_function.train()
        (training_loader, loader_focal) = build_reconstruction_training_loader(
            config, context, completed_steps
        )
        if tuple(loader_focal) != tuple(focal):
            raise RuntimeError(
                f"Canonical focal mismatch: model={focal}, loader={loader_focal}"
            )
        sampler = training_loader.batch_sampler
        if not isinstance(sampler, ReconstructionEpochBatchSampler):
            raise TypeError(type(sampler).__name__)
        rayzer_loaders = None
        if bool(config.evaluation.enabled):
            rayzer_loaders = {
                split: build_rayzer_benchmark_loader(config, context, split=split)
                for split in ("even", "random")
            }
        if context.is_main:
            writer = SummaryWriter(
                log_dir=str(run_directory / "logs"),
                purge_step=completed_steps + 1 if resume_path is not None else None,
            )
            writer.add_text(
                "run/config_path", str(config._config_path), completed_steps
            )
            writer.add_scalar("run/parameter_count", total_parameters, completed_steps)
            writer.add_scalar(
                "run/global_batch_size",
                int(config.train.batch_size_per_device) * context.world_size,
                completed_steps,
            )
            (start_epoch, start_batch) = sampler.position_at_step(completed_steps)
            print(
                f"scene sampler: eligible={sampler.num_eligible_scenes:,}, samples/rank={sampler.samples_per_rank:,}, steps/epoch={sampler.steps_per_epoch:,}, dropped/epoch={sampler.dropped_scenes_per_epoch:,}, start=epoch {start_epoch + 1} batch {start_batch + 1}",
                flush=True,
            )
            scale_range = training_loader.dataset.scene_scale_range
            if scale_range is not None:
                print(
                    f"DL3DV scene-scale filter: range={scale_range}, same_scene_retries={training_loader.dataset.scene_scale_retries}, scene_retries={training_loader.dataset.sample_retries}",
                    flush=True,
                )
        last_proxy_step = -1
        if bool(config.evaluation.enabled) and bool(config.evaluation.at_start):
            assert metric_function is not None
            selection_loss = _run_selection_evaluation(
                model=model,
                loss_function=loss_function,
                metric_function=metric_function,
                rayzer_loaders=rayzer_loaders,
                config=config,
                context=context,
                step=completed_steps,
                run_directory=run_directory,
                writer=writer,
            )
            last_proxy_step = completed_steps
            if bool(config.checkpoint.enabled):
                _save_selection_checkpoint(
                    selection_loss=selection_loss,
                    run_directory=run_directory,
                    step=completed_steps,
                    model=model,
                    optimizer=optimizer,
                    config=config,
                    context=context,
                )
        if context.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(context.device)
        scale_sampling_keys = (
            "scene_scale_reject_low",
            "scene_scale_reject_high",
            "scene_scale_reject_nonfinite",
            "sample_scene_retries",
        )
        scale_sampling_totals = {key: 0.0 for key in scale_sampling_keys}
        scale_sampling_samples = 0
        for zero_based_step, batch in enumerate(
            islice(training_loader, stop_step - completed_steps), start=completed_steps
        ):
            (epoch, batch_in_epoch) = sampler.position_at_step(zero_based_step)
            learning_rates = set_group_learning_rates(
                optimizer, config, zero_based_step
            )
            optimizer.zero_grad(set_to_none=True)
            if scale_sampling_keys[0] in batch:
                scale_sampling_samples += int(batch["images"].shape[0])
                for key in scale_sampling_keys:
                    scale_sampling_totals[key] += float(batch[key].sum())
            batch = move_batch(batch, context.device)
            (num_source, num_target, num_union) = _verify_shared_counts(batch, context)
            log_step = (zero_based_step + 1) % int(config.train.log_every_steps) == 0
            if context.device.type == "cuda":
                (start_event, end_event) = (
                    torch.cuda.Event(True),
                    torch.cuda.Event(True),
                )
                start_event.record()
            else:
                wall_start = time.perf_counter()
            with torch.autograd.set_detect_anomaly(bool(config.train.detect_anomaly)):
                with amp_context(config, context.device):
                    (decode_indices, loss_target) = _training_reconstruction_targets(
                        batch, config.train.get("reconstruction_views", "target")
                    )
                    prediction = model(
                        batch["images"],
                        batch["source_indices"],
                        decode_indices,
                        batch["num_union_views"],
                        **reconstruction_camera_inputs(batch, config),
                    )
                    losses = loss_function(
                        prediction, loss_target, step=zero_based_step + 1
                    )
                if not torch.isfinite(losses["loss"]):
                    raise FloatingPointError(
                        f"Non-finite loss: {_loss_scalars(losses)}"
                    )
                losses["loss"].backward()
            if bool(config.train.get("gradient_nan_to_num", False)):
                with torch.no_grad():
                    for parameter in model.parameters():
                        if parameter.grad is not None:
                            parameter.grad.nan_to_num_(
                                nan=0.0, posinf=1e-06, neginf=-1e-06
                            )
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                float(config.train.gradient_clip_norm),
                error_if_nonfinite=True,
            )
            completed_steps = zero_based_step + 1
            grad_norm_value = float(grad_norm)
            optimizer_step_skipped = _skip_optimizer_step_for_large_gradient(
                grad_norm_value, completed_step=completed_steps, config=config
            )
            if optimizer_step_skipped:
                if context.is_main:
                    print(
                        f"[train] WARNING: step={completed_steps} gradient norm {grad_norm_value:.6g} exceeds train.gradient_skip_norm={float(config.train.gradient_skip_norm):.6g}; skipping optimizer step",
                        flush=True,
                    )
            else:
                optimizer.step()
            if context.device.type == "cuda":
                end_event.record()
                if log_step:
                    end_event.synchronize()
                    step_time = start_event.elapsed_time(end_event) / 1000.0
                else:
                    step_time = 0.0
            else:
                step_time = time.perf_counter() - wall_start
            if log_step:
                values = _loss_scalars(losses)
                latent_center = prediction.get("latent", {}).get("center", None)
                values.update(
                    {
                        "grad_norm": grad_norm_value,
                        "optimizer_step_skipped": float(optimizer_step_skipped),
                        "target_overlap_fraction": float(
                            batch["target_seen"].float().mean()
                        ),
                        "num_reconstruction_views": int(decode_indices.shape[1]),
                        "num_union_views": num_union,
                    }
                )
                if latent_center is not None:
                    values["latent_scene_scale"] = float(
                        _latent_scene_scale(latent_center).detach()
                    )
                if scale_sampling_samples:
                    values.update(
                        {
                            f"{key}_per_sample": count / scale_sampling_samples
                            for (key, count) in scale_sampling_totals.items()
                        }
                    )
                    scale_sampling_totals = {key: 0.0 for key in scale_sampling_keys}
                    scale_sampling_samples = 0
                values = reduce_scalar_dict(values, context.device, average=True)
                step_time = reduce_max(step_time, context.device)
                if context.device.type == "cuda":
                    allocated = reduce_max(
                        torch.cuda.max_memory_allocated(context.device) / 2**30,
                        context.device,
                    )
                    reserved = reduce_max(
                        torch.cuda.max_memory_reserved(context.device) / 2**30,
                        context.device,
                    )
                    torch.cuda.reset_peak_memory_stats(context.device)
                else:
                    allocated = reserved = 0.0
                if context.is_main:
                    assert writer is not None
                    for key, value in values.items():
                        writer.add_scalar(f"train/{key}", value, completed_steps)
                    writer.add_scalar("train/step_time", step_time, completed_steps)
                    writer.add_scalar(
                        "train/gpu_mem_allocated_gib", allocated, completed_steps
                    )
                    writer.add_scalar(
                        "train/gpu_mem_reserved_gib", reserved, completed_steps
                    )
                    writer.add_scalar(
                        "train/lr_encoder_pretrained",
                        learning_rates["encoder_pretrained"],
                        completed_steps,
                    )
                    writer.add_scalar(
                        "train/lr_new", learning_rates["new"], completed_steps
                    )
                    writer.add_scalar(
                        "train/num_source_views", num_source, completed_steps
                    )
                    writer.add_scalar(
                        "train/num_target_views", num_target, completed_steps
                    )
                    (min_distance, max_distance) = frame_distance_range_at_step(
                        zero_based_step, config.data.sampling
                    )
                    writer.add_scalar(
                        "train/min_frame_distance", min_distance, completed_steps
                    )
                    writer.add_scalar(
                        "train/max_frame_distance", max_distance, completed_steps
                    )
                    pose_statistics = unwrap_model(model).pose_scale_statistics()
                    for key, value in pose_statistics.items():
                        writer.add_scalar(
                            f"train_pose/{key}", float(value.detach()), completed_steps
                        )
                    writer.flush()
                    print(
                        f"[train] epoch={epoch + 1} batch={batch_in_epoch + 1}/{sampler.steps_per_epoch} step={completed_steps}/{stop_step} Ns={num_source} Nt={num_target} Nu={values['num_union_views']:.0f} Nr={values['num_reconstruction_views']:.0f} loss={values['loss']:.6g} rec={values['loss_reconstruction']:.6g} cam={values['loss_camera']:.6g} grad={values['grad_norm']:.5g} lr={learning_rates['new']:.3g} time={step_time:.3f}s mem={allocated:.2f}GiB",
                        flush=True,
                    )
            proxy_due = (
                bool(config.evaluation.enabled)
                and completed_steps % int(config.evaluation.proxy_interval_steps) == 0
            )
            if proxy_due:
                assert metric_function is not None
                selection_loss = _run_selection_evaluation(
                    model=model,
                    loss_function=loss_function,
                    metric_function=metric_function,
                    rayzer_loaders=rayzer_loaders,
                    config=config,
                    context=context,
                    step=completed_steps,
                    run_directory=run_directory,
                    writer=writer,
                )
                last_proxy_step = completed_steps
                if bool(config.checkpoint.enabled):
                    _save_selection_checkpoint(
                        selection_loss=selection_loss,
                        run_directory=run_directory,
                        step=completed_steps,
                        model=model,
                        optimizer=optimizer,
                        config=config,
                        context=context,
                    )
            if (
                bool(config.checkpoint.enabled)
                and completed_steps == stop_step
                and (not proxy_due)
            ):
                save_latest_checkpoint(
                    run_directory=run_directory,
                    step=completed_steps,
                    model=model,
                    optimizer=optimizer,
                    config=config,
                    context=context,
                )
            if (proxy_due or False) and context.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(context.device)
        if bool(config.evaluation.enabled) and completed_steps != last_proxy_step:
            assert metric_function is not None
            selection_loss = _run_selection_evaluation(
                model=model,
                loss_function=loss_function,
                metric_function=metric_function,
                rayzer_loaders=rayzer_loaders,
                config=config,
                context=context,
                step=completed_steps,
                run_directory=run_directory,
                writer=writer,
            )
            if bool(config.checkpoint.enabled):
                _save_selection_checkpoint(
                    selection_loss=selection_loss,
                    run_directory=run_directory,
                    step=completed_steps,
                    model=model,
                    optimizer=optimizer,
                    config=config,
                    context=context,
                )
        if (
            bool(config.checkpoint.enabled)
            and (not bool(config.evaluation.enabled))
            and (completed_steps < int(config.train.total_steps))
        ):
            save_latest_checkpoint(
                run_directory=run_directory,
                step=completed_steps,
                model=model,
                optimizer=optimizer,
                config=config,
                context=context,
            )
        if context.is_main:
            print(
                f"training complete at step {completed_steps}; outputs: {run_directory}",
                flush=True,
            )
    except BaseException:
        if console_state is not None:
            traceback.print_exc(file=console_state[2])
            console_state[2].flush()
        raise
    finally:
        if writer is not None:
            writer.close()
        cleanup_distributed()
        if console_state is not None:
            uninstall_console_tee(console_state[0], console_state[1], console_state[2])


if __name__ == "__main__":
    main()
