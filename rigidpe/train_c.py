from __future__ import annotations
import argparse
import os
import socket
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel
from torch.optim import AdamW
from torch.utils.tensorboard import SummaryWriter
from rigidpe.data.re10k import (
    EpochDistributedBatchSampler,
    build_evaluation_loader,
    build_training_loader,
)
from rigidpe.data.rec import ReconstructionEpochBatchSampler
from rigidpe.evaluate_c import (
    amp_context,
    canonical_focal_from_config,
    move_batch,
    run_evaluation,
)
from rigidpe.models import CameraLoss, build_camera_estimator
from rigidpe.utils.checkpoint import (
    load_checkpoint,
    resolve_resume_checkpoint,
    save_checkpoints,
)
from rigidpe.utils.config import load_config, resolve_path, save_resolved_config
from rigidpe.utils.distributed import (
    DistributedContext,
    barrier,
    cleanup_distributed,
    gather_objects,
    initialize_distributed,
    reduce_max,
    reduce_scalar_dict,
    seed_everything,
)
from rigidpe.utils.optimizer import split_weight_decay_parameters
from rigidpe.utils.schedule import (
    learning_rate_at_step,
    max_frame_distance_at_step,
    set_learning_rate,
)


class _TeeStream:
    """Mirror a Python text stream to a persistent, line-buffered log file."""

    def __init__(self, terminal: TextIO, log_file: TextIO):
        self.terminal = terminal
        self.log_file = log_file

    def write(self, text: str) -> int:
        written = self.terminal.write(text)
        self.log_file.write(text)
        return written

    def flush(self) -> None:
        self.terminal.flush()
        self.log_file.flush()

    def isatty(self) -> bool:
        return self.terminal.isatty()

    def fileno(self) -> int:
        return self.terminal.fileno()

    @property
    def encoding(self) -> str | None:
        return self.terminal.encoding

    @property
    def errors(self) -> str | None:
        return self.terminal.errors


def install_console_tee(
    run_directory: Path, context: DistributedContext
) -> tuple[TextIO, TextIO, TextIO, Path]:
    """Tee each DDP rank to its own append-only text file."""
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    path = run_directory / "logs" / f"console_rank{context.rank:02d}.txt"
    log_file = path.open("a", encoding="utf-8", buffering=1)
    sys.stdout = _TeeStream(original_stdout, log_file)
    sys.stderr = _TeeStream(original_stderr, log_file)
    print(
        f"\n=== training session {datetime.now().astimezone().isoformat()} host={socket.gethostname()} pid={os.getpid()} rank={context.rank}/{context.world_size} ===",
        flush=True,
    )
    print(f"command: {' '.join(sys.argv)}", flush=True)
    return (original_stdout, original_stderr, log_file, path)


def uninstall_console_tee(
    original_stdout: TextIO, original_stderr: TextIO, log_file: TextIO
) -> None:
    sys.stdout.flush()
    sys.stderr.flush()
    sys.stdout = original_stdout
    sys.stderr = original_stderr
    log_file.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train camera estimation with torchrun and DDP."
    )
    parser.add_argument(
        "--config", default="configs/camera/rigidpe_local_camera_dl3dv.yaml"
    )
    parser.add_argument(
        "--set",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        help="Optional OmegaConf dot-list overrides; persistent experiments should edit/copy the YAML instead.",
    )
    return parser.parse_args()


def configure_math(config, device: torch.device) -> None:
    allow_tf32 = bool(config.train.allow_tf32)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32
        torch.set_float32_matmul_precision("high" if allow_tf32 else "highest")


def make_run_directory(config, context: DistributedContext) -> Path:
    output_root = resolve_path(config.experiment.output_root)
    assert output_root is not None
    name = str(config.experiment.name)
    if bool(config.experiment.unique_suffix):
        suffix = datetime.now().strftime("%Y%m%d_%H%M%S") if context.is_main else None
        if dist.is_initialized():
            values = [suffix]
            dist.broadcast_object_list(values, src=0)
            suffix = values[0]
        name = f"{name}_{suffix}"
    run_directory = output_root / name
    if context.is_main:
        for subdirectory in ("logs", "checkpoints", "eval"):
            (run_directory / subdirectory).mkdir(parents=True, exist_ok=True)
    barrier()
    return run_directory


def has_existing_training_outputs(run_directory: Path) -> bool:
    """Ignore config/console-only remnants, but protect actual run state."""
    if any((run_directory / "checkpoints").iterdir()):
        return True
    if any((run_directory / "eval").iterdir()):
        return True
    return any((run_directory / "logs").glob("events.out.tfevents.*"))


def train_scalar_values(losses: dict[str, torch.Tensor]) -> dict[str, float]:
    return {
        "loss": float(losses["loss"].detach()),
        "loss_rotation": float(losses["loss_rotation"].detach()),
        "loss_translation": float(losses["loss_translation"].detach()),
        "loss_focal": float(losses["loss_focal"].detach()),
        "gt_scene_scale": float(losses["gt_scene_scale"].detach()),
        "pred_scene_scale": float(losses["pred_scene_scale"].detach()),
    }


def verify_shared_num_views(batch: dict[str, Any], context: DistributedContext) -> int:
    values = batch["num_views"].detach().cpu().reshape(-1).tolist()
    if not values or any((int(value) != int(values[0]) for value in values)):
        raise RuntimeError(f"A local batch contains mixed view counts: {values}")
    num_views = int(values[0])
    across_ranks = gather_objects(num_views)
    if any((int(value) != num_views for value in across_ranks)):
        raise RuntimeError(f"DDP ranks sampled different view counts: {across_ranks}")
    return num_views


def main() -> None:
    args = parse_args()
    config = load_config(args.config, args.set)
    stop_step = int(config.train.get("stop_after_steps") or config.train.total_steps)
    context = initialize_distributed()
    writer: SummaryWriter | None = None
    console_state: tuple[TextIO, TextIO, TextIO, Path] | None = None
    try:
        seed_everything(int(config.experiment.seed), context.rank)
        configure_math(config, context.device)
        run_directory = make_run_directory(config, context)
        if context.is_main:
            save_resolved_config(config, run_directory / "config.yaml")
        if context.is_main:
            resume_path = resolve_resume_checkpoint(config, run_directory)
            run_state: list[object] = [
                str(resume_path) if resume_path is not None else None,
                has_existing_training_outputs(run_directory),
            ]
        else:
            run_state = [None, None]
        if dist.is_initialized():
            dist.broadcast_object_list(run_state, src=0)
        resume_path = Path(str(run_state[0])) if run_state[0] is not None else None
        existing_outputs = bool(run_state[1])
        if (
            resume_path is None
            and existing_outputs
            and (not bool(config.experiment.unique_suffix))
            and (not bool(config.experiment.allow_existing_without_resume))
        ):
            raise RuntimeError(
                f"Refusing to start a fresh run inside non-empty {run_directory}. Use checkpoint.resume=auto/path, choose a new experiment.name, or explicitly set experiment.allow_existing_without_resume=true."
            )
        console_state = install_console_tee(run_directory, context)
        if context.is_main:
            print(
                f"per-rank console logs: {run_directory / 'logs' / 'console_rankXX.txt'}",
                flush=True,
            )
        canonical_focal = canonical_focal_from_config(config)
        model_config = OmegaConf.create(
            OmegaConf.to_container(config.model, resolve=True)
        )
        if resume_path is not None or (
            context.world_size > 1 and (not context.is_main)
        ):
            model_config.pretrained = False
        model = build_camera_estimator(model_config, canonical_focal).to(context.device)
        loss_function = CameraLoss(config.loss).to(context.device)
        (decay_parameters, no_decay_parameters) = split_weight_decay_parameters(model)
        weight_decay = float(config.train.optimizer.weight_decay)
        decay_all_parameters = bool(
            config.train.optimizer.get("decay_all_parameters", False)
        )
        otherwise_exempt_decay = weight_decay if decay_all_parameters else 0.0
        optimizer = AdamW(
            [
                {
                    "params": decay_parameters,
                    "group_name": "decay",
                    "weight_decay": weight_decay,
                },
                {
                    "params": no_decay_parameters,
                    "group_name": "no_decay",
                    "weight_decay": otherwise_exempt_decay,
                },
            ],
            lr=float(config.train.learning_rate.peak),
            betas=(
                float(config.train.optimizer.beta1),
                float(config.train.optimizer.beta2),
            ),
            eps=float(config.train.optimizer.eps),
            weight_decay=0.0,
        )
        completed_steps = 0
        if resume_path is not None:
            completed_steps = load_checkpoint(resume_path, model, optimizer, context)
            focal_axes = int(config.model.decoder.focal_axes)
            checkpoint_focal = (
                model.camera_decoder.canonical_camera[-focal_axes:].exp().cpu()
            )
            if not torch.allclose(
                checkpoint_focal, torch.tensor(canonical_focal), rtol=1e-06, atol=1e-06
            ):
                raise RuntimeError(
                    f"Checkpoint canonical focal {checkpoint_focal.tolist()} does not match current data statistic {canonical_focal}"
                )
            if context.is_main:
                print(
                    f"resumed {resume_path} at completed step {completed_steps}",
                    flush=True,
                )
        optimizer.param_groups[1]["weight_decay"] = otherwise_exempt_decay
        if completed_steps > int(config.train.total_steps):
            raise RuntimeError(
                f"Checkpoint step {completed_steps} exceeds configured total {config.train.total_steps}"
            )
        if completed_steps < stop_step:
            set_learning_rate(
                optimizer, learning_rate_at_step(completed_steps, config.train)
            )
        parameter_count = sum((parameter.numel() for parameter in model.parameters()))
        trainable_count = sum(
            (
                parameter.numel()
                for parameter in model.parameters()
                if parameter.requires_grad
            )
        )
        if context.is_main:
            focal_text = ",".join((f"{value:.6f}" for value in canonical_focal))
            print(
                f"device={context.device}, world_size={context.world_size}, parameters={parameter_count:,}, trainable={trainable_count:,}, f0=[{focal_text}]px",
                flush=True,
            )
            for group in optimizer.param_groups:
                group_parameter_count = sum(
                    (parameter.numel() for parameter in group["params"])
                )
                print(
                    f"optimizer group={group['group_name']} parameters={group_parameter_count:,} lr={group['lr']:.6g} weight_decay={group['weight_decay']:.6g} betas={group['betas']} eps={group['eps']:.3g}",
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
        model.train()
        (training_loader, loader_focal) = build_training_loader(
            config, context, completed_steps
        )
        training_sampler = training_loader.batch_sampler
        if not isinstance(
            training_sampler,
            (EpochDistributedBatchSampler, ReconstructionEpochBatchSampler),
        ):
            raise TypeError(
                f"Unexpected training batch sampler: {type(training_sampler).__name__}"
            )
        if not torch.allclose(
            torch.tensor(loader_focal),
            torch.tensor(canonical_focal),
            rtol=0.0,
            atol=1e-06,
        ):
            raise RuntimeError(
                f"Canonical focal mismatch between model ({canonical_focal}) and loader ({loader_focal})"
            )
        periodic_subset = "proxy" if bool(config.evaluation.use_proxy) else "full"
        periodic_loader = (
            build_evaluation_loader(config, context, proxy=periodic_subset == "proxy")
            if bool(config.evaluation.enabled)
            else None
        )
        full_loader = (
            build_evaluation_loader(config, context, proxy=False)
            if bool(config.evaluation.enabled)
            and bool(config.evaluation.full_at_end)
            and (periodic_subset != "full")
            else None
        )
        if context.is_main:
            purge_step = completed_steps + 1 if resume_path is not None else None
            writer = SummaryWriter(
                log_dir=str(run_directory / "logs"), purge_step=purge_step
            )
            writer.add_text(
                "run/config_path", str(config._config_path), completed_steps
            )
            writer.add_scalar("run/parameter_count", parameter_count, completed_steps)
            writer.add_scalar(
                "run/global_batch_size",
                int(config.train.batch_size_per_device) * context.world_size,
                completed_steps,
            )
            writer.add_scalar(
                "run/eligible_train_scenes",
                training_sampler.num_eligible_scenes,
                completed_steps,
            )
            writer.add_scalar(
                "run/train_scenes_used_per_epoch",
                training_sampler.global_samples_used_per_epoch,
                completed_steps,
            )
            writer.add_scalar(
                "run/train_scenes_dropped_per_epoch",
                training_sampler.dropped_scenes_per_epoch,
                completed_steps,
            )
            writer.add_scalar(
                "run/steps_per_epoch", training_sampler.steps_per_epoch, completed_steps
            )
            (start_epoch, start_batch) = training_sampler.position_at_step(
                completed_steps
            )
            print(
                f"scene sampler: eligible={training_sampler.num_eligible_scenes:,}, samples/rank={training_sampler.samples_per_rank:,}, steps/epoch={training_sampler.steps_per_epoch:,}, dropped/epoch={training_sampler.dropped_scenes_per_epoch:,}, start=epoch {start_epoch + 1} batch {start_batch + 1}",
                flush=True,
            )
        last_periodic_evaluation_step = -1
        if bool(config.evaluation.enabled) and bool(config.evaluation.at_start):
            assert periodic_loader is not None
            periodic_result = run_evaluation(
                model=model,
                loss_function=loss_function,
                loader=periodic_loader,
                config=config,
                context=context,
                step=completed_steps,
                subset=periodic_subset,
                run_directory=run_directory,
                writer=writer,
            )
            last_periodic_evaluation_step = completed_steps
            if bool(config.checkpoint.enabled):
                save_checkpoints(
                    run_directory=run_directory,
                    step=completed_steps,
                    evaluation_subset=periodic_subset,
                    test_loss=periodic_result["loss"]
                    if periodic_result is not None
                    else None,
                    model=model,
                    optimizer=optimizer,
                    config=config,
                    context=context,
                )
        if context.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(context.device)
        for zero_based_step, batch in enumerate(training_loader, start=completed_steps):
            if zero_based_step >= stop_step:
                break
            (epoch_index, batch_in_epoch) = training_sampler.position_at_step(
                zero_based_step
            )
            learning_rate = learning_rate_at_step(zero_based_step, config.train)
            set_learning_rate(optimizer, learning_rate)
            optimizer.zero_grad(set_to_none=True)
            batch = move_batch(batch, context.device)
            log_this_step = (zero_based_step + 1) % int(
                config.train.log_every_steps
            ) == 0
            if log_this_step:
                num_views = verify_shared_num_views(batch, context)
            else:
                num_views = int(batch["num_views"].reshape(-1)[0])
            if context.device.type == "cuda":
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                start_event.record()
            else:
                wall_start = time.perf_counter()
            with torch.autograd.set_detect_anomaly(bool(config.train.detect_anomaly)):
                with amp_context(config, context.device):
                    prediction = model(batch["images"])["camera"]
                losses = loss_function(prediction, batch)
                if not torch.isfinite(losses["loss"]):
                    raise FloatingPointError(
                        f"Non-finite loss at step {zero_based_step}: {train_scalar_values(losses)}"
                    )
                losses["loss"].backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                float(config.train.gradient_clip_norm),
                error_if_nonfinite=True,
            )
            optimizer.step()
            completed_steps = zero_based_step + 1
            if context.device.type == "cuda":
                end_event.record()
                if log_this_step:
                    end_event.synchronize()
                    step_time = start_event.elapsed_time(end_event) / 1000.0
                else:
                    step_time = 0.0
            else:
                step_time = time.perf_counter() - wall_start
            if log_this_step:
                values = train_scalar_values(losses)
                values["grad_norm"] = float(grad_norm)
                values["intrinsics_outlier_fraction"] = float(
                    batch["intrinsics_outlier_fraction"].mean()
                )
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
                    for key in (
                        "loss",
                        "loss_rotation",
                        "loss_translation",
                        "loss_focal",
                    ):
                        writer.add_scalar(f"train/{key}", values[key], completed_steps)
                    writer.add_scalar(
                        "train/grad_norm", values["grad_norm"], completed_steps
                    )
                    writer.add_scalar("train/step_time", step_time, completed_steps)
                    writer.add_scalar(
                        "train/gpu_mem_allocated_gib", allocated, completed_steps
                    )
                    writer.add_scalar(
                        "train/gpu_mem_reserved_gib", reserved, completed_steps
                    )
                    writer.add_scalar(
                        "train/learning_rate", learning_rate, completed_steps
                    )
                    writer.add_scalar(
                        "train/epoch",
                        epoch_index
                        + (batch_in_epoch + 1) / training_sampler.steps_per_epoch,
                        completed_steps,
                    )
                    writer.add_scalar(
                        "train/batch_in_epoch", batch_in_epoch + 1, completed_steps
                    )
                    writer.add_scalar("train/num_views", num_views, completed_steps)
                    writer.add_scalar(
                        "train/gt_scene_scale",
                        values["gt_scene_scale"],
                        completed_steps,
                    )
                    writer.add_scalar(
                        "train/pred_scene_scale",
                        values["pred_scene_scale"],
                        completed_steps,
                    )
                    writer.add_scalar(
                        "train/max_frame_distance",
                        max_frame_distance_at_step(
                            zero_based_step, config.data.sampling
                        ),
                        completed_steps,
                    )
                    writer.add_scalar(
                        "train/intrinsics_outlier_fraction",
                        values["intrinsics_outlier_fraction"],
                        completed_steps,
                    )
                    writer.flush()
                    print(
                        f"[train] epoch={epoch_index + 1} batch={batch_in_epoch + 1}/{training_sampler.steps_per_epoch} step={completed_steps}/{config.train.total_steps} N={num_views} loss={values['loss']:.6g} R={values['loss_rotation']:.6g} t={values['loss_translation']:.6g} f={values['loss_focal']:.6g} grad={values['grad_norm']:.5g} lr={learning_rate:.3g} time={step_time:.3f}s mem={allocated:.2f}GiB",
                        flush=True,
                    )
            evaluation_due = (
                bool(config.evaluation.enabled)
                and completed_steps % int(config.evaluation.interval_steps) == 0
            )
            if evaluation_due:
                assert periodic_loader is not None
                periodic_result = run_evaluation(
                    model=model,
                    loss_function=loss_function,
                    loader=periodic_loader,
                    config=config,
                    context=context,
                    step=completed_steps,
                    subset=periodic_subset,
                    run_directory=run_directory,
                    writer=writer,
                )
                last_periodic_evaluation_step = completed_steps
                if bool(config.checkpoint.enabled):
                    save_checkpoints(
                        run_directory=run_directory,
                        step=completed_steps,
                        evaluation_subset=periodic_subset,
                        test_loss=periodic_result["loss"]
                        if periodic_result is not None
                        else None,
                        model=model,
                        optimizer=optimizer,
                        config=config,
                        context=context,
                    )
                if context.device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(context.device)
        if (
            bool(config.evaluation.enabled)
            and completed_steps != last_periodic_evaluation_step
        ):
            assert periodic_loader is not None
            periodic_result = run_evaluation(
                model=model,
                loss_function=loss_function,
                loader=periodic_loader,
                config=config,
                context=context,
                step=completed_steps,
                subset=periodic_subset,
                run_directory=run_directory,
                writer=writer,
            )
            if bool(config.checkpoint.enabled):
                save_checkpoints(
                    run_directory=run_directory,
                    step=completed_steps,
                    evaluation_subset=periodic_subset,
                    test_loss=periodic_result["loss"]
                    if periodic_result is not None
                    else None,
                    model=model,
                    optimizer=optimizer,
                    config=config,
                    context=context,
                )
        if (
            bool(config.evaluation.enabled)
            and bool(config.evaluation.full_at_end)
            and (periodic_subset != "full")
        ):
            assert full_loader is not None
            run_evaluation(
                model=model,
                loss_function=loss_function,
                loader=full_loader,
                config=config,
                context=context,
                step=completed_steps,
                subset="full",
                run_directory=run_directory,
                writer=writer,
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
