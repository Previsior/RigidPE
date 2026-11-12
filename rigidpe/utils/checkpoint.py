from __future__ import annotations
import json
import math
import os
import random
import re
import shutil
from pathlib import Path
from typing import Any
import numpy as np
import torch
import torch.distributed as dist
from omegaconf import DictConfig
from torch import nn
from torch.optim import Optimizer
from .config import config_to_container, dump_json_atomic, resolve_path
from .distributed import DistributedContext, barrier, gather_objects

BEST_INDEX_NAME = "best_checkpoints.json"


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if hasattr(model, "module") else model


def capture_rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state.get("cuda") is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def optimizer_to_device(optimizer: Optimizer, device: torch.device) -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device=device, non_blocking=True)


def _read_best_entries(
    checkpoint_directory: Path, selection_metric: str | None = None
) -> list[dict[str, Any]]:
    index_path = checkpoint_directory / BEST_INDEX_NAME
    if not index_path.is_file():
        return []
    with index_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if (
        selection_metric is not None
        and str(payload.get("selection_metric")) != selection_metric
    ):
        return []
    entries = payload.get("checkpoints", [])
    if not isinstance(entries, list):
        raise RuntimeError(f"Invalid checkpoint index: {index_path}")
    valid = []
    for entry in entries:
        if (
            not isinstance(entry, dict)
            or not {"path", "step", "test_loss"} <= entry.keys()
        ):
            raise RuntimeError(f"Invalid checkpoint entry in {index_path}: {entry!r}")
        if (checkpoint_directory / str(entry["path"])).is_file():
            valid.append(
                {
                    "path": str(entry["path"]),
                    "step": int(entry["step"]),
                    "test_loss": float(entry["test_loss"]),
                }
            )
    return sorted(valid, key=lambda entry: (entry["test_loss"], -entry["step"]))


def _commit_best_ranking(
    checkpoint_directory: Path,
    *,
    selected: list[dict[str, Any]],
    previous: list[dict[str, Any]],
    top_k: int,
    selection_metric: str,
    best_link_name: str = "best.pt",
) -> None:
    selected_paths = {entry["path"] for entry in selected}
    for old in previous:
        if old["path"] not in selected_paths:
            old_path = checkpoint_directory / old["path"]
            if old_path.is_file():
                old_path.unlink()
    for old_path in checkpoint_directory.glob("best_step_*.pt"):
        if old_path.name not in selected_paths:
            old_path.unlink()
    index_payload = {
        "format_version": 1,
        "selection_metric": selection_metric,
        "mode": "min",
        "top_k": int(top_k),
        "checkpoints": selected,
    }
    dump_json_atomic(index_payload, checkpoint_directory / BEST_INDEX_NAME)
    best_link = checkpoint_directory / best_link_name
    temporary_link = checkpoint_directory / f".{best_link_name}.tmp"
    if temporary_link.exists() or temporary_link.is_symlink():
        temporary_link.unlink()
    temporary_link.symlink_to(selected[0]["path"])
    os.replace(temporary_link, best_link)


def resolve_resume_checkpoint(config: DictConfig, run_directory: Path) -> Path | None:
    setting = str(config.checkpoint.resume)
    if setting.lower() in {"none", "false", "null", ""}:
        return None
    if setting.lower() == "auto":
        checkpoint_directory = run_directory / "checkpoints"
        latest = checkpoint_directory / "latest.pt"
        if latest.is_file():
            return latest.resolve()
        entries = _read_best_entries(checkpoint_directory)
        if entries:
            newest = max(entries, key=lambda entry: entry["step"])
            return (checkpoint_directory / newest["path"]).resolve()
        return None
    return resolve_path(setting, must_exist=True)


def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: Optimizer | None,
    context: DistributedContext,
    *,
    config: DictConfig | None = None,
) -> int:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if (
        config is not None
        and str(config.model.get("reconstruction_variant", "rigidpe")).lower()
        == "rigidpe"
    ):
        saved_rigidpe = payload.get("config", {}).get("model", {}).get("rigidpe", {})
        for name, default in (("source_d_cam", False), ("vo_pe", True)):
            (previous, requested) = (
                saved_rigidpe.get(name, default),
                config.model.rigidpe.get(name, default),
            )
            if previous != requested:
                raise ValueError(
                    f"Cannot resume with changed model.rigidpe.{name}: checkpoint={previous}, config={requested}. Start the ablation with a new experiment.name and checkpoint.resume=none."
                )
    unwrap_model(model).load_state_dict(payload["model"], strict=True)
    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer"])
        optimizer_to_device(optimizer, context.device)
    rng_states = payload.get("rng_states")
    if rng_states:
        restore_rng_state(rng_states[min(context.rank, len(rng_states) - 1)])
    return int(payload["step"])


def save_latest_checkpoint(
    *,
    run_directory: Path,
    step: int,
    model: nn.Module,
    optimizer: Optimizer,
    config: DictConfig,
    context: DistributedContext,
) -> Path | None:
    """Update resumable latest.pt without changing the validation Top-K."""
    rng_states = gather_objects(capture_rng_state())
    destination = None
    if context.is_main:
        checkpoint_directory = run_directory / "checkpoints"
        checkpoint_directory.mkdir(parents=True, exist_ok=True)
        destination = checkpoint_directory / "latest.pt"
        temporary = checkpoint_directory / ".latest.pt.tmp"
        payload = {
            "format_version": 2,
            "step": int(step),
            "selection_metric": None,
            "selection_value": None,
            "model": unwrap_model(model).state_dict(),
            "optimizer": optimizer.state_dict(),
            "rng_states": rng_states,
            "config": config_to_container(config),
        }
        torch.save(payload, temporary)
        os.replace(temporary, destination)
        print(f"[checkpoint] updated latest.pt at step={step}", flush=True)
    barrier()
    return destination


def _broadcast_main(value: Any, context: DistributedContext) -> Any:
    values = [value if context.is_main else None]
    if dist.is_initialized():
        dist.broadcast_object_list(values, src=0)
    return values[0]


def save_checkpoints(
    *,
    run_directory: Path,
    step: int,
    evaluation_subset: str,
    test_loss: float | None,
    model: nn.Module,
    optimizer: Optimizer,
    config: DictConfig,
    context: DistributedContext,
    selection_name: str = "test_loss",
    filename_label: str | None = None,
    latest_name: str = "latest.pt",
    best_link_name: str = "best.pt",
) -> Path | None:
    """Always update latest.pt and additionally retain validation Top-K states."""
    checkpoint_directory = run_directory / "checkpoints"
    evaluation_subset = str(evaluation_subset)
    if evaluation_subset not in {"proxy", "full", "rayzer"}:
        raise ValueError(f"Unknown evaluation subset: {evaluation_subset!r}")
    selection_metric = f"{evaluation_subset}/{selection_name}"
    decision = None
    if context.is_main:
        if test_loss is None or not math.isfinite(float(test_loss)):
            raise ValueError(
                f"A finite {evaluation_subset} test loss is required, got {test_loss!r}"
            )
        score = float(test_loss)
        top_k = int(config.checkpoint.top_k)
        existing_entries = _read_best_entries(checkpoint_directory, selection_metric)
        entries = [entry for entry in existing_entries if entry["step"] != int(step)]
        metric_label = re.sub(
            "[^A-Za-z0-9_.-]+",
            "_",
            str(selection_name if filename_label is None else filename_label),
        )
        candidate = {
            "path": f"best_step_{int(step):07d}_{metric_label}_{score:.8f}.pt",
            "step": int(step),
            "test_loss": score,
        }
        selected = sorted(
            entries + [candidate],
            key=lambda entry: (entry["test_loss"], -entry["step"]),
        )[:top_k]
        decision = {
            "save": any((entry["path"] == candidate["path"] for entry in selected)),
            "candidate": candidate,
            "previous": existing_entries,
            "selected": selected,
            "selection_metric": selection_metric,
        }
    decision = _broadcast_main(decision, context)
    rng_states = gather_objects(capture_rng_state())
    latest_destination: Path | None = None
    if context.is_main:
        checkpoint_directory.mkdir(parents=True, exist_ok=True)
        latest_destination = checkpoint_directory / latest_name
        temporary = checkpoint_directory / f".{latest_name}.tmp"
        payload = {
            "format_version": 2,
            "step": int(step),
            "selection_metric": selection_metric,
            "selection_value": float(test_loss),
            "model": unwrap_model(model).state_dict(),
            "optimizer": optimizer.state_dict(),
            "rng_states": rng_states,
            "config": config_to_container(config),
        }
        torch.save(payload, temporary)
        os.replace(temporary, latest_destination)
        if not bool(decision["save"]):
            best = decision["selected"][0]["test_loss"]
            print(
                f"[checkpoint] updated {latest_name} at step={step}; {selection_name}={float(test_loss):.8g} did not enter Top-{int(config.checkpoint.top_k)}; best={best:.8g}",
                flush=True,
            )
        else:
            candidate = decision["candidate"]
            destination = checkpoint_directory / candidate["path"]
            best_temporary = checkpoint_directory / f".{candidate['path']}.tmp"
            if best_temporary.exists() or best_temporary.is_symlink():
                best_temporary.unlink()
            try:
                os.link(latest_destination, best_temporary)
            except OSError:
                shutil.copy2(latest_destination, best_temporary)
            os.replace(best_temporary, destination)
            selected = decision["selected"]
            _commit_best_ranking(
                checkpoint_directory,
                selected=selected,
                previous=decision["previous"],
                top_k=int(config.checkpoint.top_k),
                selection_metric=decision["selection_metric"],
                best_link_name=best_link_name,
            )
            rank = next(
                (
                    index + 1
                    for (index, entry) in enumerate(selected)
                    if entry["path"] == candidate["path"]
                )
            )
            print(
                f"[checkpoint] updated {latest_name} and saved {destination.name}; {evaluation_subset} {selection_name}={float(test_loss):.8g}, Top-{int(config.checkpoint.top_k)} rank={rank}, best={selected[0]['test_loss']:.8g}",
                flush=True,
            )
    barrier()
    return latest_destination
