from __future__ import annotations
import math
from omegaconf import DictConfig
from torch.optim import Optimizer


def learning_rate_at_step(step: int, config: DictConfig) -> float:
    total = int(config.total_steps)
    warmup = int(config.learning_rate.warmup_steps)
    peak = float(config.learning_rate.peak)
    final = float(config.learning_rate.final)
    if not 0 <= step < total:
        raise ValueError(f"step must be in [0, {total}), got {step}")
    if warmup > 0 and step < warmup:
        return peak * float(step + 1) / float(warmup)
    decay_steps = max(total - warmup - 1, 1)
    progress = min(max(float(step - warmup) / float(decay_steps), 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return final + (peak - final) * cosine


def set_learning_rate(optimizer: Optimizer, value: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = float(value)


def max_frame_distance_at_step(step: int, sampling: DictConfig) -> int:
    initial = int(sampling.initial_max_frame_distance)
    final = int(sampling.final_max_frame_distance)
    curriculum = int(sampling.curriculum_steps)
    progress = (
        1.0 if curriculum <= 0 else min(max(float(step) / float(curriculum), 0.0), 1.0)
    )
    return math.floor(initial + (final - initial) * progress)


def frame_distance_range_at_step(step: int, sampling: DictConfig) -> tuple[int, int]:
    """Return the reconstruction window-span range for one optimizer step."""
    values = sampling
    initial_minimum = int(values.initial_min_frame_distance)
    final_minimum = int(values.final_min_frame_distance)
    curriculum = int(values.curriculum_steps)
    progress = (
        1.0 if curriculum <= 0 else min(max(float(step) / float(curriculum), 0.0), 1.0)
    )
    minimum = math.floor(initial_minimum + (final_minimum - initial_minimum) * progress)
    maximum = math.floor(
        int(values.initial_max_frame_distance)
        + (
            int(values.final_max_frame_distance)
            - int(values.initial_max_frame_distance)
        )
        * progress
    )
    if maximum < minimum:
        raise ValueError(
            f"Invalid frame-distance range at step {step}: [{minimum}, {maximum}]"
        )
    return (minimum, maximum)
