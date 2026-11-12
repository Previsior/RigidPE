from __future__ import annotations
import hashlib
import json
import math
from omegaconf import OmegaConf
from rigidpe.utils.config import resolve_path, _load_config_tree


def scene_scale_filter_settings(cfg):
    settings = dict(enabled=False, min=0.01, max=20.0, same_scene_retries=8)
    settings.update(cfg.data.sampling.get("scene_scale_filter", {}))
    return settings


def load_config(path, overrides=()):
    cfg = _load_config_tree(resolve_path(path, must_exist=True))
    cfg.data.loader.setdefault("timeout_seconds", 300)
    cfg.data.sampling.scene_scale_filter = scene_scale_filter_settings(cfg)
    OmegaConf.set_struct(cfg, True)
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    (m, d, t, e) = (cfg.model, cfg.data, cfg.train, cfg.evaluation)
    if m.method not in ("plucker", "rigidpe", "prope", "urope", "rayrope"):
        raise ValueError("method must be plucker / rigidpe / prope / urope / rayrope")
    if m.rigidpe.representation not in (
        "low_order",
        "higher_order",
        "low_order_rope2d",
    ):
        raise ValueError("Use low_order / higher_order / low_order_rope2d")
    positive = [
        m.input_size,
        m.patch_size,
        m.embed_dim,
        m.depth,
        m.num_heads,
        t.total_steps,
        t.batch_size_per_device,
        t.log_every_steps,
        t.save_every_steps,
        e.interval_steps,
        e.batch_size_per_device,
        d.validation_scenes,
        d.validation_groups_per_scene,
        d.test_groups_per_scene,
        d.loader.prefetch_factor,
        d.loader.sample_retries,
    ]
    if any((isinstance(x, bool) or not isinstance(x, int) or x < 1 for x in positive)):
        raise ValueError("Dimensions, counts and intervals must be positive integers")
    if m.embed_dim != 64 * m.num_heads or m.num_heads % 4:
        raise ValueError(
            "All methods use 64-dimensional heads; head count must be divisible by four"
        )
    if m.input_size != d.image_size or m.input_size % m.patch_size:
        raise ValueError("Image sizes must agree and be divisible by patch size")
    if m.attention_backend not in ("xformers", "sdpa", "auto"):
        raise ValueError("Unknown attention backend")
    if t.amp_dtype not in ("float32", "bfloat16"):
        raise ValueError("Unsupported precision")
    if len(m.urope_depths) != 4 or any(
        (not math.isfinite(x) or x <= 0 for x in m.urope_depths)
    ):
        raise ValueError("URoPE needs four positive finite depths")
    s = d.sampling
    scale_filter = s.scene_scale_filter
    if not isinstance(scale_filter.enabled, bool):
        raise ValueError("scene_scale_filter.enabled must be a boolean")
    (lo, hi) = (float(scale_filter["min"]), float(scale_filter["max"]))
    if not (math.isfinite(lo) and math.isfinite(hi) and (0 < lo <= hi)):
        raise ValueError("scene_scale_filter requires finite bounds 0 < min <= max")
    retries = scale_filter.same_scene_retries
    if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
        raise ValueError(
            "scene_scale_filter.same_scene_retries must be a non-negative integer"
        )
    if not 2 <= s.min_views <= s.max_views < s.pool_size:
        raise ValueError("Require 2 <= min_views <= max_views < pool_size")
    if (
        s.min_frame_gap < 1
        or not (s.pool_size - 1) * s.min_frame_gap
        <= s.min_window_span
        <= s.max_window_span
    ):
        raise ValueError(
            "Window cannot contain the candidate pool with the requested spacing"
        )
    if list(e.views) != [5, 9, 17] or s.pool_size < 18:
        raise ValueError(
            "Evaluation uses exactly 5/9/17 views and requires pool_size >= 18"
        )
    if min(d.loader.num_workers, e.num_workers) < 0:
        raise ValueError("Worker counts cannot be negative")
    if not math.isfinite(d.loader.timeout_seconds) or d.loader.timeout_seconds < 0:
        raise ValueError(
            "Loader timeout_seconds must be finite and nonnegative (0 disables it)"
        )
    if t.stop_after_steps is not None and (not 0 < t.stop_after_steps <= t.total_steps):
        raise ValueError("stop_after_steps must be in [1, total_steps]")
    if not 0 <= t.learning_rate.warmup_steps < t.total_steps:
        raise ValueError("Warmup must be shorter than training")
    if (
        min(
            t.learning_rate.peak,
            t.learning_rate.final,
            t.gradient_clip_norm,
            d.translation_divisor,
            m.qk_norm_eps,
            m.mlp_ratio,
            t.optimizer.eps,
        )
        <= 0
    ):
        raise ValueError(
            "Learning rates, scale and numerical epsilons must be positive"
        )
    if t.optimizer.weight_decay < 0 or not all(
        (0 <= x < 1 for x in (t.optimizer.beta1, t.optimizer.beta2))
    ):
        raise ValueError("Invalid AdamW settings")
    if cfg.experiment.name is None:
        suffix = f"_{m.rigidpe.representation}" if m.method == "rigidpe" else ""
        cfg.experiment.name = f"spatial_{m.method}{suffix}_dl3dv"
    return cfg


def protocol_config(cfg):
    """Manifest semantics; training-only filtering is checked separately on resume."""
    d = cfg.data
    sampling = OmegaConf.to_container(d.sampling, resolve=True)
    sampling.pop("scene_scale_filter", None)
    return dict(
        version=1,
        sampling=sampling,
        image_size=d.image_size,
        image_directory=d.image_directory,
        translation_divisor=d.translation_divisor,
        intrinsics=OmegaConf.to_container(d.intrinsics, resolve=True),
        validation_scenes=d.validation_scenes,
        validation_groups_per_scene=d.validation_groups_per_scene,
        test_groups_per_scene=d.test_groups_per_scene,
        evaluation_views=list(cfg.evaluation.views),
    )


def fingerprint(payload):
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
