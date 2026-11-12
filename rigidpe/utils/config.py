from __future__ import annotations
import json
from pathlib import Path
from typing import Any
from omegaconf import DictConfig, OmegaConf

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
REPRESENTATION_PRESETS = {
    "homogeneous": ((1, 0, 16),),
    "low_order": ((1, 1, 4), (1, 0, 5), (0, 1, 5)),
    "higher_order": (
        (0, 1, 1),
        (1, 0, 1),
        (1, 1, 1),
        (1, 2, 1),
        (2, 1, 1),
        (2, 2, 1),
        (2, 3, 1),
        (3, 2, 1),
    ),
}


def reconstruction_stop_step(train: DictConfig) -> int:
    """Optional execution limit, independent of total_steps' LR schedule."""
    stop = train.get("stop_after_steps", None)
    if stop is None:
        return int(train.total_steps)
    if (
        isinstance(stop, bool)
        or not isinstance(stop, int)
        or (not 1 <= stop <= int(train.total_steps))
    ):
        raise ValueError(
            "train.stop_after_steps must be null or an integer in [1, total_steps]"
        )
    return stop


def representation_blocks(name: str) -> tuple[tuple[int, int, int], ...]:
    if name not in REPRESENTATION_PRESETS:
        raise ValueError(
            f"Unknown fixed representation; expected one of {tuple(REPRESENTATION_PRESETS)}, got {name!r}"
        )
    return REPRESENTATION_PRESETS[name]


def _load_config_tree(config_path: Path, stack: tuple[Path, ...] = ()) -> DictConfig:
    if config_path in stack:
        chain = " -> ".join((str(path) for path in (*stack, config_path)))
        raise ValueError(f"Cyclic config inheritance: {chain}")
    config = OmegaConf.load(config_path)
    base_value = config.get("_base_", None)
    if base_value is not None:
        base_path = Path(str(base_value)).expanduser()
        if not base_path.is_absolute():
            base_path = config_path.parent / base_path
        base = _load_config_tree(base_path.resolve(), (*stack, config_path))
        del config["_base_"]
        config = OmegaConf.merge(base, config)
    return config


def resolve_path(value: str | Path | None, *, must_exist: bool = False) -> Path | None:
    if value is None or str(value).lower() in {"", "none", "null"}:
        return None
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = REPOSITORY_ROOT / path
    path = path.resolve()
    if must_exist and (not path.exists()):
        raise FileNotFoundError(path)
    return path


def config_to_container(config: DictConfig) -> dict[str, Any]:
    result = OmegaConf.to_container(config, resolve=True)
    assert isinstance(result, dict)
    result.pop("_config_path", None)
    result.pop("_repository_root", None)
    return result


def save_resolved_config(config: DictConfig, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    OmegaConf.save(
        config=OmegaConf.create(config_to_container(config)), f=temporary, resolve=True
    )
    temporary.replace(destination)


def dump_json_atomic(payload: Any, destination: Path, *, indent: int = 2) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=indent, ensure_ascii=False)
        handle.write("\n")
    temporary.replace(destination)


def canonical_focal_values(config: DictConfig) -> tuple[float, ...]:
    decoder = (
        config.model.camera_estimator.decoder
        if "camera_estimator" in config.model
        else config.model.decoder
    )
    axes = int(decoder.focal_axes)
    override = decoder.canonical_focal_px
    if override is None:
        path = resolve_path(config.data.focal_stats, must_exist=True)
        with path.open("r", encoding="utf-8") as handle:
            statistics = json.load(handle)
        if axes == 1:
            raw = statistics["mean_processed_focal_px"]
        else:
            raw = statistics["mean_processed_focal_xy_px"]
    else:
        raw = override
    if isinstance(raw, (int, float)):
        values = (float(raw),) * axes
    else:
        values = tuple((float(item) for item in raw))
    if len(values) != axes or any((value <= 0.0 for value in values)):
        raise ValueError(
            f"Expected {axes} positive canonical focal values, got {values}"
        )
    return values


def load_config(path, overrides=()):
    config_path = Path(path).expanduser().resolve()
    config = _load_config_tree(config_path)
    if overrides:
        config = OmegaConf.merge(config, OmegaConf.from_dotlist(list(overrides)))
    if config.experiment.get("name") is None:
        config.experiment.name = config_path.stem
    OmegaConf.resolve(config)
    config._config_path = str(config_path)
    config._repository_root = str(REPOSITORY_ROOT)
    return config


def load_reconstruction_config(path, overrides=()):
    config = load_config(path, overrides)
    model = config.model
    if model.reconstruction_architecture not in ("decoder_only", "encoder_decoder"):
        raise ValueError("Unknown reconstruction architecture")
    if model.reconstruction_variant not in (
        "rigidpe",
        "plucker",
        "prope",
        "rayrope",
        "urope",
        "scope",
        "ucpe",
        "sinusoidal",
        "rope2d",
    ):
        raise ValueError("Unknown reconstruction method")
    if (
        "rigidpe" in model
        and model.rigidpe.representation not in REPRESENTATION_PRESETS
    ):
        raise ValueError("Unknown representation")
    if (
        "num_heads" in model.decoder
        and model.decoder.embed_dim != model.decoder.num_heads * 64
    ):
        raise ValueError("Attention heads must have 64 channels")
    reconstruction_stop_step(config.train)
    return config
