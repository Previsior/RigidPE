from __future__ import annotations
from collections.abc import Iterable
from torch import nn


def uses_weight_decay(
    name: str,
    *,
    additional_no_decay_names: Iterable[str] = (),
    additional_no_decay_suffixes: Iterable[str] = (),
) -> bool:
    """Apply DINOv2's bias/norm/gamma rule plus explicit RigidPE exclusions."""
    lowered = name.lower()
    if name.endswith(".bias") or "norm" in lowered or "gamma" in lowered:
        return False
    if name in additional_no_decay_names:
        return False
    return not name.endswith(tuple(additional_no_decay_suffixes))


def split_weight_decay_parameters(
    model: nn.Module,
    *,
    additional_no_decay_names: Iterable[str] = (),
    additional_no_decay_suffixes: Iterable[str] = (),
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Split every trainable parameter exactly once into decay/no-decay lists."""
    no_decay_names = frozenset(additional_no_decay_names)
    no_decay_suffixes = tuple(additional_no_decay_suffixes)
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        destination = (
            decay
            if uses_weight_decay(
                name,
                additional_no_decay_names=no_decay_names,
                additional_no_decay_suffixes=no_decay_suffixes,
            )
            else no_decay
        )
        destination.append(parameter)
    trainable = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    assigned = decay + no_decay
    if len(assigned) != len(trainable) or len(
        {id(parameter) for parameter in assigned}
    ) != len(trainable):
        raise RuntimeError("Optimizer parameter grouping is incomplete or duplicated")
    return (decay, no_decay)
