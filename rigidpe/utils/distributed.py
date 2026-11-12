from __future__ import annotations
import os
import random
from dataclasses import dataclass
from datetime import timedelta
from typing import Any
import numpy as np
import torch
import torch.distributed as dist


@dataclass(frozen=True)
class DistributedContext:
    rank: int
    local_rank: int
    world_size: int
    device: torch.device

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def initialize_distributed() -> DistributedContext:
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        backend = "nccl"
    else:
        device = torch.device("cpu")
        backend = "gloo"
    if world_size > 1 and (not dist.is_initialized()):
        dist.init_process_group(backend=backend, timeout=timedelta(minutes=30))
    return DistributedContext(
        rank=rank, local_rank=local_rank, world_size=world_size, device=device
    )


def seed_everything(seed: int, rank: int = 0) -> None:
    rank_seed = int(seed) + int(rank) * 1000003
    random.seed(rank_seed)
    np.random.seed(rank_seed % 2**32)
    torch.manual_seed(rank_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(rank_seed)


def barrier() -> None:
    if dist.is_initialized():
        dist.barrier()


def reduce_scalar_dict(
    values: dict[str, float], device: torch.device, average: bool = True
) -> dict[str, float]:
    if not values:
        return {}
    keys = sorted(values)
    tensor = torch.tensor(
        [float(values[key]) for key in keys], dtype=torch.float64, device=device
    )
    if dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        if average:
            tensor /= dist.get_world_size()
    return {key: float(value) for (key, value) in zip(keys, tensor.cpu().tolist())}


def reduce_max(value: float, device: torch.device) -> float:
    tensor = torch.tensor(float(value), dtype=torch.float64, device=device)
    if dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return float(tensor.item())


def gather_objects(value: Any) -> list[Any]:
    if not dist.is_initialized():
        return [value]
    gathered: list[Any] = [None for _ in range(dist.get_world_size())]
    dist.all_gather_object(gathered, value)
    return gathered


def cleanup_distributed() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()
