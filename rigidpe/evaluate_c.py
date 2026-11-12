from __future__ import annotations
import argparse
import hashlib
from contextlib import nullcontext
from pathlib import Path
from typing import Any
import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn
from rigidpe.data.re10k import build_evaluation_loader
from rigidpe.models import CameraLoss, build_camera_estimator
from rigidpe.utils.checkpoint import load_checkpoint
from rigidpe.utils.config import canonical_focal_values, dump_json_atomic, load_config
from rigidpe.utils.distributed import (
    DistributedContext,
    barrier,
    cleanup_distributed,
    gather_objects,
    initialize_distributed,
    seed_everything,
)
from rigidpe.utils.metrics import camera_error_record, summarize_camera_errors


def move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device=device, non_blocking=True)
        if torch.is_tensor(value)
        else value
        for (key, value) in batch.items()
    }


def amp_context(config: DictConfig, device: torch.device):
    name = str(config.train.amp_dtype).lower()
    if name in {"none", "float32", "fp32"}:
        return nullcontext()
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported train.amp_dtype: {name}")
    dtype = mapping[name]
    if device.type == "cpu" and dtype == torch.float16:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


def _order_sensitivity_enabled(config: DictConfig) -> bool:
    setting = config.evaluation.get("order_sensitivity", None)
    return setting is not None and bool(setting.enabled)


def _view_permutations(
    batch: dict[str, Any], config: DictConfig, permutation_index: int
) -> torch.Tensor:
    images = batch["images"]
    (batch_size, num_views) = images.shape[:2]
    sample_ids = batch.get(
        "sample_id", batch.get("scene_name", list(range(batch_size)))
    )
    if isinstance(sample_ids, str):
        sample_ids = [sample_ids]
    permutations = []
    base_seed = int(config.evaluation.order_sensitivity.seed)
    identity = torch.arange(num_views)
    for batch_index in range(batch_size):
        sample_id = str(sample_ids[batch_index])
        digest = hashlib.sha256(
            f"{base_seed}:{permutation_index}:{sample_id}".encode("utf-8")
        ).digest()
        generator = torch.Generator(device="cpu")
        generator.manual_seed(
            int.from_bytes(digest[:8], byteorder="little", signed=False) % (2**63 - 1)
        )
        permutation = torch.randperm(num_views, generator=generator)
        if torch.equal(permutation, identity):
            permutation = identity.roll(1)
        permutations.append(permutation)
    return torch.stack(permutations).to(device=images.device)


def _permute_view_tensor(
    value: torch.Tensor, permutations: torch.Tensor
) -> torch.Tensor:
    (batch_size, num_views) = permutations.shape
    if value.shape[:2] != (batch_size, num_views):
        raise ValueError(
            f"Cannot apply [B,N]={tuple(permutations.shape)} view permutation to {tuple(value.shape)}"
        )
    index = permutations.reshape(batch_size, num_views, *[1] * (value.ndim - 2))
    return torch.gather(value, dim=1, index=index.expand_as(value))


def _align_permuted_prediction(
    prediction: dict[str, torch.Tensor], permutations: torch.Tensor
) -> dict[str, torch.Tensor]:
    inverse = torch.argsort(permutations, dim=1)
    return {
        key: _permute_view_tensor(value, inverse) for (key, value) in prediction.items()
    }


@torch.inference_mode()
def run_evaluation(
    *,
    model: nn.Module,
    loss_function: CameraLoss,
    loader,
    config: DictConfig,
    context: DistributedContext,
    step: int,
    subset: str,
    run_directory: Path,
    writer=None,
) -> dict[str, float] | None:
    was_training = model.training
    model.eval()
    local_records = []
    local_order_records = []
    order_enabled = _order_sensitivity_enabled(config)
    num_order_permutations = (
        int(config.evaluation.order_sensitivity.num_permutations)
        if order_enabled
        else 0
    )
    local_loss_sums = {
        "loss": 0.0,
        "loss_rotation": 0.0,
        "loss_translation": 0.0,
        "loss_focal": 0.0,
    }
    local_count = 0
    for batch in loader:
        batch = move_batch(batch, context.device)
        with amp_context(config, context.device):
            prediction = model(batch["images"])["camera"]
        losses = loss_function(prediction, batch)
        for key in local_loss_sums:
            local_loss_sums[key] += float(losses[key].detach())
        local_count += int(batch["images"].shape[0])
        local_records.append(
            {
                "errors": camera_error_record(prediction, batch, config),
                "num_views": int(batch["num_views"].reshape(-1)[0]),
            }
        )
        if order_enabled:
            reference = {"c2w": prediction["c2w"], "focal": prediction["focal"]}
            for permutation_index in range(num_order_permutations):
                permutations = _view_permutations(batch, config, permutation_index)
                permuted_images = _permute_view_tensor(batch["images"], permutations)
                with amp_context(config, context.device):
                    permuted_prediction = model(permuted_images)["camera"]
                aligned_prediction = _align_permuted_prediction(
                    permuted_prediction, permutations
                )
                local_order_records.append(
                    {
                        "errors": camera_error_record(
                            aligned_prediction,
                            reference,
                            config,
                            normalize_target_rms=True,
                        ),
                        "num_views": int(batch["num_views"].reshape(-1)[0]),
                    }
                )
    gathered = gather_objects(
        {
            "records": local_records,
            "order_records": local_order_records,
            "loss_sums": local_loss_sums,
            "count": local_count,
        }
    )
    result = None
    if context.is_main:
        records = [record for payload in gathered for record in payload["records"]]
        total_count = sum((int(payload["count"]) for payload in gathered))
        if total_count == 0:
            raise RuntimeError("Evaluation manifest produced no samples")
        result = summarize_camera_errors(
            [record["errors"] for record in records], config
        )
        for key in local_loss_sums:
            result[key] = (
                sum((float(payload["loss_sums"][key]) for payload in gathered))
                / total_count
            )
        breakdown: dict[str, dict[str, dict[str, float]]] = {"by_num_views": {}}
        for num_views in sorted({record["num_views"] for record in records}):
            group = [
                record["errors"]
                for record in records
                if record["num_views"] == num_views
            ]
            breakdown["by_num_views"][str(num_views)] = summarize_camera_errors(
                group, config
            )
        order_result = None
        if order_enabled:
            order_records = [
                record for payload in gathered for record in payload["order_records"]
            ]
            if not order_records:
                raise RuntimeError("Order-sensitivity evaluation produced no samples")
            order_result = summarize_camera_errors(
                [record["errors"] for record in order_records], config
            )
            breakdown["order_sensitivity_by_num_views"] = {}
            for num_views in sorted({record["num_views"] for record in order_records}):
                group = [
                    record["errors"]
                    for record in order_records
                    if record["num_views"] == num_views
                ]
                breakdown["order_sensitivity_by_num_views"][str(num_views)] = (
                    summarize_camera_errors(group, config)
                )
        payload = {
            "step": int(step),
            "subset": subset,
            "metrics": result,
            "order_sensitivity": order_result,
            "breakdown": breakdown,
        }
        destination = run_directory / "eval" / f"{subset}_step_{step:07d}.json"
        dump_json_atomic(payload, destination)
        if writer is not None:
            for key, value in result.items():
                writer.add_scalar(f"test/{key}", value, step)
            core_keys = (
                "mean_rre_deg",
                "mean_rte_angle_deg",
                "mean_rte_vector",
                "mean_ate",
                "mean_focal_relative",
            )
            if bool(config.evaluation.get("detailed_metrics", False)):
                core_keys = (*core_keys, "pose_auc_at_30deg")
            for group_name, values in breakdown["by_num_views"].items():
                for key in core_keys:
                    writer.add_scalar(
                        f"test_by_views/N{group_name}/{key}", values[key], step
                    )
            if order_result is not None:
                for key, value in order_result.items():
                    writer.add_scalar(f"test_order_sensitivity/{key}", value, step)
                for group_name, values in breakdown[
                    "order_sensitivity_by_num_views"
                ].items():
                    for key in core_keys:
                        writer.add_scalar(
                            f"test_order_sensitivity_by_views/N{group_name}/{key}",
                            values[key],
                            step,
                        )
            writer.flush()
        concise = ", ".join(
            (
                f"{key}={result[key]:.5g}"
                for key in (
                    "loss",
                    "mean_rre_deg",
                    "mean_rte_angle_deg",
                    "mean_ate",
                    "mean_focal_relative",
                )
            )
        )
        if order_result is not None:
            concise += f", order_R={order_result['mean_rre_deg']:.5g}, order_t={order_result['mean_rte_vector']:.5g}, order_f={order_result['mean_focal_relative']:.5g}"
        print(f"[test:{subset}] step={step} {concise}", flush=True)
    barrier()
    if was_training:
        model.train()
    return result


def canonical_focal_from_config(config: DictConfig) -> tuple[float, ...]:
    return canonical_focal_values(config)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate an RigidPE checkpoint on its immutable test manifest."
    )
    parser.add_argument(
        "--config", default="configs/camera/rigidpe_local_camera_dl3dv.yaml"
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--subset", choices=("proxy", "full"), default="full")
    parser.add_argument("--set", nargs="*", default=[])
    args = parser.parse_args()
    config = load_config(args.config, args.set)
    context = initialize_distributed()
    seed_everything(int(config.experiment.seed), context.rank)
    model_config = OmegaConf.create(OmegaConf.to_container(config.model, resolve=True))
    model_config.pretrained = False
    model = build_camera_estimator(
        model_config, canonical_focal_from_config(config)
    ).to(context.device)
    loss_function = CameraLoss(config.loss).to(context.device)
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    step = load_checkpoint(checkpoint_path, model, None, context)
    if context.world_size > 1:
        model = nn.parallel.DistributedDataParallel(
            model,
            device_ids=[context.local_rank] if context.device.type == "cuda" else None,
            broadcast_buffers=False,
        )
    loader = build_evaluation_loader(config, context, proxy=args.subset == "proxy")
    run_evaluation(
        model=model,
        loss_function=loss_function,
        loader=loader,
        config=config,
        context=context,
        step=step,
        subset=args.subset,
        run_directory=checkpoint_path.parent.parent,
    )
    cleanup_distributed()


if __name__ == "__main__":
    main()
