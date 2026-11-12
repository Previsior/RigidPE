from __future__ import annotations
import argparse
import math
import os
from pathlib import Path
from typing import Any
import torch
from omegaconf import OmegaConf
from PIL import Image
from torch import nn
from rigidpe.data.rec import build_rayzer_benchmark_loader
from rigidpe.evaluate_c import amp_context, move_batch
from rigidpe.models import ReconstructionLoss, build_reconstruction_model
from rigidpe.models.rec import reconstruction_camera_inputs
from rigidpe.utils.checkpoint import load_checkpoint
from rigidpe.utils.config import (
    canonical_focal_values,
    dump_json_atomic,
    load_reconstruction_config,
    resolve_path,
)
from rigidpe.utils.distributed import (
    DistributedContext,
    barrier,
    cleanup_distributed,
    gather_objects,
    initialize_distributed,
    seed_everything,
)
from rigidpe.utils.metrics import (
    ReconstructionMetrics,
    camera_error_record,
    grouped_reconstruction_record,
    predicted_camera_scene_scale,
    summarize_camera_errors,
    summarize_reconstruction_records,
)


def _camera_metric_config(config):
    return OmegaConf.create(
        {
            "model": {
                "decoder": OmegaConf.to_container(
                    config.model.camera_estimator.decoder, resolve=True
                )
            },
            "loss": OmegaConf.to_container(config.loss.camera, resolve=True),
            "evaluation": OmegaConf.to_container(config.evaluation, resolve=True),
            "data": OmegaConf.to_container(config.data, resolve=True),
        }
    )


def _save_tensor_image(image: torch.Tensor, path: Path) -> None:
    array = (image.detach().float().clamp(0.0, 1.0) * 255.0).round().byte()
    array = array.permute(1, 2, 0).cpu().numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path, format="PNG", compress_level=4)


def _save_evaluation_images(
    target_prediction: torch.Tensor | None,
    batch: dict[str, Any],
    destination: Path,
    source_prediction: torch.Tensor | None = None,
) -> None:
    sample_id = str(batch["sample_id"][0])
    sample_directory = destination / sample_id
    source_indices = batch["source_indices"][0]
    for index, union_index in enumerate(source_indices):
        _save_tensor_image(
            batch["images"][0, int(union_index)],
            sample_directory / f"source_{index:02d}.png",
        )
        if source_prediction is not None:
            _save_tensor_image(
                source_prediction[0, index],
                sample_directory / f"source_{index:02d}_pred.png",
            )
    if target_prediction is not None:
        for index in range(target_prediction.shape[1]):
            status = "seen" if bool(batch["target_seen"][0, index]) else "novel"
            _save_tensor_image(
                batch["target_images"][0, index],
                sample_directory / f"target_{index:02d}_{status}_gt.png",
            )
            _save_tensor_image(
                target_prediction[0, index],
                sample_directory / f"target_{index:02d}_{status}_pred.png",
            )


def _gather_views(values: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    batch = values.shape[0]
    gather_indices = indices.reshape(
        batch, indices.shape[1], *[1] * (values.ndim - 2)
    ).expand(batch, indices.shape[1], *values.shape[2:])
    return torch.gather(values, 1, gather_indices)


def _evaluation_decode_indices(
    batch: dict[str, Any], reconstruction_views: str
) -> torch.Tensor:
    if reconstruction_views == "target":
        return batch["target_indices"]
    if reconstruction_views == "source":
        return batch["source_indices"]
    if reconstruction_views == "union":
        (batch_size, num_union_views) = batch["images"].shape[:2]
        return (
            torch.arange(
                num_union_views,
                device=batch["source_indices"].device,
                dtype=batch["source_indices"].dtype,
            )
            .unsqueeze(0)
            .expand(batch_size, -1)
        )
    raise ValueError(f"Unknown decoder view selection: {reconstruction_views!r}")


def _summarize_source_metrics(
    records: list[dict[str, list[float]]], *, detailed: bool = False
) -> dict[str, float]:
    result: dict[str, float] = {}
    count = 0
    for metric in ("psnr", "ssim", "lpips"):
        values = [value for record in records for value in record[metric]]
        if metric == "psnr":
            count = len(values)
        result[f"{metric}_source"] = (
            math.fsum(values) / len(values) if values else math.nan
        )
    if detailed:
        result["num_views_source"] = float(count)
    return result


@torch.inference_mode()
def run_reconstruction_evaluation(
    *,
    model: nn.Module,
    loss_function: ReconstructionLoss,
    metric_function: ReconstructionMetrics,
    loader,
    config,
    context: DistributedContext,
    step: int,
    subset: str,
    run_directory: Path,
    writer=None,
    decode_views: str | None = None,
) -> dict[str, float] | None:
    was_training = model.training
    loss_was_training = loss_function.training
    metric_was_training = metric_function.training
    model.eval()
    loss_function.eval()
    metric_function.eval()
    camera_config = _camera_metric_config(config)
    reconstruction_views = str(
        config.train.get("reconstruction_views", "target")
        if decode_views is None
        else decode_views
    ).lower()
    if reconstruction_views not in {"target", "source", "union"}:
        raise ValueError("decode_views must resolve to 'target', 'source', or 'union'")
    local_camera_records = []
    local_reconstruction_records = []
    local_source_reconstruction_records = []
    local_sample_losses = {
        "loss": 0.0,
        "loss_camera": 0.0,
        "loss_rotation": 0.0,
        "loss_translation": 0.0,
        "loss_focal": 0.0,
    }
    local_view_losses = {
        "loss_reconstruction": 0.0,
        "loss_l2": 0.0,
        "loss_perceptual": 0.0,
    }
    local_samples = 0
    local_scored_views = 0
    save_limit = math.ceil(
        int(config.evaluation.max_saved_samples) / context.world_size
    )
    image_root = run_directory / "eval" / "images" / f"{subset}_step_{step:07d}"
    for batch in loader:
        batch = move_batch(batch, context.device)
        decode_indices = _evaluation_decode_indices(batch, reconstruction_views)
        camera_inputs = reconstruction_camera_inputs(batch, config)
        with amp_context(config, context.device):
            prediction = model(
                batch["images"],
                batch["source_indices"],
                decode_indices,
                batch["num_union_views"],
                **camera_inputs,
            )
        target_prediction = None
        source_prediction = None
        if reconstruction_views == "union":
            decoded_images = prediction["images"]
            source_prediction = _gather_views(decoded_images, batch["source_indices"])
            prediction = dict(prediction)
            prediction["images"] = _gather_views(
                decoded_images, batch["target_indices"]
            )
            target_prediction = prediction["images"]
        elif reconstruction_views == "source":
            source_prediction = prediction["images"]
        else:
            target_prediction = prediction["images"]
        loss_target = batch
        if reconstruction_views == "source":
            source_images = _gather_views(batch["images"], batch["source_indices"])
            loss_target = dict(batch)
            loss_target["target_images"] = source_images
            scored_view_count = int(batch["num_source_views"].item())
        else:
            scored_view_count = int(batch["num_target_views"].item())
        losses = loss_function(prediction, loss_target, step=step)
        for key in local_sample_losses:
            local_sample_losses[key] += float(losses[key].detach())
        for key in local_view_losses:
            local_view_losses[key] += float(losses[key].detach()) * scored_view_count
        local_samples += 1
        local_scored_views += scored_view_count
        uses_gt_camera = prediction.get("uses_gt_camera", False)
        camera_target = (
            dict(batch, c2w=camera_inputs["gt_camera"]["c2w"])
            if uses_gt_camera
            else batch
        )
        camera_record = camera_error_record(
            prediction["camera"],
            camera_target,
            camera_config,
            normalize_target_rms=uses_gt_camera,
        )
        metric_camera = prediction.get("reconstruction_camera", prediction["camera"])
        camera_record["pred_scene_scale"] = (
            predicted_camera_scene_scale(metric_camera).cpu().flatten().tolist()
        )
        local_camera_records.append(camera_record)
        if target_prediction is not None:
            target_metrics = metric_function(
                target_prediction[0], batch["target_images"][0]
            )
            local_reconstruction_records.append(
                grouped_reconstruction_record(target_metrics, batch["target_seen"][0])
            )
        if source_prediction is not None:
            source_images = _gather_views(batch["images"], batch["source_indices"])
            local_source_reconstruction_records.append(
                metric_function(source_prediction[0], source_images[0])
            )
        if bool(config.evaluation.save_images) and local_samples <= save_limit:
            _save_evaluation_images(
                target_prediction,
                batch,
                image_root,
                source_prediction=source_prediction,
            )
    gathered = gather_objects(
        {
            "camera": local_camera_records,
            "reconstruction": local_reconstruction_records,
            "source_reconstruction": local_source_reconstruction_records,
            "sample_losses": local_sample_losses,
            "view_losses": local_view_losses,
            "samples": local_samples,
            "scored_views": local_scored_views,
        }
    )
    result = None
    if context.is_main:
        sample_count = sum((payload["samples"] for payload in gathered))
        scored_view_count = sum((payload["scored_views"] for payload in gathered))
        if sample_count == 0 or scored_view_count == 0:
            raise RuntimeError(f"Empty {subset} reconstruction evaluation")
        camera_records = [
            record for payload in gathered for record in payload["camera"]
        ]
        reconstruction_records = [
            record for payload in gathered for record in payload["reconstruction"]
        ]
        result = (
            summarize_reconstruction_records(
                reconstruction_records,
                detailed=bool(config.evaluation.get("detailed_metrics", False)),
            )
            if reconstruction_records
            else {}
        )
        source_reconstruction_records = [
            record
            for payload in gathered
            for record in payload["source_reconstruction"]
        ]
        if source_reconstruction_records:
            result.update(
                _summarize_source_metrics(
                    source_reconstruction_records,
                    detailed=bool(config.evaluation.get("detailed_metrics", False)),
                )
            )
        result.update(summarize_camera_errors(camera_records, camera_config))
        for key in local_sample_losses:
            result[key] = (
                sum((payload["sample_losses"][key] for payload in gathered))
                / sample_count
            )
        for key in local_view_losses:
            output_key = f"{key}_source" if reconstruction_views == "source" else key
            result[output_key] = (
                sum((payload["view_losses"][key] for payload in gathered))
                / scored_view_count
            )
        if bool(config.evaluation.get("detailed_metrics", False)):
            result["num_samples"] = float(sample_count)
            count_key = (
                "num_source_views"
                if reconstruction_views == "source"
                else "num_target_views"
            )
            result[count_key] = float(scored_view_count)
        payload = {
            "step": int(step),
            "subset": subset,
            "decode_views": reconstruction_views,
            "metrics": result,
        }
        dump_json_atomic(
            payload, run_directory / "eval" / f"{subset}_step_{step:07d}.json"
        )
        if writer is not None:
            for key, value in result.items():
                if math.isfinite(float(value)):
                    writer.add_scalar(f"test_{subset}/{key}", value, step)
            writer.flush()
        if reconstruction_views == "source":
            concise_keys = [
                "loss_reconstruction_source",
                "psnr_source",
                "ssim_source",
                "lpips_source",
                "mean_rre_deg",
            ]
        else:
            concise_keys = [
                "loss_reconstruction",
                "psnr_all",
                "ssim_all",
                "lpips_all",
                "mean_rre_deg",
            ]
            if "psnr_source" in result:
                concise_keys.append("psnr_source")
        concise = ", ".join((f"{key}={result[key]:.5g}" for key in concise_keys))
        print(f"[test:{subset}] step={step} {concise}", flush=True)
    barrier()
    if was_training:
        model.train()
    if loss_was_training:
        loss_function.train()
    if metric_was_training:
        metric_function.train()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the complete reconstruction model"
    )
    parser.add_argument("--config", default="configs/nvs/rigidpe_do_rec_dl3dv.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--subset", choices=("even", "random", "both"), default="even")
    parser.add_argument(
        "--decode-views",
        choices=("config", "target", "source", "union"),
        default="config",
        help="Views queried from the decoder. 'config' follows train.reconstruction_views from the supplied config.",
    )
    parser.add_argument("--set", nargs="*", default=[])
    args = parser.parse_args()
    config = load_reconstruction_config(args.config, args.set)
    context = initialize_distributed()
    seed_everything(int(config.experiment.seed), context.rank)
    model_config = OmegaConf.create(OmegaConf.to_container(config.model, resolve=True))
    model_config.camera_estimator.pretrained = False
    if (
        str(model_config.get("reconstruction_architecture", "encoder_decoder")).lower()
        == "decoder_only"
    ):
        model_config.decoder.pretrained = False
    else:
        model_config.encoder.pretrained = False
    model = build_reconstruction_model(model_config, canonical_focal_values(config)).to(
        context.device
    )
    weights_path = resolve_path(config.loss.perceptual.weights_path, must_exist=True)
    loss_function = ReconstructionLoss(config.loss, weights_path).to(context.device)
    metric_config = OmegaConf.create(
        OmegaConf.to_container(config.evaluation.metrics, resolve=True)
    )
    metric_config.torch_cache = str(resolve_path(metric_config.torch_cache))
    os.environ["TORCH_HOME"] = str(metric_config.torch_cache)
    metric_function = ReconstructionMetrics(metric_config).to(context.device)
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    step = load_checkpoint(checkpoint_path, model, None, context)
    if context.world_size > 1:
        model = nn.parallel.DistributedDataParallel(
            model,
            device_ids=[context.local_rank] if context.device.type == "cuda" else None,
            broadcast_buffers=False,
        )
    subsets = ("even", "random") if args.subset == "both" else (args.subset,)
    for subset in subsets:
        loader = build_rayzer_benchmark_loader(config, context, split=subset)
        output_subset = subset
        decode_views = None if args.decode_views == "config" else args.decode_views
        if decode_views is not None:
            output_subset = f"{output_subset}_decode_{decode_views}"
        run_reconstruction_evaluation(
            model=model,
            loss_function=loss_function,
            metric_function=metric_function,
            loader=loader,
            config=config,
            context=context,
            step=step,
            subset=output_subset,
            run_directory=checkpoint_path.parent.parent,
            decode_views=decode_views,
        )
    cleanup_distributed()


if __name__ == "__main__":
    main()
