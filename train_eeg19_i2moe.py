#!/usr/bin/env python3
"""Train a five-region, seven-expert EEG adaptation of I2MoE.

This is a single-process/single-GPU trainer.  It uses only raw EEG channels
0..18 and never constructs ECG or EMG signals.  Five anatomical regions are
treated as modalities, producing five uniqueness experts plus one global
synergy and one global redundancy expert.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import time
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader, Subset, SubsetRandomSampler

from i2moe_eeg.data import (
    DEFAULT_CSV_PATH,
    DEFAULT_DATA_ROOT,
    DEFAULT_STORED_PREFIX,
    EEG19NpyDataset,
    load_manifest,
    preflight_dataset,
    sampled_indices,
    sampling_plan,
)
from i2moe_eeg.losses import (
    MulticlassFocalLoss,
    interaction_losses,
    router_statistics,
    task_loss,
)
from i2moe_eeg.metrics import (
    binary_metrics,
    interaction_weight_metrics,
)
from i2moe_eeg.model import (
    EEGRegionI2MoE,
    REGION_ENCODER_NAME,
    REGION_ENCODER_WEIGHTS,
    REGION_RESIZE_MODE,
    REGION_STEM_TRANSFER,
    REGION_TOKENIZATION,
)
from i2moe_eeg.regions import EXPERT_NAMES, NUM_INTERACTION_EXPERTS, region_metadata
from i2moe_eeg.utils import (
    atomic_torch_save,
    atomic_write_json,
    atomic_write_jsonl,
    capture_rng_state,
    json_ready,
    load_json,
    restore_rng_state,
    set_seed,
)


MODEL_NAME = "eeg19_region_i2moe_effnetv2s_7expert"
DEFAULT_OUTPUT_DIR = (
    "/mnt/storage_nvme1/czb-temp/I2MOE/"
    "eeg19_region_i2moe_effnetv2s_7expert_bs32_lr0.0005_e20/seed42"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv-path", default=DEFAULT_CSV_PATH)
    parser.add_argument("--stored-prefix", default=DEFAULT_STORED_PREFIX)
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--target-samples", type=int, default=2000)
    parser.add_argument("--eeg-scale-divisor", type=float, default=1e-3)
    parser.add_argument(
        "--strict-patient-disjoint",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Reject the current split if parent-directory subject IDs overlap. "
            "Disabled by default to preserve the existing baseline split."
        ),
    )

    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--samples-per-epoch", type=int, default=580_000)
    parser.add_argument("--ratio", type=int, default=30)
    parser.add_argument(
        "--sampling",
        choices=("match_cam", "exact_ratio", "natural"),
        default="match_cam",
    )
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--task-loss", choices=("focal", "cross_entropy"), default="focal")
    parser.add_argument("--focal-alpha", type=float, default=0.85)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--interaction-loss-weight", type=float, default=0.01)
    parser.add_argument("--triplet-margin", type=float, default=1.0)

    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-patches", type=int, default=7)
    parser.add_argument("--temporal-pool", type=int, default=10)
    parser.add_argument(
        "--region-encoder", choices=(REGION_ENCODER_NAME,), default=REGION_ENCODER_NAME
    )
    parser.add_argument("--region-resize-height", type=int, default=32)
    parser.add_argument(
        "--pretrained",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=f"Use {REGION_ENCODER_WEIGHTS} for all five EfficientNetV2-S encoders.",
    )
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--fusion-layers", type=int, default=2)
    parser.add_argument("--feedforward-multiplier", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--router-hidden-dim", type=int, default=128)
    parser.add_argument("--router-layers", type=int, default=2)
    parser.add_argument("--router-dropout", type=float, default=0.5)
    parser.add_argument("--router-temperature", type=float, default=2.0)
    parser.add_argument("--replacement-std", type=float, default=1.0)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="FP32 is the default comparison protocol.",
    )
    parser.add_argument(
        "--deterministic", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument(
        "--allow-multiple-visible-gpus",
        action="store_true",
        help="Still uses cuda:0, but bypasses the one-visible-GPU launch guard.",
    )
    parser.add_argument("--resume", default="")
    parser.add_argument("--max-steps-per-epoch", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=0)
    parser.add_argument("--log-interval", type=int, default=25)
    parser.add_argument("--val-log-interval", type=int, default=200)
    parser.add_argument("--preflight-samples", type=int, default=8)
    parser.add_argument("--threshold-start", type=float, default=0.05)
    parser.add_argument("--threshold-end", type=float, default=0.95)
    parser.add_argument("--threshold-step", type=float, default=0.05)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a real-data forward/backward check and exit without writing a run.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    positive_integer_fields = (
        "epochs",
        "batch_size",
        "eval_batch_size",
        "target_samples",
        "hidden_dim",
        "num_patches",
        "temporal_pool",
        "region_resize_height",
        "num_heads",
        "fusion_layers",
        "feedforward_multiplier",
        "router_hidden_dim",
        "router_layers",
    )
    invalid = [name for name in positive_integer_fields if int(getattr(args, name)) <= 0]
    if invalid:
        raise ValueError(f"These values must be positive: {invalid}.")
    if args.num_workers < 0 or args.samples_per_epoch < 0 or args.ratio < 0:
        raise ValueError("num_workers, samples_per_epoch and ratio must be non-negative.")
    if args.lr <= 0 or args.weight_decay < 0:
        raise ValueError("lr must be positive and weight_decay non-negative.")
    if args.interaction_loss_weight < 0:
        raise ValueError("interaction_loss_weight must be non-negative.")
    if args.threshold_step <= 0 or args.threshold_end < args.threshold_start:
        raise ValueError("Invalid validation threshold grid.")
    if args.max_steps_per_epoch < 0 or args.max_val_samples < 0:
        raise ValueError("Debug limits must be non-negative.")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("This trainer intentionally supports only one process/GPU per run.")


def initialize_device(args: argparse.Namespace) -> torch.device:
    if args.device == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but CUDA is unavailable.")
    visible = torch.cuda.device_count()
    if visible != 1 and not args.allow_multiple_visible_gpus:
        raise RuntimeError(
            "Single-GPU contract requires exactly one visible CUDA device; "
            f"torch sees {visible}. Launch with CUDA_VISIBLE_DEVICES=<one GPU>."
        )
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    return device


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def semantic_config(args: argparse.Namespace, manifest_sha256: str) -> dict[str, Any]:
    keys = (
        "stored_prefix",
        "data_root",
        "target_samples",
        "eeg_scale_divisor",
        "strict_patient_disjoint",
        "batch_size",
        "eval_batch_size",
        "num_workers",
        "samples_per_epoch",
        "ratio",
        "sampling",
        "lr",
        "weight_decay",
        "task_loss",
        "focal_alpha",
        "focal_gamma",
        "interaction_loss_weight",
        "triplet_margin",
        "hidden_dim",
        "num_patches",
        "temporal_pool",
        "region_encoder",
        "region_resize_height",
        "pretrained",
        "num_heads",
        "fusion_layers",
        "feedforward_multiplier",
        "dropout",
        "router_hidden_dim",
        "router_layers",
        "router_dropout",
        "router_temperature",
        "replacement_std",
        "seed",
        "device",
        "amp",
        "deterministic",
        "max_steps_per_epoch",
        "max_val_samples",
        "threshold_start",
        "threshold_end",
        "threshold_step",
    )
    config = {key: getattr(args, key) for key in keys}
    config.update(
        {
            "model": MODEL_NAME,
            "csv_path": os.path.realpath(args.csv_path),
            "csv_sha256": manifest_sha256,
            "data_root": os.path.realpath(args.data_root),
            "world_size": 1,
            "epochs": int(args.epochs),
            "region_contract": region_metadata(),
            "region_encoder_weights": (
                REGION_ENCODER_WEIGHTS if args.pretrained else None
            ),
            "region_encoder_stem_transfer": REGION_STEM_TRANSFER,
            "region_resize_mode": REGION_RESIZE_MODE,
            "region_tokenization": REGION_TOKENIZATION,
            "torchvision_version": torchvision.__version__,
        }
    )
    return config


def build_model(args: argparse.Namespace) -> EEGRegionI2MoE:
    return EEGRegionI2MoE(
        hidden_dim=args.hidden_dim,
        num_patches=args.num_patches,
        temporal_pool=args.temporal_pool,
        region_resize_height=args.region_resize_height,
        pretrained=args.pretrained,
        num_heads=args.num_heads,
        fusion_layers=args.fusion_layers,
        feedforward_multiplier=args.feedforward_multiplier,
        dropout=args.dropout,
        router_hidden_dim=args.router_hidden_dim,
        router_layers=args.router_layers,
        router_dropout=args.router_dropout,
        router_temperature=args.router_temperature,
        replacement_std=args.replacement_std,
    )


def make_loader(
    dataset: torch.utils.data.Dataset,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    sampler: Optional[SubsetRandomSampler] = None,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=False,
        drop_last=False,
    )


def threshold_grid(args: argparse.Namespace) -> np.ndarray:
    count = int(
        math.floor((args.threshold_end - args.threshold_start) / args.threshold_step + 1e-8)
    )
    return np.asarray(
        [args.threshold_start + index * args.threshold_step for index in range(count + 1)],
        dtype=np.float64,
    )


def train_one_epoch(
    model: EEGRegionI2MoE,
    dataset: EEG19NpyDataset,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    focal: MulticlassFocalLoss,
    args: argparse.Namespace,
    device: torch.device,
    epoch: int,
) -> dict[str, Any]:
    indices, sample_stats = sampled_indices(
        dataset.labels,
        args.samples_per_epoch,
        args.ratio,
        args.sampling,
        args.batch_size,
        args.seed,
        epoch,
    )
    sampler_generator = torch.Generator()
    sampler_generator.manual_seed(args.seed + epoch * 10_000)
    sampler = SubsetRandomSampler(indices.tolist(), generator=sampler_generator)
    loader = make_loader(dataset, args.batch_size, args.num_workers, device, sampler)

    model.train()
    sums: dict[str, float] = {
        "total_loss": 0.0,
        "task_loss": 0.0,
        "interaction_loss": 0.0,
        "correct": 0.0,
    }
    component_sums = {name: 0.0 for name in EXPERT_NAMES}
    router_sums = {"entropy": 0.0, "maximum_weight": 0.0, "minimum_weight": 0.0}
    seen = 0
    step_count = 0
    started = time.monotonic()
    total_steps = len(loader)
    if args.max_steps_per_epoch:
        total_steps = min(total_steps, args.max_steps_per_epoch)

    for step, (eeg, labels) in enumerate(loader, start=1):
        if args.max_steps_per_epoch and step > args.max_steps_per_epoch:
            break
        eeg = eeg.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).long()
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(
            device_type=device.type,
            enabled=args.amp and device.type == "cuda",
        ):
            output = model(eeg, compute_interactions=True)
            if output.view_logits is None:
                raise RuntimeError("Training forward did not return interaction views.")
            current_task_loss = task_loss(output.logits, labels, args.task_loss, focal)
            current_interaction_loss, components = interaction_losses(
                output.view_logits, triplet_margin=args.triplet_margin
            )
            total_loss = (
                current_task_loss
                + args.interaction_loss_weight * current_interaction_loss
            )
        if not bool(torch.isfinite(total_loss)):
            raise FloatingPointError(
                f"Non-finite loss at seed={args.seed}, epoch={epoch}, step={step}: "
                f"task={current_task_loss.item()}, interaction={current_interaction_loss.item()}."
            )
        scaler.scale(total_loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch = int(labels.numel())
        seen += batch
        step_count += 1
        sums["total_loss"] += float(total_loss.detach()) * batch
        sums["task_loss"] += float(current_task_loss.detach()) * batch
        sums["interaction_loss"] += float(current_interaction_loss.detach()) * batch
        sums["correct"] += float((output.logits.argmax(dim=1) == labels).sum())
        for name, value in components.items():
            component_sums[name] += float(value.detach()) * batch
        current_router = router_statistics(output.interaction_weights.detach())
        for name in router_sums:
            router_sums[name] += float(current_router[name]) * batch

        if step == 1 or step % args.log_interval == 0 or step == total_steps:
            elapsed = max(time.monotonic() - started, 1e-9)
            rate = seen / elapsed
            remaining = max(total_steps - step, 0) * (elapsed / step)
            print(
                f"TRAIN model={MODEL_NAME} seed={args.seed} epoch={epoch}/{args.epochs} "
                f"step={step}/{total_steps} samples={seen} rate={rate:.1f}/s "
                f"eta={remaining:.1f}s total_loss={sums['total_loss']/seen:.6f} "
                f"task_loss={sums['task_loss']/seen:.6f} "
                f"interaction_loss={sums['interaction_loss']/seen:.6f}",
                flush=True,
            )

    if seen == 0:
        raise RuntimeError("Training loader produced no samples.")
    return {
        "samples": seen,
        "steps": step_count,
        "sampling": sample_stats,
        "loss": sums["total_loss"] / seen,
        "task_loss": sums["task_loss"] / seen,
        "interaction_loss": sums["interaction_loss"] / seen,
        "interaction_components": {
            name: value / seen for name, value in component_sums.items()
        },
        "accuracy": sums["correct"] / seen,
        "router": {name: value / seen for name, value in router_sums.items()},
        "seconds": time.monotonic() - started,
    }


@torch.no_grad()
def evaluate(
    model: EEGRegionI2MoE,
    dataset: EEG19NpyDataset,
    focal: MulticlassFocalLoss,
    args: argparse.Namespace,
    device: torch.device,
    epoch: int,
) -> dict[str, Any]:
    evaluation_dataset: torch.utils.data.Dataset = dataset
    if args.max_val_samples:
        evaluation_dataset = Subset(dataset, range(min(args.max_val_samples, len(dataset))))
    loader = make_loader(
        evaluation_dataset, args.eval_batch_size, args.num_workers, device, sampler=None
    )
    model.eval()
    labels_parts: list[np.ndarray] = []
    probability_parts: list[np.ndarray] = []
    expert_probability_parts: list[np.ndarray] = []
    weight_parts: list[np.ndarray] = []
    loss_sum = 0.0
    seen = 0
    started = time.monotonic()

    for step, (eeg, labels) in enumerate(loader, start=1):
        eeg = eeg.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).long()
        with torch.amp.autocast(
            device_type=device.type,
            enabled=args.amp and device.type == "cuda",
        ):
            output = model(eeg, compute_interactions=False)
            current_loss = task_loss(output.logits, labels, args.task_loss, focal)
        batch = int(labels.numel())
        seen += batch
        loss_sum += float(current_loss) * batch
        labels_parts.append(labels.cpu().numpy())
        probability_parts.append(torch.softmax(output.logits, dim=1)[:, 1].cpu().numpy())
        expert_probability_parts.append(
            torch.softmax(output.expert_logits, dim=2)[:, :, 1].cpu().numpy()
        )
        weight_parts.append(output.interaction_weights.cpu().numpy())
        if (
            step == 1
            or step % args.val_log_interval == 0
            or step == len(loader)
        ):
            elapsed = max(time.monotonic() - started, 1e-9)
            remaining = max(len(loader) - step, 0) * (elapsed / step)
            print(
                f"VAL model={MODEL_NAME} seed={args.seed} epoch={epoch}/{args.epochs} "
                f"step={step}/{len(loader)} samples={seen} eta={remaining:.1f}s",
                flush=True,
            )

    labels_array = np.concatenate(labels_parts)
    probabilities = np.concatenate(probability_parts)
    expert_probabilities = np.concatenate(expert_probability_parts)
    weights = np.concatenate(weight_parts)
    thresholds = threshold_grid(args)
    metrics = binary_metrics(labels_array, probabilities, thresholds)
    metrics.update(
        {
            "loss": loss_sum / seen,
            "seconds": time.monotonic() - started,
            "interaction_weights": interaction_weight_metrics(weights, labels_array),
            "expert_metrics": {
                name: binary_metrics(
                    labels_array, expert_probabilities[:, index], thresholds
                )
                for index, name in enumerate(EXPERT_NAMES)
            },
            "interaction_forward_used": False,
            "selection_metric": "auprc",
            "split": "Val",
        }
    )
    return metrics


def smoke_test(
    model: EEGRegionI2MoE,
    dataset: EEG19NpyDataset,
    focal: MulticlassFocalLoss,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    selected = []
    for target in (0, 1):
        matches = np.flatnonzero(dataset.labels == target)
        if not len(matches):
            raise RuntimeError(f"Smoke test cannot find class {target}.")
        selected.append(int(matches[0]))
    eeg = torch.stack([dataset[index][0] for index in selected]).to(device)
    labels = torch.tensor([0, 1], dtype=torch.long, device=device)
    model.train()
    output = model(eeg, compute_interactions=True)
    assert output.view_logits is not None
    primary = task_loss(output.logits, labels, args.task_loss, focal)
    interaction, components = interaction_losses(
        output.view_logits, triplet_margin=args.triplet_margin
    )
    total = primary + args.interaction_loss_weight * interaction
    total.backward()
    missing_gradients = [
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and parameter.grad is None
    ]
    inference_before = torch.get_rng_state().clone()
    model.eval()
    with torch.no_grad():
        inference = model(eeg, compute_interactions=False)
    inference_after = torch.get_rng_state()
    torch_rng_unchanged = torch.equal(inference_before, inference_after)
    return {
        "input_shape": list(eeg.shape),
        "logits_shape": list(output.logits.shape),
        "expert_logits_shape": list(output.expert_logits.shape),
        "view_logits_shape": list(output.view_logits.shape),
        "weights_shape": list(output.interaction_weights.shape),
        "weights_row_sums": output.interaction_weights.sum(dim=1),
        "task_loss": primary,
        "interaction_loss": interaction,
        "interaction_components": components,
        "total_loss": total,
        "all_finite": bool(
            torch.isfinite(output.logits).all()
            and torch.isfinite(output.view_logits).all()
            and torch.isfinite(total)
        ),
        "missing_gradient_parameters": missing_gradients,
        "inference_shape": list(inference.logits.shape),
        "inference_did_not_consume_torch_rng": torch_rng_unchanged,
        "architecture": model.architecture_summary(),
    }


def validate_resume(
    checkpoint: dict[str, Any], current_config: dict[str, Any], args: argparse.Namespace
) -> int:
    required = ("model", "optimizer", "scaler", "rng_state", "config", "epoch")
    missing = [key for key in required if key not in checkpoint]
    if missing:
        raise ValueError(f"Resume checkpoint is missing: {missing}.")
    saved_config = checkpoint["config"]
    if not isinstance(saved_config, dict):
        raise ValueError("Resume checkpoint config is not a mapping.")
    saved_epochs = int(saved_config.get("epochs", -1))
    saved_without_epochs = {key: value for key, value in saved_config.items() if key != "epochs"}
    current_without_epochs = {
        key: value for key, value in current_config.items() if key != "epochs"
    }
    if saved_without_epochs != current_without_epochs:
        differing = sorted(
            key
            for key in set(saved_without_epochs) | set(current_without_epochs)
            if saved_without_epochs.get(key) != current_without_epochs.get(key)
        )
        raise ValueError(f"Resume configuration mismatch in fields: {differing}.")
    epoch = int(checkpoint["epoch"])
    if saved_epochs <= 0 or epoch <= 0 or epoch > saved_epochs:
        raise ValueError(
            f"Invalid resume epoch contract: epoch={epoch}, saved target={saved_epochs}."
        )
    if saved_epochs > args.epochs or epoch > args.epochs:
        raise ValueError(
            f"Cannot resume into a smaller target: checkpoint target/epoch="
            f"{saved_epochs}/{epoch}, requested={args.epochs}."
        )
    return epoch


def _json_equivalent(left: Any, right: Any) -> bool:
    return json_ready(left) == json_ready(right)


def _metrics_entries(path: Path, args: argparse.Namespace) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Malformed metrics.jsonl line {line_number}.") from exc
            if record.get("model") != MODEL_NAME or int(record.get("seed", -1)) != args.seed:
                raise RuntimeError(f"Foreign run record in metrics.jsonl line {line_number}.")
            epoch = int(record.get("epoch", -1))
            if epoch < 1 or epoch > args.epochs:
                raise RuntimeError(f"Out-of-range metrics epoch {epoch}.")
            entries.append(record)
    return entries


def _metrics_by_epoch(path: Path, args: argparse.Namespace) -> dict[int, dict[str, Any]]:
    records: dict[int, dict[str, Any]] = {}
    for record in _metrics_entries(path, args):
        epoch = int(record["epoch"])
        if epoch in records:
            raise RuntimeError(f"Duplicate metrics epoch {epoch}.")
        records[epoch] = record
    return records


def _validate_record_config(
    record: dict[str, Any], current_config: dict[str, Any], epoch: int
) -> None:
    observed = record.get("config")
    if not isinstance(observed, dict):
        raise RuntimeError(f"Metrics epoch {epoch} has no semantic config mapping.")
    observed_without_epochs = {key: value for key, value in observed.items() if key != "epochs"}
    current_without_epochs = {
        key: value for key, value in current_config.items() if key != "epochs"
    }
    if observed_without_epochs != current_without_epochs:
        raise RuntimeError(f"Metrics epoch {epoch} semantic configuration mismatch.")
    target = int(observed.get("epochs", -1))
    if target < epoch or target > int(current_config["epochs"]):
        raise RuntimeError(
            f"Metrics epoch {epoch} has invalid target epochs={target}."
        )


def _state_dict_schema(state: Any, label: str) -> dict[str, tuple[int, ...]]:
    if not isinstance(state, dict) or not state:
        raise RuntimeError(f"{label} has no non-empty model state.")
    invalid = [name for name, tensor in state.items() if not isinstance(tensor, torch.Tensor)]
    if invalid:
        raise RuntimeError(f"{label} has non-tensor model entries: {invalid[:5]}.")
    return {name: tuple(tensor.shape) for name, tensor in state.items()}


def _unequal_state_keys(left: dict[str, torch.Tensor], right: dict[str, torch.Tensor]) -> list[str]:
    if set(left) != set(right):
        return sorted(set(left) ^ set(right))
    return [name for name in left if not torch.equal(left[name], right[name])]


def _validate_best_payload(
    payload: dict[str, Any],
    expected_epoch: int,
    expected_score: float,
    expected_record: dict[str, Any],
    resume_model_schema: dict[str, tuple[int, ...]],
    args: argparse.Namespace,
) -> None:
    if (
        payload.get("model_name") != MODEL_NAME
        or int(payload.get("seed", -1)) != args.seed
        or int(payload.get("epoch", -1)) != expected_epoch
    ):
        raise RuntimeError("best_auprc.pt identity/epoch mismatch.")
    if not math.isclose(
        float(payload.get("best_auprc", float("nan"))),
        expected_score,
        rel_tol=0,
        abs_tol=1e-12,
    ):
        raise RuntimeError("best_auprc.pt value does not match metrics ledger.")
    if not _json_equivalent(payload.get("epoch_metrics"), expected_record):
        raise RuntimeError("best_auprc.pt epoch_metrics differs from the metrics ledger.")
    if not _json_equivalent(payload.get("config"), expected_record.get("config")):
        raise RuntimeError("best_auprc.pt config differs from the metrics ledger.")
    if _state_dict_schema(payload.get("model"), "best_auprc.pt") != resume_model_schema:
        raise RuntimeError("best_auprc.pt model schema differs from resume.pt.")


def _best_checkpoint_payload(checkpoint: dict[str, Any]) -> dict[str, Any]:
    """Keep best-model inference metadata without duplicating Adam/RNG state."""

    keys = (
        "model_name",
        "seed",
        "epoch",
        "model",
        "config",
        "args",
        "best_auprc",
        "best_epoch",
        "validation",
        "epoch_metrics",
    )
    missing = [key for key in keys if key not in checkpoint]
    if missing:
        raise RuntimeError(f"Cannot construct best checkpoint; missing: {missing}.")
    return {key: checkpoint[key] for key in keys}


def repair_or_validate_best(
    output_dir: Path,
    checkpoint: dict[str, Any],
    resumed_epoch: int,
    records: dict[int, dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    selected_epoch = max(
        records,
        key=lambda epoch: (float(records[epoch]["validation"]["auprc"]), epoch),
    )
    selected_score = float(records[selected_epoch]["validation"]["auprc"])
    if (
        int(checkpoint.get("best_epoch", -1)) != selected_epoch
        or not math.isclose(
            float(checkpoint.get("best_auprc", float("nan"))),
            selected_score,
            rel_tol=0,
            abs_tol=1e-12,
        )
    ):
        raise RuntimeError("resume.pt best metadata disagrees with the committed ledger.")

    resume_schema = _state_dict_schema(checkpoint.get("model"), "resume.pt")
    best_path = output_dir / "best_auprc.pt"
    valid = False
    if best_path.is_file() and best_path.stat().st_size:
        try:
            payload = torch.load(best_path, map_location="cpu", weights_only=False)
            _validate_best_payload(
                payload,
                selected_epoch,
                selected_score,
                records[selected_epoch],
                resume_schema,
                args,
            )
            if selected_epoch == resumed_epoch:
                unequal = _unequal_state_keys(payload["model"], checkpoint["model"])
                if unequal:
                    raise RuntimeError(
                        "Current-epoch best model differs from resume.pt: "
                        f"{unequal[:5]}."
                    )
            valid = True
        except Exception:
            valid = False

    if valid:
        return
    if selected_epoch == resumed_epoch:
        # resume.pt is the commit marker and contains the exact state needed to
        # repair a crash between committing resume and replacing the best file.
        atomic_torch_save(_best_checkpoint_payload(checkpoint), best_path)
        print(f"RESUME_REPAIRED_BEST epoch={selected_epoch}", flush=True)
        return
    raise RuntimeError(
        "The committed best epoch predates resume.pt, but best_auprc.pt is missing "
        "or invalid and cannot be reconstructed from the current model."
    )


def reconcile_committed_ledger(
    output_dir: Path,
    args: argparse.Namespace,
    current_config: dict[str, Any],
    checkpoint: dict[str, Any],
    committed_epoch: int,
) -> dict[int, dict[str, Any]]:
    """Treat resume.pt as commit marker and discard only an E+1 crash tail."""

    ledger_path = output_dir / "metrics.jsonl"
    if not ledger_path.is_file() or not ledger_path.stat().st_size:
        raise RuntimeError("resume.pt exists but metrics.jsonl is missing or empty.")
    entries = _metrics_entries(ledger_path, args)
    committed_records: dict[int, dict[str, Any]] = {}
    tail_started = False
    tail_count = 0
    expected_next = 1
    for record in entries:
        epoch = int(record["epoch"])
        _validate_record_config(record, current_config, epoch)
        if epoch <= committed_epoch:
            if tail_started:
                raise RuntimeError("Committed metrics appear after an uncommitted ledger tail.")
            if epoch != expected_next:
                raise RuntimeError(
                    f"Committed ledger is duplicated/out of order: expected epoch "
                    f"{expected_next}, found {epoch}."
                )
            committed_records[epoch] = record
            expected_next += 1
        else:
            tail_started = True
            if epoch != committed_epoch + 1:
                raise RuntimeError(
                    f"Only an epoch {committed_epoch + 1} crash tail may follow "
                    f"resume epoch {committed_epoch}; found {epoch}."
                )
            tail_count += 1
    if set(committed_records) != set(range(1, committed_epoch + 1)):
        raise RuntimeError("Committed metrics are not a complete 1..resume_epoch ledger.")
    if not _json_equivalent(
        checkpoint.get("epoch_metrics"), committed_records[committed_epoch]
    ):
        raise RuntimeError("resume.pt epoch_metrics differs from its committed ledger row.")
    if not _json_equivalent(
        checkpoint.get("config"), committed_records[committed_epoch].get("config")
    ):
        raise RuntimeError("resume.pt config differs from its committed ledger row.")

    repair_or_validate_best(
        output_dir, checkpoint, committed_epoch, committed_records, args
    )
    ordered = [committed_records[epoch] for epoch in sorted(committed_records)]
    atomic_write_jsonl(ledger_path, ordered)
    atomic_write_json(
        output_dir / "latest_metrics.json", committed_records[committed_epoch]
    )
    atomic_torch_save(checkpoint["model"], output_dir / "last_model.pt")
    if tail_count:
        print(
            f"RESUME_TRIMMED_UNCOMMITTED_METRICS rows={tail_count} "
            f"epoch={committed_epoch + 1}",
            flush=True,
        )
    return committed_records


def validate_completion(
    output_dir: Path,
    args: argparse.Namespace,
    current_config: dict[str, Any],
    committed_epoch: int,
) -> dict[str, Any]:
    if args.max_steps_per_epoch or args.max_val_samples:
        raise RuntimeError("Debug-truncated runs cannot be marked completed.")
    required_paths = {
        name: output_dir / name
        for name in (
            "metrics.jsonl",
            "latest_metrics.json",
            "resume.pt",
            "last_model.pt",
            "best_auprc.pt",
        )
    }
    missing = [name for name, path in required_paths.items() if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise RuntimeError(f"Cannot complete run; missing/empty files: {missing}.")
    entries = _metrics_entries(required_paths["metrics.jsonl"], args)
    records = _metrics_by_epoch(required_paths["metrics.jsonl"], args)
    expected_epochs = list(range(1, args.epochs + 1))
    if [int(record["epoch"]) for record in entries] != expected_epochs:
        raise RuntimeError("Metrics ledger must contain exactly one ordered row per epoch.")
    for epoch, record in records.items():
        _validate_record_config(record, current_config, epoch)
    latest = load_json(required_paths["latest_metrics.json"])
    if not _json_equivalent(latest, records[args.epochs]):
        raise RuntimeError("latest_metrics.json differs from the final ledger row.")
    if committed_epoch != args.epochs:
        raise RuntimeError(
            f"Resume checkpoint committed epoch={committed_epoch}, target={args.epochs}."
        )
    resume = torch.load(required_paths["resume.pt"], map_location="cpu", weights_only=False)
    if (
        int(resume.get("epoch", -1)) != args.epochs
        or resume.get("model_name") != MODEL_NAME
        or int(resume.get("seed", -1)) != args.seed
        or not _json_equivalent(resume.get("config"), current_config)
    ):
        raise RuntimeError("Final resume checkpoint identity/epoch/config mismatch.")
    if not _json_equivalent(resume.get("epoch_metrics"), records[args.epochs]):
        raise RuntimeError("resume.pt epoch_metrics differs from the final ledger row.")
    if not all(key in resume for key in ("model", "optimizer", "scaler", "rng_state")):
        raise RuntimeError("resume.pt lacks full continuation state.")
    resume_schema = _state_dict_schema(resume.get("model"), "resume.pt")
    last_state = torch.load(
        required_paths["last_model.pt"], map_location="cpu", weights_only=True
    )
    _state_dict_schema(last_state, "last_model.pt")
    unequal = _unequal_state_keys(last_state, resume["model"])
    if unequal:
        raise RuntimeError(f"last_model.pt differs from resume.pt: {unequal[:5]}.")
    best_epoch = max(
        records,
        key=lambda epoch: (float(records[epoch]["validation"]["auprc"]), epoch),
    )
    best = torch.load(required_paths["best_auprc.pt"], map_location="cpu", weights_only=False)
    expected_best = float(records[best_epoch]["validation"]["auprc"])
    _validate_best_payload(
        best,
        best_epoch,
        expected_best,
        records[best_epoch],
        resume_schema,
        args,
    )
    if (
        int(resume.get("best_epoch", -1)) != best_epoch
        or not math.isclose(
            float(resume.get("best_auprc", float("nan"))),
            expected_best,
            rel_tol=0,
            abs_tol=1e-12,
        )
    ):
        raise RuntimeError("resume.pt best metadata differs from the metrics ledger.")
    return {
        "metrics_epochs": sorted(records),
        "metrics_line_count": len(entries),
        "latest_epoch": int(latest["epoch"]),
        "committed_epoch": committed_epoch,
        "best_auprc_epoch": best_epoch,
        "best_auprc": expected_best,
        "selection_rule": "maximum validation AUPRC; ties choose latest epoch",
        "commit_marker": "resume.pt",
    }


def main() -> None:
    args = parse_args()
    validate_args(args)
    device = initialize_device(args)
    set_seed(args.seed, args.deterministic)

    manifest_sha256 = sha256_file(args.csv_path)
    manifest, manifest_summary = load_manifest(args.csv_path)
    overlap_audit = manifest_summary["inferred_parent_subject_audit"]
    if args.strict_patient_disjoint and int(overlap_audit["overlap_count"]) > 0:
        raise ValueError(
            "Parent-directory subject audit found Train/Val overlap: "
            f"{overlap_audit['overlap_ids']}."
        )
    train_set = EEG19NpyDataset(
        manifest,
        "Train",
        args.stored_prefix,
        args.data_root,
        target_samples=args.target_samples,
        eeg_scale_divisor=args.eeg_scale_divisor,
    )
    val_set = EEG19NpyDataset(
        manifest,
        "Val",
        args.stored_prefix,
        args.data_root,
        target_samples=args.target_samples,
        eeg_scale_divisor=args.eeg_scale_divisor,
    )
    del manifest
    manifest_summary["csv_sha256"] = manifest_sha256
    manifest_summary["train_preflight"] = preflight_dataset(
        train_set, args.preflight_samples
    )
    manifest_summary["val_preflight"] = preflight_dataset(val_set, args.preflight_samples)
    if int(manifest_summary["train_val_exact_path_overlap_rows"]) != 0:
        raise ValueError("Exact NPY paths overlap between Train and Val.")
    if int(overlap_audit["overlap_count"]) > 0:
        print(
            "WARNING inferred parent-directory subject overlap is present: "
            + ",".join(overlap_audit["overlap_ids"]),
            flush=True,
        )
    print("MANIFEST_JSON=" + json.dumps(json_ready(manifest_summary), sort_keys=True), flush=True)

    model = build_model(args).to(device)
    focal = MulticlassFocalLoss(args.focal_alpha, args.focal_gamma).to(device)
    if args.smoke_test:
        result = smoke_test(model, train_set, focal, args, device)
        print("SMOKE_TEST_JSON=" + json.dumps(json_ready(result), sort_keys=True), flush=True)
        return

    output_dir = Path(args.output_dir)
    artifacts = (
        "resume.pt",
        "last_model.pt",
        "best_auprc.pt",
        "metrics.jsonl",
        "completed.json",
    )
    if not args.resume and any((output_dir / name).exists() for name in artifacts):
        raise FileExistsError(
            f"Output directory already contains a run: {output_dir}. Use --resume or a new path."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    current_config = semantic_config(args, manifest_sha256)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=args.amp and device.type == "cuda"
    )

    resumed_epoch: Optional[int] = None
    start_epoch = 1
    best_auprc = -math.inf
    best_epoch = -1
    metrics_records: dict[int, dict[str, Any]] = {}
    if args.resume:
        resume_path = Path(args.resume)
        if resume_path.resolve() != (output_dir / "resume.pt").resolve():
            raise ValueError("--resume must be this output directory's resume.pt.")
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
        resumed_epoch = validate_resume(checkpoint, current_config, args)
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        restore_rng_state(checkpoint["rng_state"], device)
        start_epoch = resumed_epoch + 1
        best_auprc = float(checkpoint.get("best_auprc", -math.inf))
        best_epoch = int(checkpoint.get("best_epoch", -1))
        metrics_records = reconcile_committed_ledger(
            output_dir,
            args,
            current_config,
            checkpoint,
            resumed_epoch,
        )
        if (output_dir / "completed.json").exists() and resumed_epoch < args.epochs:
            (output_dir / "completed.json").unlink()

    atomic_write_json(output_dir / "args.json", vars(args))
    atomic_write_json(output_dir / "manifest_summary.json", manifest_summary)
    run_summary = {
        "model": MODEL_NAME,
        "seed": args.seed,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
            "cuda_runtime": torch.version.cuda,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "world_size": 1,
        "batch_size_per_process": args.batch_size,
        "global_batch_size": args.batch_size,
        "epochs": args.epochs,
        "architecture": model.architecture_summary(),
        "sampling_plan": sampling_plan(
            train_set.labels,
            args.samples_per_epoch,
            args.ratio,
            args.sampling,
            args.batch_size,
        ),
        "loss": {
            "task": args.task_loss,
            "focal_positive_alpha": args.focal_alpha,
            "focal_gamma": args.focal_gamma,
            "interaction": "I2MoE output-level triplet/cosine",
            "interaction_weight": args.interaction_loss_weight,
            "triplet_margin": args.triplet_margin,
            "per_expert_task_losses": False,
            "outer_router_balance_or_entropy_loss": False,
        },
        "comparison_contract": {
            "input": "raw NPY EEG channels 0..18 only",
            "ecg": False,
            "emg": False,
            "teachers": False,
            "distillation": False,
            "num_brain_region_modalities": 5,
            "brain_region_encoder": REGION_ENCODER_NAME,
            "brain_region_encoder_weights": REGION_ENCODER_WEIGHTS,
            "brain_region_encoders": 5,
            "brain_region_encoder_parameters_shared": False,
            "num_interaction_experts": 7,
            "single_gpu": True,
        },
        "config": current_config,
    }
    atomic_write_json(output_dir / "run_summary.json", run_summary)
    print("RUN_JSON=" + json.dumps(json_ready(run_summary), sort_keys=True), flush=True)

    committed_epoch = resumed_epoch or 0
    for epoch in range(start_epoch, args.epochs + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        epoch_started = time.monotonic()
        training = train_one_epoch(
            model, train_set, optimizer, scaler, focal, args, device, epoch
        )
        validation = evaluate(model, val_set, focal, args, device, epoch)
        epoch_metrics = {
            "model": MODEL_NAME,
            "seed": args.seed,
            "epoch": epoch,
            "config": current_config,
            "train": training,
            "validation": validation,
            "epoch_seconds": time.monotonic() - epoch_started,
            "peak_gpu_gib": (
                torch.cuda.max_memory_allocated(device) / 1024**3
                if device.type == "cuda"
                else 0.0
            ),
        }
        current_auprc = float(validation["auprc"])
        is_best = current_auprc >= best_auprc
        if is_best:
            best_auprc = current_auprc
            best_epoch = epoch
        checkpoint = {
            "model_name": MODEL_NAME,
            "seed": args.seed,
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "rng_state": capture_rng_state(),
            "config": current_config,
            "args": vars(args),
            "best_auprc": best_auprc,
            "best_epoch": best_epoch,
            "validation": validation,
            "epoch_metrics": epoch_metrics,
        }
        # resume.pt is the sole commit marker. The ledger is atomically
        # de-duplicated on every epoch. If a crash happens before resume.pt is
        # replaced, resume reconciliation discards only the physical E+1 tail;
        # if it happens just after resume, that payload can repair the best file.
        metrics_records[epoch] = epoch_metrics
        atomic_write_jsonl(
            output_dir / "metrics.jsonl",
            [metrics_records[index] for index in sorted(metrics_records)],
        )
        atomic_write_json(output_dir / "latest_metrics.json", epoch_metrics)
        atomic_torch_save(model.state_dict(), output_dir / "last_model.pt")
        atomic_torch_save(checkpoint, output_dir / "resume.pt")
        committed_epoch = epoch
        if is_best:
            atomic_torch_save(
                _best_checkpoint_payload(checkpoint),
                output_dir / "best_auprc.pt",
            )
        print("RESULT_JSON=" + json.dumps(json_ready(epoch_metrics), sort_keys=True), flush=True)

    completion = validate_completion(
        output_dir, args, current_config, committed_epoch=committed_epoch
    )
    atomic_write_json(
        output_dir / "completed.json",
        {
            "status": "completed",
            "model": MODEL_NAME,
            "seed": args.seed,
            "epochs": args.epochs,
            "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "validation": completion,
        },
    )
    print("COMPLETED_JSON=" + json.dumps(json_ready(completion), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
