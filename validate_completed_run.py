#!/usr/bin/env python3
"""Strictly validate one completed EEG-region I2MoE seed directory."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch
import torchvision

from i2moe_eeg.data import DEFAULT_CSV_PATH, DEFAULT_DATA_ROOT, DEFAULT_STORED_PREFIX
from i2moe_eeg.model import (
    REGION_ENCODER_NAME,
    REGION_ENCODER_WEIGHTS,
    REGION_RESIZE_MODE,
    REGION_STEM_TRANSFER,
    REGION_TOKENIZATION,
)
from i2moe_eeg.regions import EXPERT_NAMES, REGION_NAMES, region_metadata


MODEL_NAME = "eeg19_region_i2moe_effnetv2s_7expert"
REQUIRED_ARTIFACTS = (
    "args.json",
    "run_summary.json",
    "manifest_summary.json",
    "metrics.jsonl",
    "latest_metrics.json",
    "completed.json",
    "resume.pt",
    "last_model.pt",
    "best_auprc.pt",
)


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _finite_number(value: Any, label: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} is non-finite: {number}.")
    return number


def _state_dict_schema(state: Any, label: str) -> dict[str, tuple[int, ...]]:
    if not isinstance(state, dict) or not state:
        raise ValueError(f"{label} has no non-empty model state.")
    invalid = [name for name, value in state.items() if not isinstance(value, torch.Tensor)]
    if invalid:
        raise ValueError(f"{label} has non-tensor entries: {invalid[:5]}.")
    return {name: tuple(value.shape) for name, value in state.items()}


def _validate_effnet_region_encoder_schema(
    schema: dict[str, tuple[int, ...]], label: str
) -> None:
    """Reject old TemporalCNN or cosmetically relabelled checkpoints."""

    required_shapes: dict[str, tuple[int, ...]] = {}
    for region_name in REGION_NAMES:
        prefix = f"region_encoders.{region_name}"
        required_shapes.update(
            {
                f"{prefix}.features.0.0.weight": (24, 1, 3, 3),
                f"{prefix}.features.7.0.weight": (1280, 256, 1, 1),
                f"{prefix}.projection.0.weight": (128, 1280),
                f"{prefix}.projection.0.bias": (128,),
            }
        )
    mismatches = {
        key: {"observed": schema.get(key), "expected": expected}
        for key, expected in required_shapes.items()
        if schema.get(key) != expected
    }
    if mismatches:
        raise ValueError(
            f"{label} does not contain the formal five-region EfficientNetV2-S "
            f"state schema: {mismatches}."
        )


def validate_completed_run(
    run_dir: Path,
    expected_seed: int,
    expected_epochs: int = 20,
    expected_batch_size: int = 32,
    expected_eval_batch_size: int = 32,
    expected_lr: float = 5e-4,
    expected_weight_decay: float = 1e-2,
    expected_interaction_weight: float = 0.01,
) -> dict[str, Any]:
    missing = [
        name
        for name in REQUIRED_ARTIFACTS
        if not (run_dir / name).is_file() or (run_dir / name).stat().st_size == 0
    ]
    if missing:
        raise ValueError(f"Missing/empty required artifacts: {missing}.")

    args = _load_json(run_dir / "args.json")
    expected_args = {
        "csv_path": DEFAULT_CSV_PATH,
        "data_root": DEFAULT_DATA_ROOT,
        "stored_prefix": DEFAULT_STORED_PREFIX,
        "seed": expected_seed,
        "epochs": expected_epochs,
        "batch_size": expected_batch_size,
        "eval_batch_size": expected_eval_batch_size,
        "num_workers": 2,
        "lr": expected_lr,
        "weight_decay": expected_weight_decay,
        "interaction_loss_weight": expected_interaction_weight,
        "target_samples": 2000,
        "eeg_scale_divisor": 0.001,
        "strict_patient_disjoint": False,
        "temporal_pool": 10,
        "task_loss": "focal",
        "focal_alpha": 0.85,
        "focal_gamma": 2.0,
        "triplet_margin": 1.0,
        "sampling": "match_cam",
        "samples_per_epoch": 580_000,
        "ratio": 30,
        "hidden_dim": 128,
        "num_patches": 7,
        "region_encoder": REGION_ENCODER_NAME,
        "region_resize_height": 32,
        "pretrained": True,
        "num_heads": 4,
        "fusion_layers": 2,
        "feedforward_multiplier": 2,
        "dropout": 0.3,
        "router_hidden_dim": 128,
        "router_layers": 2,
        "router_dropout": 0.5,
        "router_temperature": 2.0,
        "replacement_std": 1.0,
        "device": "cuda",
        "amp": False,
        "deterministic": False,
        "max_steps_per_epoch": 0,
        "max_val_samples": 0,
        "threshold_start": 0.05,
        "threshold_end": 0.95,
        "threshold_step": 0.05,
    }
    mismatches = {
        key: {"observed": args.get(key), "expected": expected}
        for key, expected in expected_args.items()
        if args.get(key) != expected
    }
    if mismatches:
        raise ValueError(f"Formal configuration mismatch: {mismatches}.")

    summary = _load_json(run_dir / "run_summary.json")
    if summary.get("model") != MODEL_NAME or int(summary.get("world_size", -1)) != 1:
        raise ValueError("run_summary model/world_size mismatch.")
    architecture = summary.get("architecture", {})
    if architecture.get("experts") != list(EXPERT_NAMES):
        raise ValueError("run_summary expert ordering mismatch.")
    if int(architecture.get("num_regions", -1)) != 5 or int(
        architecture.get("num_experts", -1)
    ) != 7:
        raise ValueError("run_summary must identify 5 regions and 7 experts.")
    if (
        architecture.get("region_encoder") != REGION_ENCODER_NAME
        or architecture.get("region_encoder_weights") != REGION_ENCODER_WEIGHTS
        or architecture.get("region_encoders_pretrained") is not True
        or int(architecture.get("region_resize_height", -1)) != 32
        or architecture.get("region_resize_mode") != REGION_RESIZE_MODE
        or architecture.get("region_encoder_stem_transfer") != REGION_STEM_TRANSFER
        or architecture.get("temporal_tokenization") != REGION_TOKENIZATION
        or architecture.get("region_encoders_independent_parameters") is not True
        or architecture.get("region_encoders_identical_initialization") is not True
        or architecture.get("region_encoder_initialization")
        != "deepcopy_identical_nonshared"
        or architecture.get("region_encoders_fully_trainable") is not True
        or int(architecture.get("natural_feature_width_for_formal_input", -1)) != 7
    ):
        raise ValueError("run_summary EfficientNetV2-S region-encoder contract mismatch.")
    software = summary.get("software", {})
    if software.get("torchvision") != torchvision.__version__:
        raise ValueError("run_summary torchvision version differs from this validator.")
    contract = summary.get("comparison_contract", {})
    if contract.get("ecg") is not False or contract.get("emg") is not False:
        raise ValueError("Run contract does not prove ECG/EMG exclusion.")

    manifest = _load_json(run_dir / "manifest_summary.json")
    if int(manifest.get("train_val_exact_path_overlap_rows", -1)) != 0:
        raise ValueError("Manifest reports exact Train/Val path overlap.")
    input_contract = manifest.get("input_contract", {})
    if input_contract != region_metadata():
        raise ValueError("Manifest brain-region/input contract mismatch.")
    manifest_sha256 = manifest.get("csv_sha256")
    if not isinstance(manifest_sha256, str) or len(manifest_sha256) != 64:
        raise ValueError("Manifest lacks a valid CSV SHA-256.")
    if summary.get("config", {}).get("csv_sha256") != manifest_sha256:
        raise ValueError("run_summary and manifest CSV identities differ.")

    records: dict[int, dict[str, Any]] = {}
    ordered_epochs: list[int] = []
    with (run_dir / "metrics.jsonl").open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed metrics line {line_number}.") from exc
            if record.get("model") != MODEL_NAME or int(record.get("seed", -1)) != expected_seed:
                raise ValueError(f"Foreign metrics record at line {line_number}.")
            epoch = int(record.get("epoch", -1))
            if epoch < 1 or epoch > expected_epochs:
                raise ValueError(f"Out-of-range metrics epoch {epoch}.")
            config = record.get("config", {})
            config_mismatches = {
                key: {"observed": config.get(key), "expected": expected}
                for key, expected in expected_args.items()
                if key != "csv_path"
                if config.get(key) != expected
            }
            if config.get("csv_path") != str(Path(DEFAULT_CSV_PATH).resolve()):
                config_mismatches["csv_path"] = {
                    "observed": config.get("csv_path"),
                    "expected": str(Path(DEFAULT_CSV_PATH).resolve()),
                }
            if config.get("model") != MODEL_NAME or int(config.get("world_size", -1)) != 1:
                config_mismatches["model/world_size"] = {
                    "observed": [config.get("model"), config.get("world_size")],
                    "expected": [MODEL_NAME, 1],
                }
            if config.get("region_encoder_weights") != REGION_ENCODER_WEIGHTS:
                config_mismatches["region_encoder_weights"] = {
                    "observed": config.get("region_encoder_weights"),
                    "expected": REGION_ENCODER_WEIGHTS,
                }
            derived_expected = {
                "region_encoder_stem_transfer": REGION_STEM_TRANSFER,
                "region_resize_mode": REGION_RESIZE_MODE,
                "region_tokenization": REGION_TOKENIZATION,
                "torchvision_version": torchvision.__version__,
            }
            for key, expected in derived_expected.items():
                if config.get(key) != expected:
                    config_mismatches[key] = {
                        "observed": config.get(key),
                        "expected": expected,
                    }
            if config_mismatches:
                raise ValueError(
                    f"Epoch {epoch} semantic config mismatch: {config_mismatches}."
                )
            validation = record.get("validation", {})
            _finite_number(validation.get("auprc"), f"epoch {epoch} AUPRC")
            _finite_number(validation.get("auroc"), f"epoch {epoch} AUROC")
            if int(validation.get("samples", -1)) != 166_079:
                raise ValueError(f"Epoch {epoch} did not evaluate the complete Val split.")
            if validation.get("interaction_forward_used") is not False:
                raise ValueError(f"Epoch {epoch} validation used perturbed forward passes.")
            weights = validation.get("interaction_weights", {}).get("mean", {})
            if set(weights) != set(EXPERT_NAMES):
                raise ValueError(f"Epoch {epoch} lacks all seven interaction weights.")
            training = record.get("train", {})
            if int(training.get("samples", -1)) != 559_904 or int(
                training.get("steps", -1)
            ) != 17_497:
                raise ValueError(
                    f"Epoch {epoch} training sample/step contract mismatch: "
                    f"{training.get('samples')}/{training.get('steps')}."
                )
            sampling = training.get("sampling", {})
            if int(sampling.get("samples", -1)) != 559_904 or int(
                sampling.get("steps", -1)
            ) != 17_497:
                raise ValueError(f"Epoch {epoch} sampler ledger mismatch.")
            if config.get("csv_sha256") != manifest_sha256:
                raise ValueError(f"Epoch {epoch} CSV SHA-256 mismatch.")
            if config.get("region_contract") != region_metadata():
                raise ValueError(f"Epoch {epoch} region contract mismatch.")
            if epoch in records:
                raise ValueError(f"Duplicate metrics epoch {epoch}.")
            records[epoch] = record
            ordered_epochs.append(epoch)

    expected_epoch_set = set(range(1, expected_epochs + 1))
    if set(records) != expected_epoch_set:
        raise ValueError(
            f"Metrics epoch coverage mismatch; missing={sorted(expected_epoch_set-set(records))}."
        )
    if ordered_epochs != list(range(1, expected_epochs + 1)):
        raise ValueError("Metrics ledger must contain exactly one ordered row per epoch.")
    latest = _load_json(run_dir / "latest_metrics.json")
    if latest != records[expected_epochs]:
        raise ValueError("latest_metrics.json differs from the final metrics row.")
    completed = _load_json(run_dir / "completed.json")
    if (
        completed.get("status") != "completed"
        or completed.get("model") != MODEL_NAME
        or int(completed.get("seed", -1)) != expected_seed
        or int(completed.get("epochs", -1)) != expected_epochs
    ):
        raise ValueError("completed.json identity/status mismatch.")

    best_epoch = max(
        records,
        key=lambda epoch: (float(records[epoch]["validation"]["auprc"]), epoch),
    )
    best_auprc = float(records[best_epoch]["validation"]["auprc"])
    resume = torch.load(run_dir / "resume.pt", map_location="cpu", weights_only=False)
    best = torch.load(run_dir / "best_auprc.pt", map_location="cpu", weights_only=False)
    if (
        int(resume.get("epoch", -1)) != expected_epochs
        or resume.get("model_name") != MODEL_NAME
        or int(resume.get("seed", -1)) != expected_seed
    ):
        raise ValueError("resume.pt is not the final epoch.")
    if (
        int(best.get("epoch", -1)) != best_epoch
        or int(best.get("best_epoch", -1)) != best_epoch
        or best.get("model_name") != MODEL_NAME
        or int(best.get("seed", -1)) != expected_seed
    ):
        raise ValueError("best_auprc.pt epoch does not match the metrics selection rule.")
    if not math.isclose(
        float(best.get("best_auprc", float("nan"))),
        best_auprc,
        rel_tol=0,
        abs_tol=1e-12,
    ):
        raise ValueError("best_auprc.pt score mismatch.")
    if (
        int(resume.get("best_epoch", -1)) != best_epoch
        or not math.isclose(
            float(resume.get("best_auprc", float("nan"))),
            best_auprc,
            rel_tol=0,
            abs_tol=1e-12,
        )
    ):
        raise ValueError("resume.pt best metadata differs from the metrics selection rule.")
    if resume.get("config") != records[expected_epochs].get("config"):
        raise ValueError("resume.pt config differs from the final metrics record.")
    if best.get("config") != records[best_epoch].get("config"):
        raise ValueError("best_auprc.pt config differs from its metrics record.")
    if resume.get("epoch_metrics") != records[expected_epochs]:
        raise ValueError("resume.pt epoch_metrics differs from the final metrics row.")
    if best.get("epoch_metrics") != records[best_epoch]:
        raise ValueError("best_auprc.pt epoch_metrics differs from its metrics row.")
    if not all(key in resume for key in ("model", "optimizer", "scaler", "rng_state")):
        raise ValueError("resume.pt lacks full continuation state.")
    last_state = torch.load(run_dir / "last_model.pt", map_location="cpu", weights_only=True)
    resume_state = resume.get("model", {})
    resume_schema = _state_dict_schema(resume_state, "resume.pt")
    _validate_effnet_region_encoder_schema(resume_schema, "resume.pt")
    if _state_dict_schema(last_state, "last_model.pt") != resume_schema:
        raise ValueError("last_model.pt and resume.pt parameter schemas differ.")
    if _state_dict_schema(best.get("model"), "best_auprc.pt") != resume_schema:
        raise ValueError("best_auprc.pt model schema differs from resume.pt.")
    unequal = [
        name for name in last_state if not torch.equal(last_state[name], resume_state[name])
    ]
    if unequal:
        raise ValueError(
            "last_model.pt differs from the committed resume model; first keys: "
            f"{unequal[:5]}."
        )
    completion_validation = completed.get("validation", {})
    if (
        int(completion_validation.get("latest_epoch", -1)) != expected_epochs
        or int(completion_validation.get("metrics_line_count", -1)) != expected_epochs
        or int(completion_validation.get("best_auprc_epoch", -1)) != best_epoch
        or not math.isclose(
            float(completion_validation.get("best_auprc", float("nan"))),
            best_auprc,
            rel_tol=0,
            abs_tol=1e-12,
        )
    ):
        raise ValueError("completed.json validation proof is inconsistent.")

    return {
        "status": "completed",
        "run_dir": str(run_dir.resolve()),
        "model": MODEL_NAME,
        "seed": expected_seed,
        "epochs": expected_epochs,
        "best_auprc_epoch": best_epoch,
        "best_auprc": best_auprc,
        "latest_auprc": float(records[expected_epochs]["validation"]["auprc"]),
        "metrics_line_count": len(ordered_epochs),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--expected-seed", type=int, required=True)
    parser.add_argument("--expected-epochs", type=int, default=20)
    parser.add_argument("--expected-batch-size", type=int, default=32)
    parser.add_argument("--expected-eval-batch-size", type=int, default=32)
    parser.add_argument("--expected-lr", type=float, default=5e-4)
    parser.add_argument("--expected-weight-decay", type=float, default=1e-2)
    parser.add_argument("--expected-interaction-weight", type=float, default=0.01)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        result = validate_completed_run(
            args.run_dir,
            args.expected_seed,
            expected_epochs=args.expected_epochs,
            expected_batch_size=args.expected_batch_size,
            expected_eval_batch_size=args.expected_eval_batch_size,
            expected_lr=args.expected_lr,
            expected_weight_decay=args.expected_weight_decay,
            expected_interaction_weight=args.expected_interaction_weight,
        )
    except Exception as exc:
        if not args.quiet:
            print(f"INVALID: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
    if not args.quiet:
        print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
