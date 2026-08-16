#!/usr/bin/env python3
"""Summarize five EEG-region I2MoE seeds, excluding incomplete/invalid runs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from i2moe_eeg.regions import EXPERT_NAMES
from i2moe_eeg.utils import atomic_write_json
from validate_completed_run import validate_completed_run


DEFAULT_ROOT = Path(
    "/mnt/storage_nvme1/czb-temp/I2MOE/"
    "eeg19_region_i2moe_effnetv2s_7expert_bs32_lr0.0005_e20"
)
DEFAULT_SEEDS = (0, 1, 2, 3, 42)
FORMAL_PROTOCOL = {
    "epochs": 20,
    "batch_size": 32,
    "eval_batch_size": 32,
    "lr": 5e-4,
    "weight_decay": 1e-2,
    "interaction_loss_weight": 0.01,
}


def read_records(path: Path) -> dict[int, dict[str, Any]]:
    records = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                records[int(record["epoch"])] = record
    return records


def flatten_best(seed: int, run_dir: Path, validation: dict[str, Any]) -> dict[str, Any]:
    records = read_records(run_dir / "metrics.jsonl")
    best_epoch = max(
        records,
        key=lambda epoch: (float(records[epoch]["validation"]["auprc"]), epoch),
    )
    selected = records[best_epoch]["validation"]
    row: dict[str, Any] = {
        "seed": seed,
        "status": "completed",
        "error": "",
        "run_dir": str(run_dir),
        "best_auprc_epoch": best_epoch,
        "best_auprc": float(selected["auprc"]),
        "auroc_at_best_auprc": float(selected["auroc"]),
        "f1_at_0_5_at_best_auprc": float(selected["fixed_0_5"]["f1"]),
        "sensitivity_at_0_5_at_best_auprc": float(
            selected["fixed_0_5"]["sensitivity"]
        ),
        "specificity_at_0_5_at_best_auprc": float(
            selected["fixed_0_5"]["specificity"]
        ),
        "best_val_f1_at_best_auprc": float(
            selected["best_f1_on_validation_grid"]["f1"]
        ),
        "best_val_threshold_at_best_auprc": float(
            selected["best_f1_on_validation_grid"]["threshold"]
        ),
        "latest_auprc": float(validation["latest_auprc"]),
    }
    gate_mean = selected["interaction_weights"]["mean"]
    for name in EXPERT_NAMES:
        row[f"weight_{name}_at_best_auprc"] = float(gate_mean[name])
    return row


def summarize(
    root: Path,
    seeds: tuple[int, ...],
    expected_epochs: int,
    batch_size: int,
    eval_batch_size: int,
    lr: float,
    weight_decay: float,
    interaction_weight: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = []
    for seed in seeds:
        run_dir = root / f"seed{seed}"
        try:
            validation = validate_completed_run(
                run_dir,
                seed,
                expected_epochs=expected_epochs,
                expected_batch_size=batch_size,
                expected_eval_batch_size=eval_batch_size,
                expected_lr=lr,
                expected_weight_decay=weight_decay,
                expected_interaction_weight=interaction_weight,
            )
            rows.append(flatten_best(seed, run_dir, validation))
        except Exception as exc:
            if not run_dir.exists():
                status = "missing"
            elif (run_dir / "completed.json").exists():
                status = "invalid"
            else:
                status = "partial"
            rows.append(
                {
                    "seed": seed,
                    "status": status,
                    "error": str(exc),
                    "run_dir": str(run_dir),
                }
            )

    completed = [row for row in rows if row["status"] == "completed"]
    metric_names = (
        "best_auprc",
        "auroc_at_best_auprc",
        "f1_at_0_5_at_best_auprc",
        "sensitivity_at_0_5_at_best_auprc",
        "specificity_at_0_5_at_best_auprc",
        "best_val_f1_at_best_auprc",
        *[f"weight_{name}_at_best_auprc" for name in EXPERT_NAMES],
    )
    aggregates = {}
    for metric in metric_names:
        values = np.asarray([float(row[metric]) for row in completed], dtype=np.float64)
        aggregates[metric] = {
            "values": values.tolist(),
            "mean": float(values.mean()) if len(values) else None,
            "std_sample": float(values.std(ddof=1)) if len(values) >= 2 else None,
            "count": int(len(values)),
        }
    summary = {
        "model": "eeg19_region_i2moe_effnetv2s_7expert",
        "root": str(root),
        "requested_seeds": list(seeds),
        "completed_seeds": [int(row["seed"]) for row in completed],
        "num_completed": len(completed),
        "num_requested": len(seeds),
        "expected_protocol": {
            "epochs": expected_epochs,
            "batch_size": batch_size,
            "eval_batch_size": eval_batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "interaction_loss_weight": interaction_weight,
        },
        "selection_rule": "maximum validation AUPRC per seed; ties choose latest epoch",
        "aggregation_rule": "completed and strictly validated seeds only; sample std uses ddof=1",
        "split_note": "All reported metrics are validation metrics; no independent test split is used.",
        "aggregates": aggregates,
        "rows": rows,
    }
    return rows, summary


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--expected-epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--interaction-weight", type=float, default=0.01)
    parser.add_argument("--no-write", action="store_true")
    parser.add_argument(
        "--require-all",
        action="store_true",
        help="Fail without writing official aggregate artifacts unless all five formal seeds pass.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows, summary = summarize(
        args.root,
        tuple(args.seeds),
        args.expected_epochs,
        args.batch_size,
        args.eval_batch_size,
        args.lr,
        args.weight_decay,
        args.interaction_weight,
    )
    if args.require_all:
        if tuple(args.seeds) != DEFAULT_SEEDS:
            print(
                f"--require-all requires the formal seed order {DEFAULT_SEEDS}; "
                f"got {tuple(args.seeds)}.",
                file=sys.stderr,
            )
            print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
            raise SystemExit(2)
        observed_protocol = {
            "epochs": args.expected_epochs,
            "batch_size": args.batch_size,
            "eval_batch_size": args.eval_batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "interaction_loss_weight": args.interaction_weight,
        }
        if observed_protocol != FORMAL_PROTOCOL:
            print(
                f"--require-all is locked to {FORMAL_PROTOCOL}; got {observed_protocol}.",
                file=sys.stderr,
            )
            print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
            raise SystemExit(2)
        if summary["num_completed"] != len(DEFAULT_SEEDS):
            print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
            print("Formal aggregate withheld: not all five seeds strictly completed.", file=sys.stderr)
            raise SystemExit(1)
    if not args.no_write:
        write_csv(args.root / "seed_results.csv", rows)
        atomic_write_json(args.root / "aggregate_results.json", summary)
        if args.require_all:
            atomic_write_json(
                args.root / "sweep_completed.json",
                {
                    "status": "completed",
                    "model": summary["model"],
                    "seeds": list(DEFAULT_SEEDS),
                    "protocol": FORMAL_PROTOCOL,
                    "num_completed": summary["num_completed"],
                    "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "aggregate_results": "aggregate_results.json",
                    "seed_results": "seed_results.csv",
                },
            )
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
