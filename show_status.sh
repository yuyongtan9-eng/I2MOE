#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"
PYTHON_BIN="${PYTHON_BIN:-/home/czb-temp/CAM-MoE/.venv/bin/python}"
EXPERIMENT_ROOT="${EXPERIMENT_ROOT:-/mnt/storage_nvme1/czb-temp/I2MOE/eeg19_region_i2moe_effnetv2s_7expert_bs32_lr0.0005_e20}"

echo "=== GPU snapshot ==="
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader
echo
echo "=== Training processes ==="
pgrep -af 'train_eeg19_i2moe.py' || true
echo
echo "=== Seed progress ==="
"$PYTHON_BIN" -c '
import json, sys
from pathlib import Path
from validate_completed_run import validate_completed_run
root=Path(sys.argv[1])
for seed in (0,1,2,3,42):
    d=root/f"seed{seed}"
    completed=d/"completed.json"
    latest=d/"latest_metrics.json"
    if completed.is_file():
        try:
            proof=validate_completed_run(d, seed)
            best=proof["best_auprc"]
            print(f"seed{seed}: STRICTLY COMPLETED 20 epochs, best AUPRC={best}")
        except Exception as exc:
            print(f"seed{seed}: INVALID completed marker: {exc}")
    elif latest.is_file():
        x=json.loads(latest.read_text())
        epoch=x.get("epoch")
        auprc=x.get("validation",{}).get("auprc")
        print(f"seed{seed}: partial, latest epoch={epoch}, AUPRC={auprc}")
    else:
        print(f"seed{seed}: not started")
' "$EXPERIMENT_ROOT"
echo
echo "=== Strict aggregate snapshot ==="
"$PYTHON_BIN" summarize_results.py --root "$EXPERIMENT_ROOT" --no-write
