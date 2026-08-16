#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON_BIN="${PYTHON_BIN:-/home/czb-temp/CAM-MoE/.venv/bin/python}"
DATA_ROOT="${DATA_ROOT:-/mnt/storage_nvme1/czb-temp/finetune-xiehe-dataset}"
CSV_PATH="${CSV_PATH:-$DATA_ROOT/train_xiehe_all_add_test_2025_0430_normal_4s_and_inpatient_6s_with_mode.csv}"
STORED_PREFIX="${STORED_PREFIX:-/nas/czb/train_xiehe_all_add_test_2025_0430_normal_4s_and_inpatient_6s}"
EXPERIMENT_ROOT="${EXPERIMENT_ROOT:-/mnt/storage_nvme1/czb-temp/I2MOE/eeg19_region_i2moe_effnetv2s_7expert_bs32_lr0.0005_e20}"
SEED_VALUE="${SEED:-42}"
OUTPUT_DIR="${OUTPUT_DIR:-$EXPERIMENT_ROOT/seed${SEED_VALUE}}"

EPOCHS_VALUE="${EPOCHS:-20}"
BATCH_SIZE_VALUE="${BATCH_SIZE:-32}"
EVAL_BATCH_SIZE_VALUE="${EVAL_BATCH_SIZE:-32}"
NUM_WORKERS_VALUE="${NUM_WORKERS:-2}"
LR_VALUE="${LR:-0.0005}"
WEIGHT_DECAY_VALUE="${WEIGHT_DECAY:-0.01}"
INTERACTION_LOSS_WEIGHT_VALUE="${INTERACTION_LOSS_WEIGHT:-0.01}"

if [[ "$EPOCHS_VALUE" != "20" || "$BATCH_SIZE_VALUE" != "32" || \
      "$EVAL_BATCH_SIZE_VALUE" != "32" || "$NUM_WORKERS_VALUE" != "2" || \
      "$LR_VALUE" != "0.0005" || "$WEIGHT_DECAY_VALUE" != "0.01" || \
      "$INTERACTION_LOSS_WEIGHT_VALUE" != "0.01" ]]; then
  echo "run_seed.sh is the locked formal protocol: epochs=20, train/eval batch=32, workers=2, lr=0.0005, wd=0.01, interaction=0.01." >&2
  echo "For ablations, invoke train_eeg19_i2moe.py directly and use a separate output root." >&2
  exit 2
fi
if [[ "$DATA_ROOT" != "/mnt/storage_nvme1/czb-temp/finetune-xiehe-dataset" || \
      "$CSV_PATH" != "/mnt/storage_nvme1/czb-temp/finetune-xiehe-dataset/train_xiehe_all_add_test_2025_0430_normal_4s_and_inpatient_6s_with_mode.csv" || \
      "$STORED_PREFIX" != "/nas/czb/train_xiehe_all_add_test_2025_0430_normal_4s_and_inpatient_6s" ]]; then
  echo "run_seed.sh is locked to the audited Xiehe manifest/path mapping." >&2
  exit 2
fi

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" || "$CUDA_VISIBLE_DEVICES" == *,* ]]; then
  echo "run_seed.sh requires exactly one CUDA_VISIBLE_DEVICES entry." >&2
  exit 2
fi
if [[ "$SEED_VALUE" != "0" && "$SEED_VALUE" != "1" && "$SEED_VALUE" != "2" && "$SEED_VALUE" != "3" && "$SEED_VALUE" != "42" ]]; then
  echo "Formal sweep only permits seeds 0 1 2 3 42; got $SEED_VALUE." >&2
  exit 2
fi

unset WORLD_SIZE RANK LOCAL_RANK LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE
unset MASTER_ADDR MASTER_PORT TORCHELASTIC_RUN_ID
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"

mkdir -p "$OUTPUT_DIR"
exec 9>"$OUTPUT_DIR/.launch.lock"
if ! flock -n 9; then
  echo "Another launcher owns $OUTPUT_DIR/.launch.lock" >&2
  exit 3
fi

VALIDATE_ARGS=(
  "$OUTPUT_DIR"
  --expected-seed "$SEED_VALUE"
  --expected-epochs "$EPOCHS_VALUE"
  --expected-batch-size "$BATCH_SIZE_VALUE"
  --expected-eval-batch-size "$EVAL_BATCH_SIZE_VALUE"
  --expected-lr "$LR_VALUE"
  --expected-weight-decay "$WEIGHT_DECAY_VALUE"
  --expected-interaction-weight "$INTERACTION_LOSS_WEIGHT_VALUE"
  --quiet
)
if "$PYTHON_BIN" validate_completed_run.py "${VALIDATE_ARGS[@]}"; then
  echo "Seed $SEED_VALUE is already strictly completed; skipping."
  exit 0
fi
if [[ -f "$OUTPUT_DIR/completed.json" ]]; then
  echo "Seed $SEED_VALUE has an invalid completed.json; refusing to overwrite it." >&2
  exit 4
fi

TRAIN_ARGS=(
  --csv-path "$CSV_PATH"
  --stored-prefix "$STORED_PREFIX"
  --data-root "$DATA_ROOT"
  --output-dir "$OUTPUT_DIR"
  --seed "$SEED_VALUE"
  --epochs "$EPOCHS_VALUE"
  --batch-size "$BATCH_SIZE_VALUE"
  --eval-batch-size "$EVAL_BATCH_SIZE_VALUE"
  --num-workers "$NUM_WORKERS_VALUE"
  --lr "$LR_VALUE"
  --weight-decay "$WEIGHT_DECAY_VALUE"
  --interaction-loss-weight "$INTERACTION_LOSS_WEIGHT_VALUE"
  --samples-per-epoch 580000
  --ratio 30
  --sampling match_cam
  --task-loss focal
  --focal-alpha 0.85
  --focal-gamma 2.0
  --triplet-margin 1.0
  --target-samples 2000
  --eeg-scale-divisor 0.001
  --hidden-dim 128
  --num-patches 7
  --temporal-pool 10
  --region-encoder efficientnet_v2_s
  --region-resize-height 32
  --pretrained
  --num-heads 4
  --fusion-layers 2
  --feedforward-multiplier 2
  --dropout 0.3
  --router-hidden-dim 128
  --router-layers 2
  --router-dropout 0.5
  --router-temperature 2.0
  --replacement-std 1.0
  --device cuda
  --no-amp
  --no-deterministic
  --no-strict-patient-disjoint
  --max-steps-per-epoch 0
  --max-val-samples 0
)
if [[ -f "$OUTPUT_DIR/resume.pt" ]]; then
  TRAIN_ARGS+=(--resume "$OUTPUT_DIR/resume.pt")
fi

"$PYTHON_BIN" -u train_eeg19_i2moe.py "${TRAIN_ARGS[@]}"
"$PYTHON_BIN" validate_completed_run.py "${VALIDATE_ARGS[@]}"
