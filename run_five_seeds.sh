#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON_BIN="${PYTHON_BIN:-/home/czb-temp/CAM-MoE/.venv/bin/python}"
EXPERIMENT_ROOT="${EXPERIMENT_ROOT:-/mnt/storage_nvme1/czb-temp/I2MOE/eeg19_region_i2moe_effnetv2s_7expert_bs32_lr0.0005_e20}"
SEEDS_VALUE="${SEEDS:-0 1 2 3 42}"
GPUS_VALUE="${GPUS:-0}"
ALLOW_BUSY_GPUS_VALUE="${ALLOW_BUSY_GPUS:-0}"

read -r -a SEED_LIST <<< "$SEEDS_VALUE"
read -r -a GPU_LIST <<< "$GPUS_VALUE"
if (( ${#SEED_LIST[@]} == 0 || ${#GPU_LIST[@]} == 0 )); then
  echo "SEEDS and GPUS must be non-empty." >&2
  exit 2
fi
if [[ "${SEED_LIST[*]}" != "0 1 2 3 42" ]]; then
  echo "Formal sweep requires exactly this seed order: 0 1 2 3 42." >&2
  exit 2
fi
if (( ${#GPU_LIST[@]} > ${#SEED_LIST[@]} )); then
  echo "More GPU lanes than seeds were requested." >&2
  exit 2
fi
if [[ "${EPOCHS:-20}" != "20" || "${BATCH_SIZE:-32}" != "32" || \
      "${EVAL_BATCH_SIZE:-32}" != "32" || "${NUM_WORKERS:-2}" != "2" || \
      "${LR:-0.0005}" != "0.0005" || "${WEIGHT_DECAY:-0.01}" != "0.01" || \
      "${INTERACTION_LOSS_WEIGHT:-0.01}" != "0.01" ]]; then
  echo "Formal sweep configuration is locked; use the Python trainer directly for ablations." >&2
  exit 2
fi

declare -A SEEN_SEEDS=()
for seed in "${SEED_LIST[@]}"; do
  if [[ "$seed" != "0" && "$seed" != "1" && "$seed" != "2" && "$seed" != "3" && "$seed" != "42" ]]; then
    echo "Formal sweep only permits seeds 0 1 2 3 42; got $seed." >&2
    exit 2
  fi
  if [[ -n "${SEEN_SEEDS[$seed]:-}" ]]; then
    echo "Duplicate seed: $seed" >&2
    exit 2
  fi
  SEEN_SEEDS[$seed]=1
done

declare -A SEEN_GPUS=()
for gpu in "${GPU_LIST[@]}"; do
  if [[ ! "$gpu" =~ ^[0-9]+$ ]]; then
    echo "Invalid GPU index: $gpu" >&2
    exit 2
  fi
  if [[ -n "${SEEN_GPUS[$gpu]:-}" ]]; then
    echo "Duplicate GPU lane: $gpu" >&2
    exit 2
  fi
  SEEN_GPUS[$gpu]=1
done

if [[ "$ALLOW_BUSY_GPUS_VALUE" != "1" ]]; then
  for gpu in "${GPU_LIST[@]}"; do
    compute_pids="$(nvidia-smi pmon -c 1 2>/dev/null | awk -v wanted="$gpu" '$1 == wanted && $3 == "C" && $2 ~ /^[0-9]+$/ {print $2}')"
    if [[ -n "$compute_pids" ]]; then
      echo "GPU $gpu already has compute PID(s): $compute_pids" >&2
      exit 5
    fi
  done
fi

mkdir -p "$EXPERIMENT_ROOT/logs"
echo "I2MoE five-seed sweep"
echo "seeds=$SEEDS_VALUE"
echo "GPU lanes=$GPUS_VALUE"
echo "root=$EXPERIMENT_ROOT"

run_lane() {
  local lane_index="$1"
  local gpu="${GPU_LIST[$lane_index]}"
  local seed_index seed log_path status gpu_lock_fd compute_pids
  exec {gpu_lock_fd}>"/tmp/i2moe_eeg19_effnetv2s_gpu${gpu}.lock"
  if ! flock -n "$gpu_lock_fd"; then
    echo "GPU $gpu is already reserved by another I2MoE launcher." >&2
    return 5
  fi
  if [[ "$ALLOW_BUSY_GPUS_VALUE" != "1" ]]; then
    compute_pids="$(nvidia-smi pmon -c 1 2>/dev/null | awk -v wanted="$gpu" '$1 == wanted && $3 == "C" && $2 ~ /^[0-9]+$/ {print $2}')"
    if [[ -n "$compute_pids" ]]; then
      echo "GPU $gpu gained compute PID(s) before lane start: $compute_pids" >&2
      return 5
    fi
  fi
  for ((seed_index=lane_index; seed_index<${#SEED_LIST[@]}; seed_index+=${#GPU_LIST[@]})); do
    seed="${SEED_LIST[$seed_index]}"
    log_path="$EXPERIMENT_ROOT/logs/seed${seed}.log"
    echo "[lane $lane_index / GPU $gpu] starting seed $seed"
    set +e
    env \
      PYTHON_BIN="$PYTHON_BIN" \
      EXPERIMENT_ROOT="$EXPERIMENT_ROOT" \
      CUDA_VISIBLE_DEVICES="$gpu" \
      SEED="$seed" \
      EPOCHS=20 \
      BATCH_SIZE=32 \
      EVAL_BATCH_SIZE=32 \
      NUM_WORKERS=2 \
      LR=0.0005 \
      WEIGHT_DECAY=0.01 \
      INTERACTION_LOSS_WEIGHT=0.01 \
      DATA_ROOT="${DATA_ROOT:-/mnt/storage_nvme1/czb-temp/finetune-xiehe-dataset}" \
      CSV_PATH="${CSV_PATH:-/mnt/storage_nvme1/czb-temp/finetune-xiehe-dataset/train_xiehe_all_add_test_2025_0430_normal_4s_and_inpatient_6s_with_mode.csv}" \
      STORED_PREFIX="${STORED_PREFIX:-/nas/czb/train_xiehe_all_add_test_2025_0430_normal_4s_and_inpatient_6s}" \
      ./run_seed.sh 2>&1 | tee -a "$log_path"
    status="${PIPESTATUS[0]}"
    set -e
    if (( status != 0 )); then
      echo "[lane $lane_index / GPU $gpu] seed $seed failed with status $status" >&2
      return "$status"
    fi
  done
}

pids=()
for ((lane=0; lane<${#GPU_LIST[@]}; lane++)); do
  run_lane "$lane" &
  pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    failed=1
  fi
done
if (( failed )); then
  echo "At least one GPU lane failed; not claiming sweep completion." >&2
  exit 6
fi

"$PYTHON_BIN" summarize_results.py \
  --root "$EXPERIMENT_ROOT" \
  --seeds "${SEED_LIST[@]}" \
  --expected-epochs 20 \
  --batch-size 32 \
  --eval-batch-size 32 \
  --lr 0.0005 \
  --weight-decay 0.01 \
  --interaction-weight 0.01 \
  --require-all
