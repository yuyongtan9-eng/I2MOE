#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SESSION_NAME="${SESSION_NAME:-i2moe_eeg19_effnetv2s_7expert_bs32_e20}"
EXPERIMENT_ROOT="${EXPERIMENT_ROOT:-/mnt/storage_nvme1/czb-temp/I2MOE/eeg19_region_i2moe_effnetv2s_7expert_bs32_lr0.0005_e20}"
GPUS_VALUE="${GPUS:-0}"
SEEDS_VALUE="${SEEDS:-0 1 2 3 42}"

if [[ "$SEEDS_VALUE" != "0 1 2 3 42" ]]; then
  echo "Formal tmux launcher requires exactly seeds: 0 1 2 3 42." >&2
  exit 2
fi
if [[ "${EPOCHS:-20}" != "20" || "${BATCH_SIZE:-32}" != "32" || \
      "${EVAL_BATCH_SIZE:-32}" != "32" || "${NUM_WORKERS:-2}" != "2" || \
      "${LR:-0.0005}" != "0.0005" || "${WEIGHT_DECAY:-0.01}" != "0.01" || \
      "${INTERACTION_LOSS_WEIGHT:-0.01}" != "0.01" ]]; then
  echo "Formal tmux launcher configuration is locked." >&2
  exit 2
fi

if ! command -v tmux >/dev/null 2>&1; then
  echo "tmux is required." >&2
  exit 2
fi
if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
  echo "tmux session already exists: $SESSION_NAME" >&2
  exit 3
fi

mkdir -p "$EXPERIMENT_ROOT/logs"
launcher_log="$EXPERIMENT_ROOT/logs/launcher.log"
printf -v command \
  'cd %q && env EXPERIMENT_ROOT=%q GPUS=%q SEEDS=%q EPOCHS=%q BATCH_SIZE=%q EVAL_BATCH_SIZE=%q LR=%q WEIGHT_DECAY=%q INTERACTION_LOSS_WEIGHT=%q NUM_WORKERS=%q ./run_five_seeds.sh >> %q 2>&1' \
  "$SCRIPT_DIR" \
  "$EXPERIMENT_ROOT" \
  "$GPUS_VALUE" \
  "$SEEDS_VALUE" \
  "${EPOCHS:-20}" \
  "${BATCH_SIZE:-32}" \
  "${EVAL_BATCH_SIZE:-32}" \
  "${LR:-0.0005}" \
  "${WEIGHT_DECAY:-0.01}" \
  "${INTERACTION_LOSS_WEIGHT:-0.01}" \
  "${NUM_WORKERS:-2}" \
  "$launcher_log"

tmux new-session -d -s "$SESSION_NAME" "$command"
printf '%s\n' "$SESSION_NAME" > "$EXPERIMENT_ROOT/tmux_session"
echo "Started tmux session: $SESSION_NAME"
echo "GPUs: $GPUS_VALUE; seeds: $SEEDS_VALUE"
echo "Log: $launcher_log"
