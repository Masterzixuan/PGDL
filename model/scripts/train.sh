#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${MODEL:-pgdl}" # pgdl
TRAIN_DATA="${TRAIN_DATA:?Set TRAIN_DATA to the training .pt or .nc file}"
VAL_DATA="${VAL_DATA:?Set VAL_DATA to the validation .pt or .nc file}"
GPUS="${GPUS:-1}"
RUN_NAME="${RUN_NAME:-$MODEL}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/outputs/$MODEL}"
if [[ "$GPUS" -gt 1 ]]; then
  torchrun --standalone --nproc_per_node="$GPUS" "$ROOT/Train/train.py" \
    --model "$MODEL" --base_dir "$OUTPUT_DIR" --TrainData_dir "$TRAIN_DATA" \
    --ValData_dir "$VAL_DATA" --Task_name "$RUN_NAME" "$@"
else
  python "$ROOT/Train/train.py" \
    --model "$MODEL" --base_dir "$OUTPUT_DIR" --TrainData_dir "$TRAIN_DATA" \
    --ValData_dir "$VAL_DATA" --Task_name "$RUN_NAME" "$@"
fi
