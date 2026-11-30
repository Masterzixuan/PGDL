#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${MODEL:-pgdl}" # pgdl
DATA="${DATA:?Set DATA to the input .pt or .nc file}"
CHECKPOINT="${CHECKPOINT:?Set CHECKPOINT to a trained .pth file}"
OUTPUT="${OUTPUT:?Set OUTPUT to a .nc output file}"
mkdir -p "$(dirname "$OUTPUT")"
python "$ROOT/Infer/infer_sm.py" --model "$MODEL" --data "$DATA" \
  --checkpoint "$CHECKPOINT" --config "$ROOT/Config/train.json" \
  --stats "$ROOT/Config/variables.json" --output "$OUTPUT" "$@"
