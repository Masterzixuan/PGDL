#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${MODEL:-pgdl}" # pgdl 
DATA="${DATA:?Set DATA to the input .pt or .nc file}"
CHECKPOINT="${CHECKPOINT:?Set CHECKPOINT to a trained .pth file}"
OUTPUT="${OUTPUT:?Set OUTPUT to a .zarr output directory}"
RE_STEPS="${RE_STEPS:-240}"
mkdir -p "$(dirname "$OUTPUT")"
python "$ROOT/Infer/infer_sm_re.py" --model "$MODEL" --data "$DATA" \
  --checkpoint "$CHECKPOINT" --config "$ROOT/Config/train.json" \
  --stats "$ROOT/Config/variables.json" --output "$OUTPUT" --re_steps "$RE_STEPS" "$@"
