#!/usr/bin/env bash
# Uniform quants of the fine-tune (imatrix from 600 training examples), scored on the select split.
set -euo pipefail
source "$(dirname "$0")/env.sh"
G=$WORK/gguf; IM=$G/train.imatrix.gguf
"$PY" scripts/make_calib.py splits/train.jsonl "$G/calib.txt" 600
"$LLAMA_BIN/llama-imatrix" -m "$G/ft-bf16.gguf" -f "$G/calib.txt" -o "$IM" -ngl 99 -c 2048
for q in ${*:-Q4_K_M Q4_K_S Q3_K_M IQ3_M IQ3_XXS Q2_K IQ2_M}; do
  "$LLAMA_BIN/llama-quantize" --imatrix "$IM" "$G/ft-bf16.gguf" "$G/ft-$q.gguf" "$q" 16
  bash scripts/eval_select.sh "$G/ft-$q.gguf" "uniform-$q"
done
