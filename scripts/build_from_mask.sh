#!/usr/bin/env bash
# build_from_mask.sh MASK.json OUT.gguf [IMATRIX]   skips the gate; these are diagnostics, not Chantless results
# MASK can be one of masks/*.json or a run's search_result.json. Default imatrix: the one the uniform quants use.
set -euo pipefail
mask=$(realpath "$1"); out=$(realpath -m "$2"); im=${3:+$(realpath "$3")}
source "$(dirname "$0")/env.sh"
python3 -c 'import json, sys; m = json.load(open(sys.argv[1])); json.dump(m.get("mask", m), open(sys.argv[2], "w"))' "$mask" "$WORK/mask.json"
cd "$CHANTLESS/mvp"
chantless build --source "$WORK/gguf/ft-bf16.gguf" --mask "$WORK/mask.json" --out "$out" \
  --imatrix "${im:-$WORK/gguf/train.imatrix.gguf}" --llama-bin "$LLAMA_BIN" --work "$WORK/build-tmp"
