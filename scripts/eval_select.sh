#!/usr/bin/env bash
# eval_select.sh MODEL.gguf TAG -> results/preds/TAG.jsonl, with timed-out queries re-run once afterwards.
set -euo pipefail
source "$(dirname "$0")/env.sh"
"$PY" eval/run_eval.py --model "$1" --hf-dir "$WORK/ft/merged" --data splits/select.jsonl --tag "$2"
"$PY" eval/rescore_timeouts.py "$2"
