#!/usr/bin/env bash
# LoRA fine-tune, merge, BF16 GGUFs, then the BIRD dev numbers (base, fine-tune, fine-tune + pipeline).
set -euo pipefail
source "$(dirname "$0")/env.sh"
"$PY" train/sft.py --model "$WORK/Qwen3-4B" --data splits/train.jsonl --out "$WORK/ft"

to_gguf() { "$CHANTLESS/.venv/bin/python" "$WORK/toolchain/llama-afe77e18/convert_hf_to_gguf.py" "$1" --outtype bf16 --outfile "$2"; }
to_gguf "$WORK/Qwen3-4B" "$WORK/gguf/base-bf16.gguf"
to_gguf "$WORK/ft/merged" "$WORK/gguf/ft-bf16.gguf"

"$PY" eval/run_eval.py --model "$WORK/gguf/base-bf16.gguf" --hf-dir "$WORK/Qwen3-4B" --data splits/dev.jsonl --tag dev-base
"$PY" eval/run_eval.py --model "$WORK/gguf/ft-bf16.gguf" --hf-dir "$WORK/ft/merged" --data splits/dev.jsonl --tag dev-finetune
"$PY" eval/rescore_timeouts.py dev-base dev-finetune
"$PY" eval/pipeline_eval.py --model "$WORK/gguf/ft-bf16.gguf" --hf-dir "$WORK/ft/merged" --data splits/dev.jsonl --tag dev-pipeline --k 8
