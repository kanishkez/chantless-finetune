#!/usr/bin/env bash
# Chantless + its pinned llama.cpp, the base model, and the BIRD / Spider data. Needs uv, an NVIDIA GPU and nvcc.
set -euo pipefail
source "$(dirname "$0")/env.sh"

[ -d .venv ] || uv venv .venv --python 3.12
uv pip install --python "$PY" -r requirements.txt

[ -d "$CHANTLESS" ] || git clone https://github.com/DeusExperiments/chantless "$CHANTLESS"
git -C "$CHANTLESS" checkout 510b62e
[ -d "$CHANTLESS/.venv" ] || uv venv "$CHANTLESS/.venv" --python 3.13
uv pip install --python "$CHANTLESS/.venv/bin/python" cmake ninja gguf sentencepiece protobuf -e "$CHANTLESS"
[ -x "$WORK/toolchain/bin/traj-kl" ] || bash "$CHANTLESS/scripts/build_toolchain.sh" --backend cuda --prefix "$WORK/toolchain"

.venv/bin/hf download Qwen/Qwen3-4B --local-dir "$WORK/Qwen3-4B"

mkdir -p "$WORK/data" && cd "$WORK/data"
BIRD=https://bird-bench.oss-cn-beijing.aliyuncs.com
if [ ! -d dev_20240627 ]; then
  curl -fL --retry 5 -o dev.zip $BIRD/dev.zip && unzip -q dev.zip
  (cd dev_20240627 && unzip -q dev_databases.zip)
fi
if [ ! -d train ]; then
  curl -fL --retry 5 -C - -o train.zip $BIRD/train.zip && unzip -q train.zip
  (cd train && unzip -q train_databases.zip)
fi
# Spider 1.0: download spider_data.zip from https://yale-lily.github.io/spider and put it in work/data/
[ -d spider_data ] || { [ -f spider_data.zip ] && unzip -q spider_data.zip; } || { echo "missing work/data/spider_data.zip"; exit 1; }

cd "$REPO"
"$PY" splits/make_splits.py --from-ids
"$PY" splits/make_exam_placeholder.py
for s in dev search select; do "$PY" eval/gold_cache.py splits/$s.jsonl; done
