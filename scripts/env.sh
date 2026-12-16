# Shared paths, sourced by the other scripts. Everything large goes in work/ (gitignored).
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
WORK=${WORK:-$REPO/work}
PY=${PY:-$REPO/.venv/bin/python}            # training/eval venv (requirements.txt)
CHANTLESS=$WORK/chantless
export LLAMA_BIN=$WORK/toolchain/llama-afe77e18/build/bin
export LD_LIBRARY_PATH=$LLAMA_BIN:${LD_LIBRARY_PATH:-}
export PATH=$CHANTLESS/.venv/bin:$PATH
export PYTHONPATH=$REPO/chantless_env:$REPO/eval
mkdir -p "$WORK/gguf" "$WORK/runs" "$REPO/logs"
cd "$REPO"
