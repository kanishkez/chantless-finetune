#!/usr/bin/env bash
# floor_check.sh base-bird|base-bfcl     runs Chantless up to the floor phase only, no search
set -euo pipefail
source "$(dirname "$0")/env.sh"
cfg=$(bash scripts/render_config.sh "floor-check-$1" "floor-$1")
(cd "$CHANTLESS/mvp" && chantless extract --config "$cfg" --upto sanity)
"$CHANTLESS/.venv/bin/python" scripts/floor_table.py "$1" "$WORK/runs/floor-$1"
