#!/usr/bin/env bash
# chantless_search.sh CONFIG RUN_ID BUDGET_BYTES     (FIX_FLOORS=1 applies scripts/fix_floors.py before the search)
#   budgets: 2075618048 = uniform Q3_K_M, 1962896128 = uniform IQ3_M
#   with-floors            Chantless defaults, no vocab trim
#   floors-off             quant-only, floors ignored
#   quant-only             quant-only, floors on; meant for FIX_FLOORS=1
# The gate fails on all of these, so freeze refuses. build_from_mask.sh builds the plan anyway, for diagnosis only.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cfg=$(bash scripts/render_config.sh "$1" "$2" "$3")
extract() { (cd "$CHANTLESS/mvp" && chantless extract --config "$cfg" "$@"); }
if [ "${FIX_FLOORS:-0}" = 1 ]; then
  extract --upto sanity
  python3 scripts/fix_floors.py "$WORK/runs/$2"
fi
extract --upto search
