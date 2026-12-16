#!/usr/bin/env bash
# render_config.sh CONFIG RUN_ID [BUDGET_BYTES] -> prints the path of the filled-in config
set -euo pipefail
source "$(dirname "$0")/env.sh"
out=$WORK/runs/$2.yaml; sha=
if grep -q @BASE_SHA@ "configs/$1.yaml"; then sha=$(sha256sum "$WORK/gguf/base-bf16.gguf" | cut -c1-64); fi
sed -e "s#@WORK@#$WORK#g; s#@REPO@#$REPO#g; s#@RUN_ID@#$2#g; s#@BUDGET@#${3:-2075618048}#g; s#@BASE_SHA@#$sha#g" "configs/$1.yaml" > "$out"
echo "$out"
