#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

unset PYTHONPATH
source .venv/bin/activate

export SDL_VIDEODRIVER=dummy
export SDL_AUDIODRIVER=dummy
export STABLEWM_HOME="$ROOT/checkpoints"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

python scripts/eval_pusht_unified.py \
    --method cem \
    --device auto \
    --repo-dir "$ROOT/third_party/cjepa" \
    --cache-dir "$STABLEWM_HOME" \
    --output-dir "$ROOT/outputs/cem" \
    "$@"
