#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")/.."

export PYTHONUNBUFFERED=1
export SDL_VIDEODRIVER=dummy

DEVICE="${DEVICE:-auto}"
CACHE="${CJEPA_CACHE_DIR:-checkpoints}"

echo "========================================"
echo "UNIFORM ACTOR-CRITIC FULL EXPERIMENT"
echo "========================================"

echo "[1/2] Staging official Push-T datasets"

python -u scripts/stage_uniform_slots.py \
    --cache-dir "$CACHE" \
    --output "$CACHE/uniform_staged" \
    --device "$DEVICE" \
    --trust-checkpoint

echo "[2/2] Training Actor-Critic"

for SEED in ${SEEDS:-0 1 2 3 4}; do

    echo "========================================"
    echo "STARTING SEED $SEED"
    echo "========================================"

    python -u scripts/train_uniform_full.py \
        --seed "$SEED" \
        --device "$DEVICE" \
        --cache-dir "$CACHE" \
        --slots-dir "$CACHE/uniform_staged" \
        --imag-horizon "${HORIZON:-3}" \
        --trust-checkpoint

    echo "[OK] Seed $SEED completed"

done

python - <<'PY'
import json
from pathlib import Path
import numpy as np

files = sorted(
    Path("results/uniform_full").glob(
        "uniform_h*_s*.json"
    )
)

for horizon in (0, 3):

    results = [
        json.loads(p.read_text())
        for p in files
        if f"_h{horizon}_" in p.name
    ]

    if not results:
        continue

    print(f"\nH={horizon}, Seeds={len(results)}")

    metrics = {
        "Success rate (%)": [
            r["success_rate"] for r in results
        ],
        "Final coverage (%)": [
            r["coverage_pct"]["final_mean"]
            for r in results
        ],
        "Latency (ms/step)": [
            r["inference_time_ms"]["per_env_step_ms"]
            for r in results
        ],
    }

    for name, values in metrics.items():
        std = np.std(values, ddof=1) if len(values) > 1 else 0
        print(f"{name}: {np.mean(values):.2f} ± {std:.2f}")

PY

echo "[OK] Requested experiments completed"
