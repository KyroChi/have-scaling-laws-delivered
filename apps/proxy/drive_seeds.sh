#!/usr/bin/env bash
# Seed noise at 4M, one arm: tune the hd80 4M config (base_depth_mup.yaml, d80/L2) by coordinate ascent
# (batch -> lr -> std -> wd), then rerun the tuned config with model.seed 10-19, data order fixed.
# Writes runs/seed_noise/hd80/<arm>/seed_results.json (per-seed BPC, mean, sd).
set -uo pipefail
ARM="${1:?arm: prenorm|postnorm}"
LINGUA="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$LINGUA"
[ -f .venv/bin/activate ] && source .venv/bin/activate
export WANDB_MODE=disabled PYTHONUNBUFFERED=1
R=${PROXY_ROOT:-runs}/seed_noise/hd80
COORD="$R/coord/$ARM/coord_results.json"

echo "[$ARM] === coord-ascent 4M hd80 (batch,lr,std,wd) $(date -u) ==="
python apps/proxy/coord_sweep.py --base apps/proxy/base_depth_mup.yaml --arms "$ARM" --out-root "$R/coord/$ARM" \
  --gpus "${GPUS:-0}"
[ -f "$COORD" ] || { echo "[$ARM] FATAL: no $COORD"; exit 1; }

echo "[$ARM] === seeds 10-19 $(date -u) ==="
python apps/proxy/seed_sweep.py --coord-results "$COORD" --arm "$ARM" --out-root "$R/$ARM" --gpus "${GPUS:-0}"
