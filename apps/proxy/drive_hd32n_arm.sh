#!/usr/bin/env bash
# hd32n ladder: hd32 shapes at the paper's NOMINAL token budget (head_dim 32 -> 64 -> 128, aspect 16), muP + CompleteP + muP attention scale, one arm
# 4M coord-ascent (batch -> lr -> std -> wd) -> constant-LR ckpt runs
# (4M dp1, 34M dp2, 134M dp6) -> stable ckpt eval -> decay-branch the 6 largest ckpts per scale.
# GPUS=0 (default) uses every visible GPU; see README.md for running on one GPU.
set -uo pipefail
ARM="${1:?arm: prenorm|postnorm}"
LINGUA="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$LINGUA"
[ -f .venv/bin/activate ] && source .venv/bin/activate
export WANDB_MODE=disabled PYTHONUNBUFFERED=1
ROOT=${PROXY_ROOT:-runs}/hd32n
CROOT="$ROOT/coord/$ARM"
KROOT="$ROOT/ckpt/$ARM"
mkdir -p "$CROOT" "$KROOT"


echo "[$ARM] === coord-ascent 4M hd32n (nominal tokens) (batch,lr,std,wd) $(date -u) ==="
python apps/proxy/coord_sweep.py --base apps/proxy/base_hd32_mup.yaml --arms "$ARM" --horizon-n 4194304 \
  --out-root "$CROOT" --gpus "${GPUS:-0}"
COORD="$CROOT/coord_results.json"
[ -f "$COORD" ] || { echo "[$ARM] FATAL: no $COORD"; exit 1; }
echo "[$ARM] coord done: $(python -c "import json;print(json.load(open('$COORD'))['final_best'])")"

echo "[$ARM] === ckpt runs 4M/34M/134M $(date -u) ==="
python apps/proxy/ckpt_sweep.py --ladder hd32n --param mup --arms "$ARM" --coord-results "$COORD" \
  --out-root "$KROOT" --gpus "${GPUS:-0}" || { echo "[$ARM] FATAL: ckpt_sweep"; exit 1; }

echo "[$ARM] === stable ckpt eval $(date -u) ==="
python apps/proxy/ckpt_eval.py --manifest "$KROOT/ckpt_manifest.json" --gpus "${GPUS:-0}"

echo "[$ARM] === decay branches $(date -u) ==="
python apps/proxy/decay_existing.py --arm "$ARM" --ckpt-root "$KROOT" --gpus "${GPUS:-0}"
echo "[$ARM] === DONE $(date -u) ==="
