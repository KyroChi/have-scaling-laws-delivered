#!/usr/bin/env bash
# 268M rung of the hd32n ladder (d640/L40, nominal 32 x 2^28 tokens), zero-shot from the 4M tunes, pre and post
# (data from prepare_data.sh) -> constant-LR main runs with 8 checkpoints -> stable checkpoint evals
# -> the final decay branch only (40 x nominal tokens).
set -uo pipefail
LINGUA="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$LINGUA"
[ -f .venv/bin/activate ] && source .venv/bin/activate
export WANDB_MODE=disabled PYTHONUNBUFFERED=1
R=${PROXY_ROOT:-runs}
K=$R/hd32n/ckpt268
mkdir -p "$K"

[ -f "$R/data/fineweb_edu_268m_shuffled/fineweb_edu_268m.chunk.00.jsonl" ] || { echo "FATAL: no 268M data; run apps/proxy/prepare_data.sh"; exit 1; }

python - <<EOF
import json
arms = {a: json.load(open(f"$R/hd32n/coord/{a}/coord_results.json"))["final_best"][a] for a in ("prenorm", "postnorm")}
json.dump({"final_best": arms}, open("$K/coord_results_both.json", "w"), indent=2)
print("HPs:", arms)
EOF

echo "=== 268M main runs $(date -u) ==="
python apps/proxy/ckpt_sweep.py --ladder hd32n --param mup --scales 268M --arms prenorm postnorm \
  --coord-results "$K/coord_results_both.json" --out-root "$K" --gpus "${GPUS:-0}" || { echo "FATAL: ckpt_sweep"; exit 1; }
echo "=== stable checkpoint evals $(date -u) ==="
python apps/proxy/ckpt_eval.py --manifest "$K/ckpt_manifest.json" --gpus "${GPUS:-0}"
echo "=== final decay branch $(date -u) ==="
python apps/proxy/decay_existing.py --arm prenorm postnorm --ckpt-root "$K" --scales 268M --keep 1 --gpus "${GPUS:-0}"
echo "=== DONE $(date -u) ==="
