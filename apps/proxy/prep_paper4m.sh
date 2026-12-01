#!/usr/bin/env bash
# Write Lourie et al.'s 4M prenorm (128) + postnorm (511) configs and the run priority order:
# pre/post index i interleaved for i < 128 (the shared, directly comparable configs), then post 128..510.
set -euo pipefail
LINGUA="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$LINGUA"
[ -f .venv/bin/activate ] && source .venv/bin/activate
R=${PROXY_ROOT:-runs}/paper4m
python apps/proxy/generate_configs.py --out $R/configs --dump-root $R/runs --scales 4M
python - <<PY
lines = []
for i in range(511):
    if i < 128:
        lines.append(f"prenorm/4M/run_{i:04d}.yaml")
    lines.append(f"postnorm/4M/run_{i:04d}.yaml")
open("$R/configs/order.txt", "w").write("\n".join(lines) + "\n")
open("$R/configs/order_smoke.txt", "w").write("prenorm/4M/run_0000.yaml\n")
print(len(lines), "mains in order.txt")
PY
