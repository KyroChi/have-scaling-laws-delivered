#!/usr/bin/env bash
# Lourie et al.'s random-search protocol at 4M (our rerun): 128 pre-norm + 511 post-norm sampled configs, each a
# constant-LR main run with 8 checkpoints plus a decay branch off every checkpoint (~5,300 single-GPU jobs, by far
# the largest experiment). Then reduce to one row per draw (the 40-TPP decay branch) for the figures and fANOVA.
#
# paper_protocol.py claims jobs through lock files under runs/paper4m, so the same command can run on any number
# of nodes at once against shared storage; rerunning resumes where it stopped.
set -euo pipefail
LINGUA="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$LINGUA"
[ -f .venv/bin/activate ] && source .venv/bin/activate
export WANDB_MODE=disabled PYTHONUNBUFFERED=1
R=${PROXY_ROOT:-runs}/paper4m

[ -f "$R/configs/order.txt" ] || bash apps/proxy/prep_paper4m.sh
python apps/proxy/paper_protocol.py --configs "$R/configs" --gpus "${GPUS:-0}"
python apps/proxy/collect_paper4m.py --runs "$R/runs" --out "$R"
