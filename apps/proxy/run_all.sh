#!/usr/bin/env bash
# Every experiment in the paper, in dependency order, one stage after another on whatever GPUs are visible
# (one GPU is fine). Each stage skips runs that already wrote a DONE marker, so rerunning resumes.
#
#   bash apps/proxy/run_all.sh              # everything
#   bash apps/proxy/run_all.sh hd32n 268m   # selected stages, in the order given
#
# Stages: data hd32n 268m seeds paper4m analysis. See README.md for what each produces.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
LINGUA="$(cd "$HERE/../.." && pwd)"; cd "$LINGUA"
[ -f .venv/bin/activate ] && source .venv/bin/activate
R=${PROXY_ROOT:-runs}
STAGES=("$@")
[ ${#STAGES[@]} -gt 0 ] || STAGES=(data hd32n 268m seeds paper4m analysis)

for s in "${STAGES[@]}"; do
  echo "##### stage $s $(date -u)"
  case $s in
    data)     bash "$HERE/prepare_data.sh" ;;
    hd32n)    for a in prenorm postnorm; do bash "$HERE/drive_hd32n_arm.sh" $a; done ;;
    268m)     bash "$HERE/drive_268m.sh" ;;
    seeds)    for a in prenorm postnorm; do bash "$HERE/drive_seeds.sh" $a; done ;;
    paper4m)  bash "$HERE/drive_paper4m.sh" ;;
    analysis) python apps/proxy/hp_importance.py --configs "$R/paper4m/configs" --results "$R/paper4m/final_decayed_k8.json" ;;
    *)        echo "unknown stage $s"; exit 1 ;;
  esac
done
echo "##### all stages done $(date -u)"
