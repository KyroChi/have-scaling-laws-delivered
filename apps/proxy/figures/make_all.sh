#!/usr/bin/env bash
# Regenerate every figure in the paper from apps/proxy/results/.
#   bash apps/proxy/figures/make_all.sh [out_dir]    # default apps/proxy/figures/out
set -euo pipefail
cd "$(dirname "$0")"
OUT="${1:-${FIGURES_OUT:-out}}"
for f in headline_v3 anytime gap laws_vs_lourie crossover ladder_vs_rssl_ladder ladder_nominal_shift nominal_flops_band \
         search_flops seed_spread fanova_bars fanova_pairs coord_stages; do
  echo "== $f"
  python "$f.py" "$OUT"
done
