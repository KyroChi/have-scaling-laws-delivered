#!/usr/bin/env bash
# Print every table (and the numbers quoted in the text) from apps/proxy/results/ as markdown.
#   bash apps/proxy/tables/make_all_tables.sh > tables.md
set -euo pipefail
cd "$(dirname "$0")"
for f in method_comparison model_quality heldout_268m ladder_cost laws nominal_flops seed_noise search_draws fanova coord_stages; do
  echo "# $f"
  echo
  python "$f.py"
done
