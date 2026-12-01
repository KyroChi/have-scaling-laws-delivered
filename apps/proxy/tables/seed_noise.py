"""Seed noise at 4M: one config over 10 model seeds, against the spread of the top 10 configs of the RSSL random
search (our rerun) and of the PTZS coordinate ascent. Standard deviations in mBPC."""
import numpy as np

from tablelib import ARMS, load, table
from common import coord_runs, random_search

rows = []
for a in ARMS:
    s = load(f"seed_noise_hd80_{a}.json")
    seeds = np.array(list(s["seeds"].values()))
    rs = np.sort([b for _, b in random_search(a) if np.isfinite(b)])[:10]
    ca = np.sort([b for *_, b in coord_runs(a) if np.isfinite(b)])[:10]
    rows.append([a, f"{1e3 * seeds.std(ddof=1):.2f}", f"{1e3 * rs.std(ddof=1):.1f}", f"{1e3 * ca.std(ddof=1):.1f}",
                 f"{s['hp']}"])
table(["arm", "10 seeds, one config", "random search top 10", "coordinate ascent top 10", "seed config"], rows)
