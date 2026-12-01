"""Random-search draws needed for a 90% chance that at least one draw lands within the noise band of the PTZS 4M
optimum, from our rerun of RSSL's 4M search.

A draw is a hit if its final BPC <= PTZS 4M BPC + one seed-noise standard deviation (seed_noise_hd80_*.json).
With per-draw hit rate p, n = ln(0.1) / ln(1 - p). With zero hits, p is bounded by the one-sided 95% upper limit
p_95 = 1 - 0.05^(1/draws), which gives a lower bound on n."""
import math

import numpy as np

from tablelib import ARMS, load, table

search, ptzs = load("final_decayed_k8.json"), load("ptzs_ladder.json")


def n90(p):
    return math.log(0.1) / math.log1p(-p)


rows = []
for a in ARMS:
    seeds = np.array(list(load(f"seed_noise_hd80_{a}.json")["seeds"].values()))
    sigma = seeds.std(ddof=1)
    target = ptzs[a][0] + sigma
    bpc = np.array([r["bpc"] if r["bpc"] is not None else np.nan for r in search[a]])
    draws, hits = len(bpc), int(np.sum(np.isfinite(bpc) & (bpc <= target)))
    p = hits / draws
    p95 = 1 - 0.05 ** (1 / draws)
    rows.append([a, f"{ptzs[a][0]:.4f}", f"{1e3 * sigma:.2f}", f"{target:.4f}", f"{np.nanmin(bpc):.4f}",
                 f"{hits}/{draws}", f"{p:.4f}", f"{n90(p):.0f}" if hits else "∞ (no hits)",
                 "" if hits else f"{p95:.4f}", "" if hits else f"≥ {n90(p95):.0f}"])
table(["arm", "PTZS 4M BPC", "seed σ (mBPC)", "hit if BPC ≤", "best draw", "hits", "p", "n for 90%",
       "p, 95% upper limit", "n for 90% at that limit"], rows)
