"""Seed noise vs top-10 spread at 4M: one config over 10 seeds, the top 10 of the RSSL random search (our
rerun), and the top 10 of our coordinate ascent. Each column is shown as mBPC above its own best."""
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import ARMS, COLOR, MUTED, OURS_C, RESULTS, RSSL_C, coord_runs, random_search, save

rng = np.random.default_rng(0)
fig, axes = plt.subplots(1, 2, figsize=(11, 5), dpi=200, sharey=True)
for ax, arm in zip(axes, ARMS):
    seeds = np.array(list(json.load(open(RESULTS / f"seed_noise_hd80_{arm}.json"))["seeds"]
                          .values()))
    theirs = np.sort([b for _, b in random_search(arm) if np.isfinite(b)])[:10]
    ours = np.sort([b for _, _, b in coord_runs(arm) if np.isfinite(b)])[:10]
    cols = [("one config,\n10 seeds", seeds, MUTED), ("random search\ntop 10", theirs, RSSL_C),
            ("coordinate ascent\ntop 10", ours, OURS_C)]
    for i, (name, v, c) in enumerate(cols):
        d = 1e3 * (v - v.min())
        hollow = c == RSSL_C
        ax.scatter(i + rng.uniform(-0.12, 0.12, d.size), d, s=34, facecolor="white" if hollow else c, edgecolor=c,
                   alpha=0.8, lw=1.2 if hollow else 0)
        ax.text(i, d.max() * 1.25 + 0.6, f"sd {1e3 * v.std(ddof=1):.1f}\nmax {d.max():.1f}", ha="center",
                va="bottom", fontsize=8, color=c)
        print(f"{arm} {name.replace(chr(10), ' ')}: sd {1e3 * v.std(ddof=1):.1f} mBPC, range {d.max():.1f}, "
              f"best {v.min():.4f}")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([n for n, _, _ in cols], fontsize=8.5)
    ax.set_xlim(-0.6, len(cols) - 0.4)
    ax.set_yscale("symlog", linthresh=5)
    ax.set_ylim(-0.5, 400)
    ax.set_yticks([0, 2, 5, 10, 20, 50, 100, 200])
    ax.set_yticklabels(["0", "2", "5", "10", "20", "50", "100", "200"])
    ax.set_title({"prenorm": "Pre-norm", "postnorm": "Post-norm"}[arm], fontsize=11, color=COLOR[arm], fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("mBPC above that column's best")
fig.text(0.5, 0.01, "seed column: hd80 4M config, 32 TPP · random search: 40 TPP decayed · coordinate ascent: hd32n "
         "4M, 32 TPP", ha="center", fontsize=7.5, color=MUTED)
fig.tight_layout(rect=(0, 0.04, 1, 1))
save(fig, "seed_vs_top10.png")
