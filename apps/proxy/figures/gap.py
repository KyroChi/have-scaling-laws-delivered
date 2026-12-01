"""Post-norm minus pre-norm BPC at each scale under the RSSL protocol (Fig 21, digitized) vs PTZS."""
import math

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import INK, MUTED, OURS_C, RSSL_C, RSSL_LS, save

N = np.array([2**22, 2**25, 2**27, 2**28], dtype=float)
LABELS = ["4M", "34M", "134M", "268M"]
OURS = {"pre": [1.32693, 0.96980, 0.81781, 0.7697], "post": [1.32632, 0.97356, 0.82742, 0.7790]}
THEIRS = {"pre": [1.3236, 0.9697, 0.8225], "post": [1.3562, 1.0153, 0.8582]}
DIGITIZE, SEED_SIGMA = 8.0, 1.8  # mBPC: Fig 15 read-off error per point; per-run seed sigma at 4M

ours = 1e3 * (np.array(OURS["post"]) - np.array(OURS["pre"]))
theirs = 1e3 * (np.array(THEIRS["post"]) - np.array(THEIRS["pre"]))
fig, ax = plt.subplots(figsize=(7.5, 5), dpi=200)
ax.axhline(0, color=MUTED, lw=0.9)
ax.errorbar(N[:3], theirs, yerr=math.sqrt(2) * DIGITIZE, fmt="D", ls=RSSL_LS, color=RSSL_C, mfc="white", mew=1.6, ms=7,
            capsize=4, lw=1.6, label="RSSL (Fig 21, digitized; bars ±√2·8 mBPC)")
ax.errorbar(N, ours, yerr=math.sqrt(2) * SEED_SIGMA, fmt="o-", color=OURS_C, ms=7, capsize=4, lw=1.6,
            label="PTZS, zero-shot from 4M (bars ±√2·σ_seed)")
for x, t in zip(N[:3], theirs):
    ax.annotate(f"{t:+.1f}", (x, t), xytext=(9, 4), textcoords="offset points", fontsize=8, color=RSSL_C)
for x, o in zip(N, ours):
    ax.annotate(f"{o:+.1f}", (x, o), xytext=(9, -11), textcoords="offset points", fontsize=8, color=OURS_C)
ax.set_xscale("log")
ax.set_xticks(N)
ax.set_xticklabels(LABELS)
ax.minorticks_off()
ax.set_xlabel("model scale (nominal N)")
ax.set_ylabel("Post-norm − pre-norm BPC (mBPC; > 0 means pre-norm is better)")
ax.set_title("The pre- vs post-norm gap depends on how well each arm is tuned", fontsize=10.5, color=INK)
ax.legend(fontsize=8, frameon=False, loc="upper right")
ax.set_ylim(-15, 65)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
print("ours", np.round(ours, 1), "theirs", np.round(theirs, 1))
save(fig, "prepost_gap.png")
