"""The 4M recipe: BPC along each coordinate-ascent stage (batch -> LR -> init std -> WD), pre- and post-norm."""
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import ARMS, COLOR, MUTED, RESULTS, save

CAP = 2.0
NAME = {"prenorm": "pre-norm", "postnorm": "post-norm"}
XLABEL = {"batch": "batch (sequences)", "lr": "learning rate", "std": "init std (μP base)", "wd": "weight decay"}
res = {a: json.load(open(RESULTS / f"hd32n_coord_{a}.json")) for a in ARMS}
order = res["prenorm"]["order"]
fig, axes = plt.subplots(1, len(order), figsize=(16, 4.3), dpi=200)
for i, (ax, coord) in enumerate(zip(axes, order)):
    anchor = {}
    for arm in ARMS:
        st = next(s for s in res[arm]["stages"] if s["coord"] == coord)
        a = st["arms"][arm]
        v = np.array([s["val"] for s in a["scored"]], dtype=float)
        y = np.array([s["bpc"] if s["bpc"] is not None else np.inf for s in a["scored"]], dtype=float)
        ok = np.isfinite(y) & (y <= CAP)
        ax.plot(v[ok], y[ok], "o-", color=COLOR[arm], ms=4.5, lw=1.4, label=NAME[arm])
        ax.scatter(v[~ok], np.full((~ok).sum(), CAP), marker="^", s=30, color=COLOR[arm], alpha=0.6)
        ax.scatter(a["best_val"], a["best_bpc"], s=150, facecolor="none", edgecolor=COLOR[arm], lw=1.8, zorder=4)
        prev = {k: val for k, val in res[arm]["defaults"].items()}
        for s in res[arm]["stages"]:
            if s["coord"] == coord:
                break
            prev[s["coord"]] = s["arms"][arm]["best_val"]
        anchor[arm] = ", ".join(f"{k} {prev[k]:g}" for k in order if k != coord)
    ax.set_xscale("log", base=2 if coord == "batch" else 10)
    if coord == "batch":
        ax.set_xticks(res["prenorm"]["grids"]["batch"])
        ax.set_xticklabels([str(b) for b in res["prenorm"]["grids"]["batch"]])
        ax.minorticks_off()
    ax.set_xlabel(XLABEL[coord])
    ax.set_title(f"{i + 1}. {coord}", fontsize=11, fontweight="bold", loc="left")
    ax.text(0.0, -0.30, "\n".join(f"{NAME[a]}: {anchor[a]}" for a in ARMS), transform=ax.transAxes, fontsize=7,
            color=MUTED, va="top")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("validation BPC (32 TPP)")
axes[0].legend(fontsize=8, frameon=False)
fig.text(0.5, 0.005, f"circles: value carried forward · triangles: diverged or > {CAP} BPC · grey text: values held "
         "fixed during that stage", ha="center", fontsize=8, color=MUTED)
fig.tight_layout(rect=(0, 0.1, 1, 1))
save(fig, "coord_stages.png")
