"""Our replication of the RSSL 4M random search: actual training FLOPs (6 * N_eff * D) vs decayed BPC,
with the nominal 4M budget (6 * 2^22 * 40 * 2^22) as a vertical line."""
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import COLOR, MUTED, RESULTS, RSSL_C, save

TITLE = {"prenorm": "Pre-norm", "postnorm": "Post-norm"}
NOMINAL = 6 * 2**22 * 40 * 2**22
YMAX = 2.0

runs = json.load(open(RESULTS / "final_decayed_k8.json"))
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=200, sharey=True)
for ax, arm in zip(axes, ("prenorm", "postnorm")):
    r = [x for x in runs[arm] if x["bpc"] is not None and np.isfinite(x["bpc"])]
    c = np.array([x["flops"] for x in r])
    y = np.array([x["bpc"] for x in r])
    shown = y <= YMAX
    ax.scatter(c[shown], y[shown], s=14, color=COLOR[arm], alpha=0.55, lw=0)
    b = np.argmin(y)
    ax.scatter(c[b], y[b], marker="x", s=70, color=RSSL_C, lw=2, zorder=3, label=f"best {y[b]:.4f}")
    ax.axvline(NOMINAL, color=MUTED, ls=(0, (4, 3)), lw=1.2, label=f"nominal 4M: {NOMINAL:.2e}")
    ax.set_xticks(np.arange(3.8e15, 4.81e15, 0.2e15))
    ax.xaxis.set_major_formatter(lambda v, _: f"{v / 1e15:.1f}")
    ax.set_ylim(1.30, YMAX)
    ax.set_title(f"{TITLE[arm]}: {len(runs[arm])} draws ({(~shown).sum()} above {YMAX} BPC, "
                 f"{len(runs[arm]) - len(r)} diverged, not shown)", fontsize=9.5)
    ax.set_xlabel("actual training FLOPs, 6·N_eff·D (×10¹⁵; D = 40 × 2²² tokens)")
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    print(f"{arm}: flops {c.min():.3e}..{c.max():.3e} ({c.min() / NOMINAL:.2f}..{c.max() / NOMINAL:.2f} x nominal); "
          f"best {y[b]:.4f} at {c[b]:.3e} ({c[b] / NOMINAL:.2f} x)")
axes[0].set_ylabel("WSD-decayed validation BPC")
fig.tight_layout()
save(fig, "random_search_flops.png")
