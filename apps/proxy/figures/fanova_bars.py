"""fANOVA-style main effects (hp_importance.py) on our 4M rerun of the RSSL random search, as bars."""
import json
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import ARMS, COLOR, HERE, MUTED, RESULTS, SPINE, save
from search_features import NAMES, load

sys.path.insert(0, str(HERE.parent))
from hp_importance import importance

NAME = {"prenorm": "pre-norm", "postnorm": "post-norm"}
eff = {}
for arm in ARMS:
    X, y = load(arm)
    oob, me, _ = importance(X, y)
    eff[arm] = (oob, me)
    print(f"{arm}: n={len(y)} OOB R^2 {oob:.2f}; " + ", ".join(f"{n} {v:.1%}" for n, v in zip(NAMES, me))
          + f"; interactions {1 - me.sum():.0%}")

order = np.argsort(-(eff["prenorm"][1] + eff["postnorm"][1]))
labels = [NAMES[j] for j in order] + ["interactions\n(not attributed)"]
fig, ax = plt.subplots(figsize=(8, 5.6), dpi=200)
ypos = np.arange(len(labels))[::-1]
h = 0.38
for k, arm in enumerate(ARMS):
    oob, me = eff[arm]
    vals = np.r_[me[order], 1 - me.sum()] * 100
    colors = [COLOR[arm]] * len(order) + [SPINE]
    ax.barh(ypos + (h / 2 if k == 0 else -h / 2), vals, height=h, color=colors, edgecolor=COLOR[arm], lw=0.8,
            label=f"{NAME[arm]} ({len(json.load(open(RESULTS / 'final_decayed_k8.json'))[arm])} draws, "
                  f"surrogate OOB R² {oob:.2f})")
    for yy, v in zip(ypos + (h / 2 if k == 0 else -h / 2), vals):
        ax.text(v + 0.6, yy, f"{v:.1f}%" if v < 10 else f"{v:.0f}%", va="center", fontsize=7.5, color=MUTED)
ax.set_yticks(ypos)
ax.set_yticklabels(labels)
ax.set_xlabel("share of the surrogate's variance (%)")
ax.set_title("Main effects across the RSSL 4M search space (our rerun)", fontsize=10.5)
ax.legend(fontsize=8, frameon=False, loc="lower right")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
save(fig, "fanova_main_effects.png")
