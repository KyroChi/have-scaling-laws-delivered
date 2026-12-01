"""RSSL fixed-architecture pre-norm ladder: each rung at its actual training FLOPs (6 * N_eff * D, from their Table 1
architectures) with an arrow to where nominal FLOPs (6 * N_nominal * D, as reported) place it. Zoomed on the small end
of the ladder, where the shift is largest. Floored law fit to the six rungs <= 134M on each axis."""
import math

import matplotlib
import numpy as np
from scipy.optimize import curve_fit

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from common import INK, MUTED, RSSL_C, RSSL_LS, save

VOCAB, CTX = 50536, 1024
# (log2 nominal, dim, layers, BPC), digitized from RSSL v2 Fig 2 (+LR decay), Table 1 architectures
RSSL = [(22, 64, 2, 1.3885), (23, 128, 4, 1.1983), (24, 256, 4, 1.0797), (25, 384, 6, 0.9748),
        (26, 512, 10, 0.8968), (27, 768, 12, 0.8252), (28, 1024, 16, 0.7576)]
LABEL = ["4M", "8M", "17M", "34M", "67M", "134M", "268M"]


def n_eff(d, L):
    return 12 * L * d**2 + d * (VOCAB + CTX * L)


def law(logc, eps, loga, alpha):
    return eps + np.exp(loga - alpha * logc)


def fit(c, y):
    return curve_fit(law, np.log(c), y, p0=(0.5, 10.0, 0.13), bounds=([0, -50, 0], [min(y), 100, 1]),
                     maxfev=200000)[0]


k = np.array([r[0] for r in RSSL])
y = np.array([r[3] for r in RSSL])
tokens = 40 * 2.0**k
c_act = np.array([6 * n_eff(d, L) for _, d, L, _ in RSSL]) * tokens
c_nom = 6 * 2.0**k * tokens
p_act, p_nom = fit(c_act[:-1], y[:-1]), fit(c_nom[:-1], y[:-1])
for i in range(len(RSSL)):
    print(f"{LABEL[i]}: actual {c_act[i]:.3e}  nominal {c_nom[i]:.3e}  nominal/actual {c_nom[i] / c_act[i]:.3f}")
for name, p in (("actual", p_act), ("nominal", p_nom)):
    pred = float(law(math.log(c_act[-1] if name == "actual" else c_nom[-1]), *p))
    print(f"{name}: eps {p[0]:.3f} alpha {p[2]:.3f}  268M pred {pred:.4f} err {1e3 * (pred - y[-1]):+.1f} mBPC")

SHOW = 4  # rungs drawn: 4M .. 34M
fig, ax = plt.subplots(figsize=(10.5, 6.8), dpi=200)
xs = np.logspace(math.log10(c_act[0] / 1.25), math.log10(c_nom[SHOW - 1] * 1.25), 300)
ax.plot(xs, law(np.log(xs), *p_act), color=MUTED, lw=2.4, zorder=2)
ax.plot(xs, law(np.log(xs), *p_nom), color=RSSL_C, lw=2.4, ls=RSSL_LS, zorder=2)
for i in range(SHOW):
    pct = 100 * (c_nom[i] / c_act[i] - 1)
    ax.scatter([c_act[i]], [y[i]], s=150, color=MUTED, zorder=4)
    ax.scatter([c_nom[i]], [y[i]], s=150, color="white", edgecolors=RSSL_C, lw=2.4, zorder=4)
    if abs(pct) > 5:
        ax.annotate("", xy=(c_nom[i], y[i]), xytext=(c_act[i], y[i]), zorder=3,
                    arrowprops=dict(arrowstyle="-|>", color=RSSL_C, lw=2.6, mutation_scale=22,
                                    shrinkA=7, shrinkB=8))
    ax.annotate(f"{LABEL[i]}\n{pct:+.0f}%", (math.sqrt(c_act[i] * c_nom[i]), y[i]), xytext=(0, 14),
                textcoords="offset points", ha="center", va="bottom", fontsize=13, fontweight="bold",
                color=RSSL_C if abs(pct) > 5 else MUTED, linespacing=1.15)
ax.set_xscale("log")
ax.set_yscale("log")
ax.minorticks_off()
ax.set_xlim(xs[0], xs[-1])
ax.set_ylim(0.93, 1.45)
ax.set_yticks([0.95, 1.0, 1.1, 1.2, 1.3, 1.4])
ax.set_yticklabels(["0.95", "1.00", "1.10", "1.20", "1.30", "1.40"])
ticks = [3e15, 1e16, 3e16, 1e17, 3e17]
ax.set_xticks(ticks)
ax.set_xticklabels([f"{t:.0e}".replace("e+", "e") for t in ticks])
ax.set_xlabel("training compute (FLOPs)", fontsize=12)
ax.set_ylabel("WSD-decayed validation BPC", fontsize=12)
ax.set_title("RSSL's fixed-architecture ladder: actual vs reported compute", fontsize=14, fontweight="bold",
             color=INK, loc="left")
ax.legend(handles=[Line2D([], [], color=MUTED, lw=2.4, marker="o", ms=10,
                          label=f"actual FLOPs (Table 1 architectures): α = {p_act[2]:.3f}"),
                   Line2D([], [], color=RSSL_C, lw=2.4, ls=RSSL_LS, marker="o", ms=10, mfc="white",
                          label=f"nominal FLOPs (as reported): α = {p_nom[2]:.3f}")],
          fontsize=11, frameon=False, loc="upper right")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(True, axis="y", alpha=0.25)
fig.text(0.01, 0.01, "Arrows: from each rung's actual training FLOPs (6·N_eff·D) to the nominal FLOPs (6·N·D) it is "
         "reported at. Laws: floored L = ε + A·C^−α fit to the six rungs 4M–134M;\nzoomed on 4M–34M. RSSL: "
         "Lourie et al. 2026 v2, Fig 2 (+ LR decay), digitized from SVG; D = 40 × N_nominal.", fontsize=8,
         color=MUTED, linespacing=1.4)
fig.tight_layout(rect=(0, 0.05, 1, 1))
from overlap_check import check
issues = check(fig, markers=False)
print("\n".join(issues) if issues else "NO OVERLAPS")
save(fig, "ladder_nominal_shift.png")
