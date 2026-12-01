"""Pre- vs post-norm floored laws (independent eps per curve, 3 endpoints each) for RSSL (digitized Fig 21, Fig 15 in v1) and PTZS,
extrapolated. RSSL's curves cross at large compute; PTZS's cross between 4M and 34M. x-range is centered (in log) on
the RSSL crossover."""
import math

import matplotlib
import numpy as np
from scipy.optimize import brentq, curve_fit

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from common import INK, MUTED, OURS_C, POST, PRE, RSSL_C, RSSL_LS, SPINE, save

X = np.array([6 * 2**k * 40 * 2**k for k in (22, 25, 27)], dtype=float)
DATA = {"RSSL": {"pre": [1.3236, 0.9697, 0.8225], "post": [1.3562, 1.0153, 0.8582]},
        "ours": {"pre": [1.32693, 0.96980, 0.81781], "post": [1.32632, 0.97356, 0.82742]}}
SHOW = {"RSSL": "RSSL", "ours": "PTZS"}
STYLE = {"RSSL": dict(ls=RSSL_LS, lw=1.9, filled=False), "ours": dict(ls="-", lw=2.6, filled=True)}


def law(logc, eps, loga, alpha):
    return eps + np.exp(loga - alpha * logc)


def fit(c, y):
    p, _ = curve_fit(law, np.log(c), y, p0=(0.5, 10.0, 0.13), bounds=([0, -50, 0], [min(y), 100, 1]), maxfev=200000)
    return p


def crossovers(pp, qq, lo, hi):
    g = lambda lc: law(lc, *qq) - law(lc, *pp)
    grid = np.linspace(math.log(lo), math.log(hi), 4000)
    v = g(grid)
    return [math.exp(brentq(g, grid[i], grid[i + 1])) for i in np.where(np.sign(v[:-1]) != np.sign(v[1:]))[0]]


P = {who: {arm: fit(X, np.array(DATA[who][arm])) for arm in ("pre", "post")} for who in DATA}
XO = {who: crossovers(P[who]["pre"], P[who]["post"], 1e15, 1e40) for who in DATA}
c_star = XO["RSSL"][0]
lo = 1.5e15
hi = c_star**2 / lo
for who in P:
    for arm in P[who]:
        print(f"{who} {arm}: eps {P[who][arm][0]:.3f} alpha {P[who][arm][2]:.3f}")
    print(f"{who} crossovers: " + ", ".join(f"{c:.3e} FLOPs (N≈{math.sqrt(c / 240):.2e})" for c in XO[who]))

xs = np.logspace(math.log10(lo), math.log10(hi), 500)
fitted = (xs >= X[0]) & (xs <= X[-1])
fig, ax = plt.subplots(figsize=(11, 6.8), dpi=200)
for who in DATA:
    st = STYLE[who]
    for arm, c in (("pre", PRE), ("post", POST)):
        y = law(np.log(xs), *P[who][arm])
        ax.plot(xs, np.where(fitted, y, np.nan), color=c, ls=st["ls"], lw=st["lw"], zorder=2)
        ax.plot(xs, np.where(fitted, np.nan, y), color=c, ls=st["ls"], lw=st["lw"] * 0.85, alpha=0.55, zorder=2)
        ax.scatter(X, DATA[who][arm], s=60, zorder=3, color=c if st["filled"] else "white", edgecolors=c, lw=1.8,
                   marker="o" if st["filled"] or arm == "pre" else "X")
ax.axvspan(X[0], X[-1], color=SPINE, alpha=0.15, lw=0, zorder=0)
ax.text(math.sqrt(X[0] * X[-1]), 1.42, "fitted range\n(4M–134M)", ha="center", va="top", fontsize=9, color=MUTED)
for who, xs_who, off in (("RSSL", XO["RSSL"], (16, 26)), ("ours", [c for c in XO["ours"] if c > X[0]], (18, 40))):
    for c in xs_who:
        yv = law(math.log(c), *P[who]["pre"])
        ours = who == "ours"
        ax.scatter([c], [yv], s=110, color=OURS_C if ours else "white", edgecolors=OURS_C if ours else RSSL_C,
                   lw=1.8, zorder=5, marker="o" if ours else "D")
        ax.annotate(f"{SHOW[who]} crossover\n{c:.1e} FLOPs\n≈ {math.sqrt(c / 240) / 1e6:,.0f}M params",
                    (c, yv), xytext=off, textcoords="offset points", fontsize=9.5, color=INK,
                    arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
for who, arm, c, va in (("RSSL", "post", POST, "top"), ("RSSL", "pre", PRE, "bottom")):
    eps = P[who][arm][0]
    ax.axhline(eps, color=c, lw=0.8, ls=":", alpha=0.8)
    ax.text(hi / 1.15, eps, f"RSSL {arm}-norm floor {eps:.3f}", color=c, fontsize=8.5, ha="right", va=va)
ax.set_xscale("log")
ax.set_xlim(lo, hi)
ax.set_ylim(0.3, 1.45)
ax.set_xlabel("training compute (FLOPs, nominal 6·N·D, 40 tokens/param)", fontsize=11)
ax.set_ylabel("validation bits per character", fontsize=11)
ax.set_title("Same law, same three scales: both pairs of curves cross, in opposite directions", fontsize=12.5,
             fontweight="bold", color=INK, loc="left")
ax.legend(handles=[Line2D([], [], color=INK, lw=2.6, marker="o", label="PTZS (fit)"),
                   Line2D([], [], color=INK, lw=1.9, ls=RSSL_LS, marker="o", mfc="white", label="RSSL (fit to Fig 21)"),
                   Line2D([], [], color=PRE, lw=6, label="pre-norm"), Line2D([], [], color=POST, lw=6, label="post-norm")],
          fontsize=9.5, frameon=False, loc="lower left")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(True, axis="y", alpha=0.25)
fig.text(0.01, 0.01, "Independent floored law L = ε + A·C^−α per curve, 3 endpoints each (exactly determined). "
         "Faded = extrapolation outside 4M–134M.", fontsize=7.8, color=MUTED)
fig.tight_layout(rect=(0, 0.03, 1, 1))
save(fig, "rssl_crossover.png")
