"""Headline figure v3: same data and panels as headline_v2 with a tighter layout, larger hero numbers, and PTZS / RSSL
labels. (A) floored scaling laws and (C) total compute on top, (B) the 4M random search vs PTZS full-width below."""
import json
import math

import matplotlib
import numpy as np
from scipy.optimize import curve_fit

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from common import INK, MUTED, OURS_C, POST, PRE, RESULTS, RSSL_C, SPINE, STYLE, save
from overlap_check import check

plt.rcParams.update({**STYLE, "xtick.labelsize": 14, "ytick.labelsize": 14})
X = np.array([6 * 2**k * 40 * 2**k for k in (22, 25, 27)], dtype=float)
OURS = {"pre": [1.32693, 0.96980, 0.81781], "post": [1.32632, 0.97356, 0.82742]}
THEIRS = {"pre": [1.3236, 0.9697, 0.8225], "post": [1.3562, 1.0153, 0.8582]}
cfg = json.load(open(RESULTS / "final_decayed_k8.json"))


def law(logc, eps, loga, alpha):
    return eps + np.exp(loga - alpha * logc)


def fit(c, y):
    p, _ = curve_fit(law, np.log(c), y, p0=(0.5, 10.0, 0.13), bounds=([0, -50, 0], [min(y), 100, 1]), maxfev=200000)
    return p


def panel_title(ax, title, sub=None):
    ax.text(0, 1.025, title, transform=ax.transAxes, fontsize=19, fontweight="bold", color=INK, ha="left", va="bottom")


fig = plt.figure(figsize=(16, 12.6), dpi=200)
gs = fig.add_gridspec(2, 2, width_ratios=[1.3, 1.0], height_ratios=[1.3, 1.0], wspace=0.16, hspace=0.30,
                      left=0.105, right=0.985, top=0.955, bottom=0.06)

# A
ax = fig.add_subplot(gs[0, 0])
xs = np.logspace(math.log10(3.2e15), math.log10(5.6e18), 200)
ax.fill_between(xs, *(law(np.log(xs), *fit(X, np.array(d["post"]))) for d in (OURS, THEIRS)), color=POST, alpha=0.20,
                lw=0, zorder=1)
for arm, c in (("pre", PRE), ("post", POST)):
    for ys, ls, ours in ((THEIRS[arm], (0, (4, 2.5)), False), (OURS[arm], "-", True)):
        ax.plot(xs, law(np.log(xs), *fit(X, np.array(ys))), color=c, ls=ls, lw=3.6 if ours else 2.0,
                alpha=1 if ours else 0.8, zorder=3 if ours else 2)
        ax.scatter(X, ys, s=130 if ours else 110, color=c if ours else "white", edgecolors=c, lw=2.2,
                   zorder=4 if ours else 3, marker="o" if ours or arm == "pre" else "X")
for x, o, t in zip(X, OURS["post"], THEIRS["post"]):
    ax.annotate(f"−{(t - o) * 1000:.0f}", (x, t), xytext=(0, 12), textcoords="offset points", fontsize=21,
                color=POST, fontweight="bold", ha="center", va="bottom")
ax.set_xscale("log")
ax.set_yscale("log")
ax.minorticks_off()
ax.set_xlim(2.4e15, 8e18)
ax.set_ylim(0.79, 1.46)
ax.set_yticks([0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4])
ax.set_yticklabels(["0.8", "0.9", "1.0", "1.1", "1.2", "1.3", "1.4"])
ax.set_xticks(X)
ax.set_xticklabels(["4M\n4.2e15", "34M\n2.7e17", "134M\n4.3e18"])
ax.set_xlabel("model scale · training FLOPs (paper's nominal budget)", fontsize=14)
ax.set_ylabel("validation bits per character", fontsize=14.5)
panel_title(ax, "A  Same or better at every scale",
            "Post-norm: PTZS ahead by 30–42 mBPC · pre-norm: tied (+3 / 0 / −5)")
ax.legend(handles=[Line2D([], [], color=INK, lw=3.6, marker="o", ms=9, label="PTZS: tuned once at 4M"),
                   Line2D([], [], color=INK, lw=2.0, ls=(0, (4, 2.5)), marker="o", ms=9, mfc="white",
                          label="RSSL: best of per-scale search"),
                   Line2D([], [], color=PRE, lw=8, label="pre-norm"), Line2D([], [], color=POST, lw=8, label="post-norm")],
          fontsize=13.5, frameon=False, loc="upper right", handlelength=2.6)
ax.grid(True, axis="y", alpha=0.25)

# C
ax = fig.add_subplot(gs[0, 1])
vals = [2.2e21, 9.9e18]
ax.barh([1, 0], vals, left=1e18, color=[RSSL_C, OURS_C], height=0.62)
ax.set_xscale("log")
ax.set_xlim(1e18, 1e22)
ax.minorticks_off()
ax.set_xticks([1e18, 1e19, 1e20, 1e21])
ax.set_xticklabels(["1e18", "1e19", "1e20", "1e21"])
ax.set_yticks([])
ax.text(1.25e18, 1, "RSSL\n1,535 configs, each decayed", va="center", ha="left", fontsize=13.5, color="white",
        fontweight="bold", linespacing=1.3)
ax.text(2.2e21 * 1.15, 1, "2.2e21", va="center", ha="left", fontsize=15, color=INK, fontweight="bold")
ax.text(9.9e18 * 1.15, 0, "9.9e18  PTZS\n62 tuning runs at 4M\n+ one run per scale", va="center", ha="left",
        fontsize=13.5, color=OURS_C, fontweight="bold", linespacing=1.3)
ax.text(math.sqrt(1e18 * 1e22), -0.72, "~220×", ha="center", va="center", fontsize=64, fontweight="bold",
        color=OURS_C)
ax.text(math.sqrt(1e18 * 1e22), -1.3, "less compute", ha="center", va="center", fontsize=20, fontweight="bold",
        color=OURS_C)
ax.set_ylim(-1.6, 1.45)
ax.set_xlabel("total FLOPs, pre- + post-norm study", fontsize=14)
panel_title(ax, "C  …at ~1/220 of the compute", "RSSL: full protocol (est.) · PTZS: all of panel A")
ax.spines["left"].set_visible(False)

# B
from common import coord_runs
ax = fig.add_subplot(gs[1, :])
rng = np.random.default_rng(0)
DIV = 3.4  # anything above this (2 runs at 62 and 6e8 BPC) or NaN is drawn as diverged at the right edge
XR = 3.55
ticks, tick_y = [], []
for i, (arm, c) in enumerate((("prenorm", PRE), ("postnorm", POST))):
    y0 = 1.0 - 1.0 * i
    yp, yr = y0 + 0.22, y0 - 0.22
    raw = np.array([r["bpc"] if r["bpc"] is not None else np.nan for r in cfg[arm]], dtype=float)
    ok = np.isfinite(raw) & (raw <= DIV)
    v, n_div = raw[ok], int((~ok).sum())
    ax.scatter(v, yr + rng.uniform(-0.12, 0.12, len(v)), s=70, facecolor="white", edgecolor=c, alpha=0.85, lw=1.4,
               zorder=2)
    if n_div:
        ax.scatter(np.full(n_div, XR), yr + rng.uniform(-0.12, 0.12, n_div), s=70, marker="x", color=c, lw=2.0, zorder=2)
    pt = np.array([bpc for *_, bpc in coord_runs(arm)])
    ax.scatter(pt, yp + rng.uniform(-0.12, 0.12, len(pt)), s=70, color=c, alpha=0.85, lw=0, zorder=3)
    o = OURS["pre" if i == 0 else "post"][0]
    ax.scatter([o], [yp], s=1100, marker="*", color=c, edgecolors="white", lw=1.8, zorder=5)
    ax.annotate(f"{o:.3f}", (o, yp), xytext=(-22, 0), textcoords="offset points", fontsize=14.5, color=c,
                fontweight="bold", va="center", ha="right")
    beats = int((v < o).sum())
    nm = "pre-norm" if i == 0 else "post-norm"
    ticks += [f"PTZS {nm}\n{len(pt)} runs", f"RSSL {nm}\n{len(raw)} configs\n{beats} {'beats' if beats == 1 else 'beat'} PTZS"]
    tick_y += [yp, yr]
ax.text(XR, 1.42, "diverged", ha="center", va="bottom", fontsize=13, color=MUTED)
ax.axvline(DIV + 0.04, color=SPINE, lw=1.0, ls=(0, (2, 2)), zorder=1)
ax.set_xscale("log")
ax.set_xlim(1.2, 3.75)
ax.minorticks_off()
ax.set_xticks([1.3, 1.5, 1.75, 2.0, 2.5, 3.0])
ax.set_xticklabels(["1.3", "1.5", "1.75", "2.0", "2.5", "3.0"])
ax.set_yticks(tick_y)
ax.set_yticklabels(ticks, fontsize=12.5)
ax.set_ylim(-0.42, 1.42)
ax.set_xlabel("final validation BPC at 4M (lower is better)", fontsize=14)
panel_title(ax, "B  RSSL's 4M search vs PTZS tuning")
ax.grid(True, axis="x", alpha=0.25)

issues = check(fig, markers=False)
print("\n".join(issues) if issues else "NO OVERLAPS")
save(fig, "headline_figure_v3.png")
