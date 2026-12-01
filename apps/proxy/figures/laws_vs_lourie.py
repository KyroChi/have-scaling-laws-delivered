"""Floored laws (L = eps + A * C^-alpha), PTZS vs RSSL (Lourie et al.), fit on 4M/34M/134M; our 268M is held out.

Plot 1 (nominal): every point at C = 6 * N_nominal * D.
Plot 2 (actual where known): ours at 6 * N_eff * D; theirs at 4M is the best draw of our rerun of their random search at
its actual FLOPs, theirs at 34M/134M stays digitized Fig 21 (Fig 15 in v1) at nominal C (their N_eff there is unknown).
D = 40 * N_nominal (32 TPP stable + 25% WSD decay tail).
"""
import json
import math
import matplotlib
import numpy as np
from scipy.optimize import curve_fit

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import MUTED, POST, PRE, RESULTS, RSSL_LS, save

VOCAB, CTX = 50536, 1024
SHAPES = [(64, 4, 22), (256, 16, 25), (512, 32, 27), (640, 40, 28)]
OURS = {"pre": [1.32693, 0.96980, 0.81781, 0.7697], "post": [1.32632, 0.97356, 0.82742, 0.7790]}
THEIRS = {"pre": [1.3236, 0.9697, 0.8225], "post": [1.3562, 1.0153, 0.8582]}  # Fig 15, digitized ±8 mBPC
SHOW = {"ours": "PTZS", "theirs": "RSSL"}
COLOR = {"pre": PRE, "post": POST}

n_nom = np.array([2.0**k for _, _, k in SHAPES])
n_eff = np.array([12 * L * d**2 + d * (VOCAB + CTX * L) for d, L, _ in SHAPES], dtype=float)
D = 40 * n_nom
C_NOM, C_ACT = 6 * n_nom * D, 6 * n_eff * D

search = json.load(open(RESULTS / "final_decayed_k8.json"))
best4m = {}
for arm, key in (("pre", "prenorm"), ("post", "postnorm")):
    r = min((x for x in search[key] if x["bpc"] is not None and np.isfinite(x["bpc"])), key=lambda x: x["bpc"])
    best4m[arm] = (r["flops"], r["bpc"])


def law(logc, eps, loga, alpha):
    return eps + np.exp(loga - alpha * logc)


def fit(c, y):
    p, _ = curve_fit(law, np.log(c), y, p0=(0.5, 10.0, 0.13), bounds=([0, -50, 0], [min(y), 100, 1]), maxfev=200000)
    return p


def plot(mode, fname, title):
    fig, ax = plt.subplots(figsize=(8.5, 6), dpi=200)
    xs = np.logspace(math.log10(3e15), math.log10(2.5e19), 200)
    print(f"== {mode}")
    for arm in ("pre", "post"):
        ours_c = C_NOM if mode == "nominal" else C_ACT
        theirs_c = C_NOM[:3].copy()
        theirs_y = np.array(THEIRS[arm])
        if mode == "actual":
            theirs_c[0], theirs_y[0] = best4m[arm]
        ours_y = np.array(OURS[arm])
        for who, c, y, ls in (("ours", ours_c[:3], ours_y[:3], "-"), ("theirs", theirs_c, theirs_y, RSSL_LS)):
            eps, loga, alpha = fit(c, y)
            ax.plot(xs, law(np.log(xs), eps, loga, alpha), ls=ls, color=COLOR[arm], lw=1.6,
                    label=f"{arm}-norm, {SHOW[who]}  (ε {eps:.3f}, α {alpha:.3f})")
            ax.scatter(c, y, marker="o" if who == "ours" else "D", s=36, zorder=3,
                       color=COLOR[arm] if who == "ours" else "white", edgecolor=COLOR[arm], lw=1.4)
            line = f"   {arm} {who}: eps {eps:.3f} alpha {alpha:.3f}; at 268M C {law(np.log(ours_c[3]), eps, loga, alpha):.4f}"
            if who == "ours":
                line += f" (actual {ours_y[3]:.4f}, {1e3 * (law(np.log(ours_c[3]), eps, loga, alpha) - ours_y[3]):+.1f} mBPC)"
            print(line)
        ax.scatter(ours_c[3], ours_y[3], marker="*", s=130, color=COLOR[arm], edgecolor="white", lw=0.6, zorder=4)
    ax.scatter([], [], marker="*", s=130, color=MUTED, label="PTZS 268M (held out of fit)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_yticks([0.75, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4])
    ax.set_yticklabels(["0.75", "0.80", "0.90", "1.00", "1.10", "1.20", "1.30", "1.40"])
    ax.minorticks_off()
    ax.set_xlabel("training compute, 6·N·D FLOPs (D = 40 × N_nominal tokens)")
    ax.set_ylabel("WSD-decayed validation BPC")
    ax.set_title(title, fontsize=9.5)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, fname)


plot("nominal", "laws_vs_lourie_nominal.png",
     "PTZS (filled, solid) vs RSSL Fig 21 (open, dashed), all at nominal compute")
plot("actual", "laws_vs_lourie_actual.png",
     "Actual compute where known: PTZS at 6·N_eff·D; RSSL 4M = best draw of our rerun of the RSSL search "
     "(actual FLOPs),\n34M/134M = Fig 21 at nominal")
