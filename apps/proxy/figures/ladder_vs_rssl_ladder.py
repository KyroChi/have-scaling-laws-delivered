"""PTZS pre-norm ladder vs RSSL's fixed-architecture pre-norm ladder (their main study, Table 1 / Fig 2 "+ Learning Rate
Decay"), both on actual FLOPs 6 * N_eff * D with D = 40 * N_nominal. Floored law L = eps + A * C^-alpha fit on scales
<= 134M, 268M held out. RSSL values are digitized from the v2 SVG (digitize/digitize_ladder.py, < 0.1 mBPC error):
best of 867 / 826 / 867 / 934 / 128 / 128 / 64 configs at 4M ... 268M, full token budget, WSD-decayed."""
import math

import matplotlib
import numpy as np
from scipy.optimize import curve_fit

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from common import INK, MUTED, OURS_C, RSSL_C, RSSL_LS, SPINE, save

VOCAB, CTX = 50536, 1024


def n_eff(d, L):
    return 12 * L * d**2 + d * (VOCAB + CTX * L)


def law(logc, eps, loga, alpha):
    return eps + np.exp(loga - alpha * logc)


def fit(c, y):
    return curve_fit(law, np.log(c), y, p0=(0.5, 10.0, 0.13), bounds=([0, -50, 0], [min(y), 100, 1]),
                     maxfev=200000)[0]


# (log2 nominal, dim, layers, BPC)
RSSL = [(22, 64, 2, 1.3885), (23, 128, 4, 1.1983), (24, 256, 4, 1.0797), (25, 384, 6, 0.9748),
        (26, 512, 10, 0.8968), (27, 768, 12, 0.8252), (28, 1024, 16, 0.7576)]
RSSL_CONFIGS = [867, 826, 867, 934, 128, 128, 64]
PTZS = [(22, 64, 4, 1.32693), (25, 256, 16, 0.96980), (27, 512, 32, 0.81781), (28, 640, 40, 0.7697)]


def arrays(rows):
    k = np.array([r[0] for r in rows])
    c = np.array([6 * n_eff(r[1], r[2]) * 40 * 2.0**r[0] for r in rows])
    return k, c, np.array([r[3] for r in rows])


rk, rc, ry = arrays(RSSL)
pk, pc, py = arrays(PTZS)
fits = {
    "RSSL, all 6 scales ≤134M": (rc[:-1], ry[:-1], rc[-1], ry[-1], RSSL_C, RSSL_LS, 2.6),
    "RSSL, 4M/34M/134M only": (rc[[0, 3, 5]], ry[[0, 3, 5]], rc[-1], ry[-1], RSSL_C, (0, (1, 2)), 1.6),
    "PTZS, 4M/34M/134M": (pc[:-1], py[:-1], pc[-1], py[-1], OURS_C, "-", 2.6),
}
res = {}
for name, (c, y, c_ho, y_ho, *_ ) in fits.items():
    p = fit(c, y)
    pred = float(law(math.log(c_ho), *p))
    res[name] = (p, pred, 1e3 * (pred - y_ho))
    print(f"{name}: eps {p[0]:.3f} alpha {p[2]:.3f}  268M pred {pred:.4f} actual {y_ho:.4f} err {res[name][2]:+.1f} mBPC")
for (k, d, L, y), c in zip(RSSL, rc):
    print(f"RSSL 2^{k}: d{d}/L{L} N_eff {n_eff(d, L) / 1e6:.2f}M  C {c:.3e}  BPC {y:.4f}")
for (k, d, L, y), c in zip(PTZS, pc):
    print(f"PTZS 2^{k}: d{d}/L{L} N_eff {n_eff(d, L) / 1e6:.2f}M  C {c:.3e}  BPC {y:.4f}")
for name in ("RSSL, all 6 scales ≤134M", "PTZS, 4M/34M/134M"):
    p = res[name][0]
    other = pc if name.startswith("RSSL") else rc
    for c in other:
        print(f"  {name} law at C={c:.3e}: {law(math.log(c), *p):.4f}")
rssl_flops = sum(n * 6 * 2.0**k * 68 * 2.0**k for n, k in zip(RSSL_CONFIGS, rk))
print(f"RSSL ladder search compute (nominal, incl. decay branches): {rssl_flops:.2e} FLOPs")

fig, ax = plt.subplots(figsize=(10.5, 6.8), dpi=200)
xs = np.logspace(math.log10(2.0e15), math.log10(3.0e19), 300)
for name, (c, y, c_ho, y_ho, col, ls, lw) in fits.items():
    p, pred, err = res[name]
    ax.plot(xs, law(np.log(xs), *p), color=col, ls=ls, lw=lw, alpha=1 if lw > 2 else 0.8, zorder=2)
rcn = np.array([6 * 2.0**k * 40 * 2.0**k for k in rk])
ax.scatter(rcn[:-1], ry[:-1], s=80, color="none", edgecolors=RSSL_C, lw=1.2, alpha=0.35, zorder=2)
ax.scatter([rcn[-1]], [ry[-1]], s=420, marker="*", color="none", edgecolors=RSSL_C, lw=1.2, alpha=0.35, zorder=2)
ax.scatter(rc[:-1], ry[:-1], s=80, color="white", edgecolors=RSSL_C, lw=2.0, zorder=3)
ax.scatter(pc[:-1], py[:-1], s=90, color=OURS_C, edgecolors=OURS_C, lw=2.0, zorder=3)
ax.scatter([rc[-1]], [ry[-1]], s=420, marker="*", color="white", edgecolors=RSSL_C, lw=1.8, zorder=5)
ax.scatter([pc[-1]], [py[-1]], s=420, marker="*", color=OURS_C, edgecolors="white", lw=1.2, zorder=5)
ax.axvspan(min(pc[-1], rc[-1]) / 1.15, max(pc[-1], rc[-1]) * 1.15, color=SPINE, alpha=0.15, lw=0, zorder=0)
lines = [f"{n}: {res[n][2]:+.1f} mBPC" for n in fits]
ax.text(0.02, 0.04, "268M held out · prediction error (pred − actual)\n" + "\n".join(lines), transform=ax.transAxes,
        fontsize=10, color=INK, va="bottom", ha="left", linespacing=1.5)
ax.set_xscale("log")
ax.set_yscale("log")
ax.minorticks_off()
ax.set_yticks([0.75, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4])
ax.set_yticklabels(["0.75", "0.80", "0.90", "1.00", "1.10", "1.20", "1.30", "1.40"])
ax.set_xlabel("training compute, actual FLOPs (6 · N_eff · 40 · N_nominal)", fontsize=11)
ax.set_ylabel("WSD-decayed validation BPC", fontsize=11)
ax.set_title("Pre-norm ladders: PTZS (tuned once at 4M) vs RSSL fixed-architecture ladder (searched at every scale)",
             fontsize=11.5, fontweight="bold", color=INK, loc="left")
ax.legend(handles=[Line2D([], [], color=OURS_C, lw=2.6, marker="o", label="PTZS: 31 runs at 4M, zero-shot above"),
                   Line2D([], [], color=RSSL_C, lw=2.6, ls=RSSL_LS, marker="o", mfc="white",
                          label="RSSL ladder: best of 64–934 configs per scale"),
                   Line2D([], [], color=RSSL_C, lw=1.6, ls=(0, (1, 2)), label="RSSL ladder, fit on 4M/34M/134M only"),
                   Line2D([], [], color=RSSL_C, lw=0, marker="o", mfc="none", alpha=0.35, ms=9,
                          label="RSSL ladder (nominal FLOPs)"),
                   Line2D([], [], color=MUTED, lw=0, marker="*", ms=14, label="268M (held out of every fit)")],
          fontsize=9.5, frameon=False, loc="upper right")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(True, axis="y", alpha=0.25)
fig.text(0.01, 0.01, "Faded: RSSL rungs (nominal FLOPs); solid: actual FLOPs from the RSSL Table 1 architectures. "
         "Fits use actual FLOPs; 268M held out.\nRSSL: Lourie et al. 2026 v2, Fig 2 (+ LR decay), digitized from SVG. "
         "Same tokenizer, data, tokens (40 × N_nominal) and BPC eval. Floored law per curve.", fontsize=7.8, color=MUTED,
         linespacing=1.4)
fig.tight_layout(rect=(0, 0.05, 1, 1))
save(fig, "ladder_vs_rssl_ladder.png")
