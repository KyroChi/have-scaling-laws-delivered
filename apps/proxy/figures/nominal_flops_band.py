"""How much the RSSL (Lourie et al.) pre/post-norm scaling laws move if their compute axis used each shape's actual FLOPs.

Their sampler draws depth L in 2..48 and solves width so N_eff = 12*L*d^2 + d*(V + 1024*L) hits 2^k, rounding d to a
multiple of 8; every draw at a scale is then plotted at the nominal C = 6 * 2^k * D. Keeping their formula but using
each shape's real N_eff, the extremes over L shift C per scale by N_eff_min/2^k and N_eff_max/2^k. We refit the floored
law L = eps + A * C^-alpha to one point per model (the full-horizon decayed checkpoint, 40 TPP incl. the decay tail),
so 3 points per arm: the 3-parameter law passes through them exactly; only the shape of the curve is informative.
"""
import json
import sys
import warnings

import matplotlib
import numpy as np
from scipy.optimize import OptimizeWarning, curve_fit

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import COLOR, GRID, HERE, INK, MUTED, RESULTS, STYLE, save

sys.path.insert(0, str(HERE.parent))
from generate_configs import effective_params, solve_dim  # noqa: E402

ALL = json.load(open(RESULTS / "lourie_fig15_points.json"))
PTS = {a: [max((p for p in ALL[a] if p["scale"] == s), key=lambda p: p["flops"]) for s in ("4M", "34M", "134M")]
       for a in ("prenorm", "postnorm")}
SCALES = {"4M": 22, "34M": 25, "134M": 27}
TITLE = {"prenorm": "Pre-norm", "postnorm": "Post-norm"}


def neff_ratio(k):
    """(min, max) of actual N_eff / 2^k over every depth their sampler can draw."""
    r = [effective_params(solve_dim(2**k, L), L) / 2**k for L in range(2, 49)]
    return min(r), max(r)


RATIO = {s: neff_ratio(k) for s, k in SCALES.items()}
CASES = [("min actual FLOPs", lambda s: RATIO[s][0], (0, (2, 2)), "v"),
         ("reported (nominal) FLOPs", lambda s: 1.0, "-", "o"),
         ("max actual FLOPs", lambda s: RATIO[s][1], (0, (6, 2)), "^")]


def law(logc, eps, loga, alpha):
    return eps + np.exp(loga - alpha * logc)


def fit(c, y):
    warnings.simplefilter("ignore", OptimizeWarning)  # 3 points, 3 parameters: no covariance by construction
    p, _ = curve_fit(law, np.log(c), y, p0=(0.5, 10.0, 0.13), bounds=([0, -50, 0], [min(y), 200, 2]), maxfev=200000)
    rmse = float(np.sqrt(np.mean((law(np.log(c), *p) - y) ** 2)))
    return p, rmse


plt.rcParams.update(STYLE)
fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), dpi=200, sharey=True)
rows = []
xs = np.logspace(15.2, 18.9, 200)
for ax, arm in zip(axes, ("prenorm", "postnorm")):
    pts = PTS[arm]
    y = np.array([p["bpc"] for p in pts])
    for label, ratio, ls, mk in CASES:
        c = np.array([p["flops"] * ratio(p["scale"]) for p in pts])
        (eps, loga, alpha), rmse = fit(c, y)
        rows.append((arm, label, eps, np.exp(loga), alpha, rmse))
        ax.plot(xs, law(np.log(xs), eps, loga, alpha), ls=ls, color=COLOR[arm], lw=1.8,
                label=f"{label}: α={alpha:.3f}, ε={eps:.3f}")
        nominal = ratio("4M") == 1.0
        ax.scatter(c, y, s=40 if nominal else 30, marker=mk, zorder=3,
                   facecolor=COLOR[arm] if nominal else "white", edgecolor=COLOR[arm], linewidth=1.2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(f"{TITLE[arm]} (RSSL, digitized)", color=INK, fontsize=12, loc="left")
    ax.set_xlabel("training compute C = 6·N_eff·D (FLOPs)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.grid(True, which="major", color=GRID, lw=0.6)
axes[0].set_ylabel("validation BPC")
fig.suptitle("RSSL scaling laws if each scale's compute is the min / nominal / max actual N_eff the RSSL sampler can draw",
             fontsize=12, color=INK, x=0.06, ha="left")
fig.tight_layout()
save(fig, "nominal_flops_band.png")
print("N_eff/2^k (min, max):", {s: (round(a, 4), round(b, 4)) for s, (a, b) in RATIO.items()})
print(f"{'arm':9} {'case':26} {'eps':>7} {'A':>10} {'alpha':>7} {'rmse':>7}")
for arm, label, eps, a, alpha, rmse in rows:
    print(f"{arm:9} {label:26} {eps:7.4f} {a:10.4g} {alpha:7.4f} {rmse:7.4f}")
