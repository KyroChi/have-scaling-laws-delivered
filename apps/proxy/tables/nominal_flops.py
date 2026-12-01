"""Table: how far RSSL's nominal FLOPs (6 * 2^k * D) can sit from a sampled model's actual FLOPs (6 * N_eff * D) at
each scale, over every depth L = 2..48 their sampler can draw (D = 32 * 2^k, the main-run budget). Model sizes are
total parameters (untied input and output embeddings, norms). Also the range of fitted exponents if every scale's best
config sat at the min / nominal / max actual FLOPs (figures/nominal_flops_band.py)."""
import numpy as np

from scipy.optimize import curve_fit

from tablelib import VOCAB, law, load, table
from generate_configs import effective_params, solve_dim

rows = []
for s, k in (("4M", 22), ("34M", 25), ("134M", 27)):
    shapes = [(solve_dim(2**k, L), L) for L in range(2, 49)]
    total = [12 * L * d * d + 2 * d * VOCAB + (2 * L + 1) * d for d, L in shapes]
    ratio = [effective_params(d, L) / 2**k for d, L in shapes]
    nom = 6 * 2.0**k * 32 * 2.0**k
    lo, hi = min(ratio), max(ratio)
    rows.append([f"{2**k / 1e6:.2f}M", f"{min(total) / 1e6:.2f}M", f"{max(total) / 1e6:.2f}M",
                 f"{lo * nom:.2e} ({100 * (lo - 1):+.1f}%)", f"{nom:.2e}", f"{hi * nom:.2e} ({100 * (hi - 1):+.1f}%)"])
table(["Nominal model size", "Smallest model", "Largest model", "Min FLOPs", "Reported FLOPs", "Maximum FLOPs"], rows)



def fit(c, y):
    """As in figures/nominal_flops_band.py (wider bounds than tablelib.fit)."""
    return curve_fit(law, np.log(c), y, p0=(0.5, 10.0, 0.13), bounds=([0, -50, 0], [min(y), 200, 2]), maxfev=200000)[0]


pts = load("lourie_fig15_points.json")
ratio = {k: [effective_params(solve_dim(2**k, L), L) / 2**k for L in range(2, 49)] for k in (22, 25, 27)}
for arm in ("prenorm", "postnorm"):
    best = [max((p for p in pts[arm] if p["scale"] == s), key=lambda p: p["flops"]) for s in ("4M", "34M", "134M")]
    y = np.array([p["bpc"] for p in best])
    alpha = {}
    for case, pick in (("min", min), ("nominal", lambda r: 1.0), ("max", max)):
        c = np.array([p["flops"] * pick(ratio[k]) for p, k in zip(best, (22, 25, 27))])
        alpha[case] = fit(c, y)[2]
    print(f"{arm}: fitted exponent {alpha['min']:.4f} (min actual) / {alpha['nominal']:.4f} (nominal) / "
          f"{alpha['max']:.4f} (max actual)")
