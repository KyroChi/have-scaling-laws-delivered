"""Numbers quoted with the scaling-law figures: floored-law fits (eps, alpha) for RSSL (digitized) and PTZS at
4M/34M/134M, the PTZS 268M held-out error, and the pre/post-norm crossover points (independent floors)."""
import math

import numpy as np
from scipy.optimize import brentq

from tablelib import ARMS, actual_c, fit, law, load, nominal_c, table

rssl, ptzs, search = load("lourie_fig15.json"), load("ptzs_ladder.json"), load("final_decayed_k8.json")
k, d, L = ptzs["log2_nominal"], ptzs["dim"], ptzs["n_layers"]
C = {"nominal": np.array([nominal_c(x) for x in k]), "actual": np.array([actual_c(*s) for s in zip(d, L, k)])}

rows = []
for kind in ("nominal", "actual"):
    for a in ARMS:
        p = fit(C[kind][:3], np.array(ptzs[a][:3]))
        pred = float(law(math.log(C[kind][3]), *p))
        rows.append([kind, a, f"{p[0]:.3f}", f"{p[2]:.3f}", f"{pred:.4f}", f"{ptzs[a][3]:.4f}",
                     f"{1e3 * (pred - ptzs[a][3]):+.1f}"])
table(["FLOPs", "arm", "ε", "α", "268M predicted", "268M actual", "error (mBPC)"], rows)

rows = []
for a in ARMS:
    best = min((r for r in search[a] if r["bpc"] is not None and np.isfinite(r["bpc"])), key=lambda r: r["bpc"])
    c = C["nominal"][:3].copy()
    y = np.array(rssl[a])
    for kind in ("nominal", "actual"):
        if kind == "actual":
            c[0], y[0] = best["flops"], best["bpc"]
        p = fit(c, y)
        rows.append([f"RSSL, {kind} (4M = {'their value' if kind == 'nominal' else 'our rerun best, actual FLOPs'})",
                     a, f"{p[0]:.3f}", f"{p[2]:.3f}"])
table(["fit", "arm", "ε", "α"], rows)


def crossovers(pp, qq, lo=1e15, hi=1e40):
    g = lambda lc: law(lc, *qq) - law(lc, *pp)
    grid = np.linspace(math.log(lo), math.log(hi), 4000)
    v = g(grid)
    return [math.exp(brentq(g, grid[i], grid[i + 1])) for i in np.where(np.sign(v[:-1]) != np.sign(v[1:]))[0]]


rows, xo = [], {}
for who, src in (("RSSL", rssl), ("PTZS", ptzs)):
    for kind in ("nominal", "actual") if who == "PTZS" else ("nominal",):
        pp, qq = (fit(C[kind][:3], np.array(src[a][:3])) for a in ARMS)
        xo[who, kind] = crossovers(pp, qq)
        rows.append([who, kind, ", ".join(f"{c:.2e} (N ≈ {math.sqrt(c / 240):.2e})" for c in xo[who, kind])])
table(["law", "FLOPs", "pre/post crossover, FLOPs (params at 40 TPP)"], rows)
inside = {kind: [c for c in xo["PTZS", kind] if C[kind][0] <= c <= C[kind][2]] for kind in ("nominal", "actual")}
print("Crossover quoted in the text (PTZS: the one inside the fitted 4M-134M range):")
print(f"  RSSL, nominal FLOPs: {xo['RSSL', 'nominal'][-1]:.2e}")
print(f"  PTZS, nominal FLOPs: {inside['nominal'][-1]:.2e}  (like-for-like with RSSL)")
print(f"  PTZS, actual FLOPs:  {inside['actual'][-1]:.2e}")
