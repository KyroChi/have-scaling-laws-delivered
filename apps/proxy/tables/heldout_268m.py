"""Tables: 268M held-out prediction of the floored law fit on smaller scales, for RSSL's fixed-architecture pre-norm
ladder and PTZS, on actual FLOPs (6 * N_eff * D) and on nominal FLOPs (6 * N_nominal * D), D = 40 * N_nominal. The
compute of the two ladders is in ladder_cost.py."""
import math

import numpy as np

from tablelib import actual_c, fit, law, load, nominal_c, table

rssl, ptzs = load("rssl_ladder.json"), load("ptzs_ladder.json")


def xs(lad, kind):
    return np.array([actual_c(d, L, k) if kind == "actual" else nominal_c(k)
                     for d, L, k in zip(lad["dim"], lad["n_layers"], lad["log2_nominal"])])


FITS = [("RSSL ladder (fit on 6 scales, 4M–134M)", rssl, [0, 1, 2, 3, 4, 5]),
        ("RSSL ladder (fit on 4M, 34M, 134M)", rssl, [0, 3, 5]),
        ("PTZS (fit on 4M, 34M, 134M)", ptzs, [0, 1, 2])]
err = {}
for kind in ("actual", "nominal"):
    rows = []
    for name, lad, idx in FITS:
        c, y = xs(lad, kind), np.array(lad["prenorm"])
        p = fit(c[idx], y[idx])
        pred = float(law(math.log(c[-1]), *p))
        err[name, kind] = 1e3 * (pred - y[-1])
        rows.append([name, f"{pred:.4f}", f"{y[-1]:.4f}", f"{err[name, kind]:+.1f} mBPC"])
    print(f"## {kind} FLOPs, pre-norm")
    table(["", "Predicted", "Actual", "Error"], rows)

table(["Fit", "Error at 268M, nominal FLOPs", "Error at 268M, actual FLOPs"],
      [[n, f"{err[n, 'nominal']:+.1f} mBPC", f"{err[n, 'actual']:+.1f} mBPC"] for n, _, _ in FITS])

