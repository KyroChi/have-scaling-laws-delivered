"""Compute of RSSL's fixed-architecture pre-norm ladder search vs the PTZS pre-norm ladder.

RSSL: every sampled config at each scale, 68 TPP (32 TPP main + 8 decay branches), nominal FLOPs (their accounting).
PTZS: the 4M coordinate-ascent runs at 32 TPP plus one 40-TPP run per rung, actual FLOPs (6 * N_eff * D).

Building the ladder: RSSL's 6 fit scales (4M-134M) vs PTZS 4M tune + 4M/34M/134M rungs.
Verifying it: RSSL's 268M search (64 configs) vs one PTZS 268M run."""
from tablelib import COORD_TPP, SEARCH_TPP, actual_c, load, nominal_c, table

rssl, ptzs, coords = load("rssl_ladder.json"), load("ptzs_ladder.json"), load("hd32n_coord_prenorm.json")
search = [n * nominal_c(k, SEARCH_TPP) for n, k in zip(rssl["configs"], rssl["log2_nominal"])]
n_runs = len({(st["coord"], s["val"]) for st in coords["stages"] for s in st["arms"]["prenorm"]["scored"]}) - 3
d, L, k = ptzs["dim"], ptzs["n_layers"], ptzs["log2_nominal"]
tune = n_runs * actual_c(d[0], L[0], k[0], COORD_TPP)
rung = [actual_c(d[i], L[i], k[i]) for i in range(4)]
ptzs_fit, ptzs_all = tune + sum(rung[:3]), tune + sum(rung)

table(["scale", "RSSL configs", "RSSL search FLOPs (nominal, 68 TPP)"],
      [[s, n, f"{c:.2e}"] for s, n, c in zip(rssl["scales"], rssl["configs"], search)])
table(["PTZS pre-norm", "FLOPs (actual)"],
      [[f"4M coordinate ascent ({n_runs} runs, 32 TPP)", f"{tune:.2e}"]]
      + [[f"{s} rung (40 TPP)", f"{c:.2e}"] for s, c in zip(ptzs["scales"], rung)])
table(["comparison", "RSSL FLOPs", "PTZS FLOPs", "ratio"],
      [["build: RSSL 6 scales (4M–134M) vs PTZS tune + 3 rungs", f"{sum(search[:6]):.2e}", f"{ptzs_fit:.2e}",
        f"{sum(search[:6]) / ptzs_fit:.0f}x"],
       ["verify: RSSL 268M search (64 configs) vs one PTZS 268M run", f"{search[6]:.2e}", f"{rung[3]:.2e}",
        f"{search[6] / rung[3]:.0f}x"],
       ["build + verify: RSSL 7 scales vs PTZS tune + 4 rungs", f"{sum(search):.2e}", f"{ptzs_all:.2e}",
        f"{sum(search) / ptzs_all:.0f}x"],
       ["RSSL 7 scales vs PTZS tune + 3 rungs", f"{sum(search):.2e}", f"{ptzs_fit:.2e}",
        f"{sum(search) / ptzs_fit:.0f}x"]])
