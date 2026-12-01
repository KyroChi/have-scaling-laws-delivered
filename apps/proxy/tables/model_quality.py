"""Table: final 4M/34M/134M BPC, RSSL (digitized) vs PTZS, and total compute of each study. Also the pre/post-norm
gap per scale and our rerun's best 4M draw against RSSL's reported 4M value."""
import numpy as np

from tablelib import ARMS, COORD_TPP, FINAL_TPP, SEARCH_TPP, SHORT, actual_c, load, nominal_c, table

rssl, ptzs = load("lourie_fig15.json"), load("ptzs_ladder.json")
search = load("final_decayed_k8.json")
coords = {a: load(f"hd32n_coord_{a}.json") for a in ARMS}
scales = rssl["scales"]

rows = []
for i, s in enumerate(scales):
    rows.append([s] + [f"{1e3 * src[a][i]:.1f}" for a in ARMS for src in (rssl, ptzs)])

# RSSL: every sampled config at each scale, 32 TPP main + 8 decay branches, nominal FLOPs (their accounting).
draws = {"prenorm": {22: 128, 25: 128, 27: 128}, "postnorm": {22: 511, 25: 512, 27: 128}}
rssl_c = {a: sum(n * nominal_c(k, SEARCH_TPP) for k, n in draws[a].items()) for a in ARMS}
# PTZS: the coordinate-ascent runs at 4M plus one 40-TPP run per scale, actual FLOPs.
d, L, k = ptzs["dim"], ptzs["n_layers"], ptzs["log2_nominal"]
ptzs_c = {}
for a in ARMS:
    n_runs = len({(st["coord"], s["val"]) for st in coords[a]["stages"] for s in st["arms"][a]["scored"]}) - 3
    ptzs_c[a] = n_runs * actual_c(d[0], L[0], k[0], COORD_TPP) + sum(actual_c(d[i], L[i], k[i]) for i in range(3))
rows.append(["Total compute (FLOPs)", f"{sum(rssl_c.values()):.1e}", f"{sum(ptzs_c.values()):.1e}", "", ""])
table(["Scale"] + [f"{w} {SHORT[a]}-norm" for a in ARMS for w in ("RSSL", "PTZS")], rows)
for a in ARMS:
    print(f"{a}: RSSL {rssl_c[a]:.2e} / PTZS {ptzs_c[a]:.2e} = {rssl_c[a] / ptzs_c[a]:.0f}x")
print(f"both: {sum(rssl_c.values()) / sum(ptzs_c.values()):.0f}x; PTZS coordinate-ascent runs per arm: "
      f"{[len({(st['coord'], s['val']) for st in coords[a]['stages'] for s in st['arms'][a]['scored']}) - 3 for a in ARMS]}"
      " (34 grid points minus the 3 repeated incumbents)\n")

table(["Scale", "RSSL post − pre (mBPC)", "PTZS post − pre (mBPC)"],
      [[s, f"{1e3 * (rssl['postnorm'][i] - rssl['prenorm'][i]):+.1f}",
        f"{1e3 * (ptzs['postnorm'][i] - ptzs['prenorm'][i]):+.1f}"] for i, s in enumerate(scales)])

rows = []
for i, a in enumerate(ARMS):
    best = min(r["bpc"] for r in search[a] if r["bpc"] is not None and np.isfinite(r["bpc"]))
    rows.append([a, len(search[a]), f"{best:.4f}", f"{rssl[a][0]:.4f}", f"{1e3 * (best - rssl[a][0]):+.1f}"])
table(["4M baseline", "draws", "our rerun, best", "RSSL reported", "difference (mBPC)"], rows)
