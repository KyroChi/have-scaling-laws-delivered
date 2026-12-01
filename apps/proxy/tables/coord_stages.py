"""Table: the PTZS 4M coordinate ascent (hd32n), stage by stage: grid, BPC at each value (32-TPP WSD runs), winner."""
from tablelib import ARMS, load, table

for a in ARMS:
    res = load(f"hd32n_coord_{a}.json")
    print(f"## {a}: start {res['defaults']} -> final {res['final_best'][a]}")
    rows = []
    for st in res["stages"]:
        arm = st["arms"][a]
        rows.append([st["coord"], " ".join(f"{s['val']:g}:{s['bpc']:.4f}" for s in arm["scored"]),
                     f"{arm['best_val']:g}", f"{arm['best_bpc']:.4f}"])
    table(["stage", "value:BPC", "best", "best BPC"], rows)
