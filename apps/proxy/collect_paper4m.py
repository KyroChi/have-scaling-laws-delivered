"""Reduce the Lourie-protocol rerun to one row per sampled config: its decay branch off the last checkpoint.

That branch is the 40-TPP point (32-TPP checkpoint + 25% decay tail), the budget our ladder reports at.
Writes, per arm:

- final_decayed_k8.json  {arm: [{run, bpc, flops}]}  bpc None if the main run diverged before branching
- rows.json              {arm: [{run, L, d, lr, B, bpc}]}  bpc 9.0 (a sentinel above any real BPC) if diverged
- search_configs.json    {arm: [{run, <sampled hyperparameters of the main run>}]}  input to the fANOVA figures

FLOPs are 6 * N_eff * D, N_eff = 12 L d^2 + d (V + CTX L), D = branch steps * global batch * CTX.

    python apps/proxy/collect_paper4m.py --runs runs/paper4m/runs --out runs/paper4m
"""
import argparse
import json
import math
import re
from pathlib import Path

import yaml

VOCAB, CTX = 50536, 1024
DIVERGED = 9.0


def bpc_of(dump):
    p = Path(dump) / "metrics.validation.jsonl"
    if not p.exists():
        return None
    last = None
    for line in p.read_text().splitlines():
        try:
            o = json.loads(line)
        except json.JSONDecodeError:
            continue
        vals = [m["nll_per_char"] for m in o.values() if isinstance(m, dict) and "nll_per_char" in m]
        if vals:
            last = -(sum(vals) / len(vals)) / math.log(2)
    return None if last is None or not math.isfinite(last) else last


def sampled(run, cfg):
    o, m = cfg["optim"], cfg["model"]
    return {"run": run, "lr": o["lr"], "beta1": o["beta1"], "beta2": o["beta2"], "weight_decay": o["weight_decay"],
            "warmup": o["warmup"], "steps": cfg["steps"], "rope_theta": m["rope_theta"], "n_layers": m["n_layers"],
            "dim": m["dim"], "head_dim": m["head_dim"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True, help="paper_protocol dump root (<arm>/4M/run_XXXX...)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    k8, rows, configs = {}, {}, {}
    for arm in ("prenorm", "postnorm"):
        k8[arm], rows[arm], configs[arm] = [], [], []
        for main in sorted(p for p in (args.runs / arm / "4M").glob("run_*") if re.fullmatch(r"run_\d+", p.name)):
            cfg = yaml.safe_load((main / "config.yaml").read_text())
            run = main.name.removeprefix("run_")
            configs[arm].append(sampled(run, cfg))
            branches = sorted((args.runs / arm / "4M" / f"{main.name}_decay").glob("[0-9]*"), key=lambda p: int(p.name))
            if branches:
                cfg = yaml.safe_load((branches[-1] / "config.yaml").read_text())
                steps, bpc = cfg["steps"], bpc_of(branches[-1])
            else:
                steps, bpc = round(cfg["steps"] * 1.25), None
            m = cfg["model"]
            d, L = m["dim"], m["n_layers"]
            B = cfg["data"]["batch_size"] * cfg["grad_acc_steps"]
            flops = 6 * (12 * L * d * d + d * (VOCAB + CTX * L)) * steps * B * CTX
            k8[arm].append({"run": run, "bpc": bpc, "flops": flops})
            rows[arm].append({"L": L, "d": d, "lr": cfg["optim"]["lr"], "B": B, "bpc": DIVERGED if bpc is None else bpc,
                               "run": run})
        print(f"{arm}: {len(k8[arm])} draws, {sum(r['bpc'] is None for r in k8[arm])} without a decayed point")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "final_decayed_k8.json").write_text(json.dumps(k8, indent=1))
    (args.out / "rows.json").write_text(json.dumps(rows, indent=1))
    (args.out / "search_configs.json").write_text(json.dumps(configs, indent=1))
    print(f"wrote {args.out}/final_decayed_k8.json, rows.json, search_configs.json")


if __name__ == "__main__":
    main()
