"""Decay-branch the EXISTING ckpt_sweep constant-LR checkpoints — NO main re-run.

The ckpt_sweep runs already ARE the paper's constant-LR "main" (same HPs, 8 saved ckpts). Here we
resume the 6 kept checkpoints/scale (TPP 12-32, drop-2-smallest = paper convention) and cool the LR
to 0 over +25% steps (decay = last 20% of the extended run; branch.py), then the branch run inline-
evals the decayed model (training-time val, matching how the paper reports WSD points). -> 18 decayed
points/arm in decay_results.json (BPC at compute INCLUDING the decay tail, 1.25x the stable budget).

Resume MUST use the save-time dp (per-rank train_state must align; no DCP reshard). It is read from
ckpt_manifest.json, which ckpt_sweep writes; DP below is the fallback for manifests that predate that field.

    python apps/proxy/decay_existing.py --arm prenorm --ckpt-root runs/hd32n/ckpt/prenorm
"""
import argparse
import json
import math
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from apps.proxy.branch import branch_from_main
from apps.proxy.branch_sweep import gpu_count, read_bpc, run_jobs
from apps.proxy import ladder

SEQ = ladder.CTX
DP = {"4M": 1, "34M": 2, "134M": 6, "268M": 4}     # == ckpt_sweep save dp; resume at same dp (no reshard)
KEEP = 6                                 # 6 largest budgets/scale (TPP 12-32)


def step_of(name):
    return int(name.split("decay")[-1].lstrip("0") or "0")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, nargs="+", help="one or more arms, packed together")
    ap.add_argument("--keep", type=int, default=KEEP, help="decay the N largest budgets per scale")
    ap.add_argument("--ckpt-root", required=True)   # runs/hd32n/ckpt/<arm>
    ap.add_argument("--scales", nargs="*", default=["4M", "34M", "134M"])
    ap.add_argument("--gpus", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    root = Path(args.ckpt_root)
    log_dir = root / "decay_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    mf = root / "ckpt_manifest.json"
    manifest = json.loads(mf.read_text()) if mf.exists() else {}
    branches = []
    for sc, arm in [(s, a) for s in args.scales for a in args.arm]:
        main_cfg = root / "configs" / f"{sc}_{arm}_ckpt.yaml"
        bcfgs = branch_from_main(main_cfg)          # one branch config per saved ckpt (+ symlinks)
        steps = sorted(step_of(Path(b).stem) for b in bcfgs)
        dd = []                                      # dedupe near-dup final-step save (within 1%)
        for s in steps:
            if dd and s <= dd[-1] * 1.01:
                dd[-1] = s
            else:
                dd.append(s)
        keep = set(dd[-args.keep:])
        for b in bcfgs:
            if step_of(Path(b).stem) not in keep:
                continue
            bc = yaml.safe_load(open(b))
            branches.append({"name": Path(b).stem, "dp": manifest.get(f"{sc}/{arm}", {}).get("dp", DP[sc]), "cfg": str(b),
                             "dump": bc["dump_dir"], "scale": sc, "arm": arm})

    ngpu = args.gpus or gpu_count()
    print(f"=== decay-branch {len(branches)} runs (arms={args.arm}, keep {args.keep}/scale) on {ngpu} GPUs ===", flush=True)
    run_jobs(branches, ngpu, log_dir, args.force)

    results = {}
    for b in branches:
        bc = yaml.safe_load(open(b["cfg"]))
        gb = bc["data"]["batch_size"] * bc["grad_acc_steps"] * b["dp"]   # global batch (exact, from cfg)
        cs = int(Path(b["dump"]).name)
        bs = round(cs * 1.25)
        tok = bs * gb * SEQ
        m = bc["model"]
        N = 12 * m["n_layers"] * m["dim"] ** 2 + m["dim"] * (ladder.VOCAB + SEQ * m["n_layers"])
        results.setdefault(f"{b['scale']}/{b['arm']}", []).append(
            {"N": N, "ckpt_step": cs, "branch_steps": bs, "tokens": tok, "tpp": round(tok / N, 2),
             "flops": 6 * N * tok, "bpc": round(read_bpc(b["dump"]), 5)})
    for k in results:
        results[k].sort(key=lambda r: r["tokens"])

    (root / "decay_results.json").write_text(json.dumps(results, indent=2))
    print("\n=== decayed points (tpp:BPC) ===", flush=True)
    for k in sorted(results):
        print(f"  {k}: " + "  ".join(f"{p['tpp']}:{p['bpc']}" for p in results[k]), flush=True)
    print(f"\nwrote {root}/decay_results.json\n=== DECAY FINISHED ===", flush=True)


if __name__ == "__main__":
    main()
