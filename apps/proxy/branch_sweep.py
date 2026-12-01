"""Paper-faithful WSD decay-branching for our 6 final models.

4M (coord-ascent best) + 34M/134M (muP zero-shot), pre & post norm. Per model:
one constant-LR MAIN run saving 8 checkpoints at 1/8..8/8, then 8 DECAY BRANCHES
(branch.py: resume each ckpt, cool the LR over the last 20% of a +25%-extended run) ->
8 decayed (p, d) points per model, 48 total, for the L(p,d)=eps+zeta*p^iota+eta*d^kappa fit
(Lourie et al., Eq 3). Single node, GPU-packed (4M/34M dp1, 134M dp3). Resumable via DONE.
Results stream to <out_root>/branch_results.json.

    python apps/proxy/branch_sweep.py --out-root runs/branch
"""

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from apps.proxy.branch import branch_from_main
from apps.proxy import ladder

HERE = Path(__file__).resolve().parent
LINGUA = HERE.parent.parent
BASE = str(HERE / "base_depth_mup.yaml")

ARMS = ladder.ARMS                      # retuned per-arm muP base constants (see read_hps)
DP_DEFAULT = {"4M": 1, "34M": 1, "134M": 3}
SEQ = ladder.CTX


def deep_merge(b, o):
    out = copy.deepcopy(b)
    for k, v in o.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def write_main_cfg(scale, arm, dp, out_root, cfgdir):
    pl, a = ladder.plan(scale, dp), ARMS[arm]
    base = yaml.safe_load(open(BASE))
    every = max(1, pl["steps"] // 8)   # save 8 checkpoints at 1/8..8/8
    over = {
        "name": f"{scale}_{arm}_main",
        "dump_dir": f"{out_root}/{scale}/{arm}/main",
        "steps": pl["steps"], "grad_acc_steps": pl["grad_acc"],
        "optim": {"lr": a["lr"], "weight_decay": a["wd"], "mup_base_std": a["std"],
                  "warmup": pl["warmup"], "scheduler": "wsd", "decay_fraction": 0.0},  # constant LR
        "model": {"dim": pl["dim"], "n_layers": pl["n_layers"],
                  "n_heads": pl["n_heads"], "n_kv_heads": pl["n_heads"],
                  "prenorm": arm == "prenorm", "mup_base_depth": ladder.MUP_BASE_DEPTH},
        "data": {"batch_size": pl["micro"]},
        "checkpoint": {"dump": {"every": every, "keep": 0}, "eval": {"every": every, "keep": 0}},
    }
    cfg = deep_merge(base, over)
    p = Path(cfgdir) / f"{scale}_{arm}_main.yaml"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return p


def read_bpc(dump):  # Lingua "nll_per_char" is mean LL (<=0); BPC = -LL/ln2
    p = Path(dump) / "metrics.validation.jsonl"
    if not p.exists():
        return float("inf")
    lines = [l for l in p.read_text().splitlines() if l.strip()]
    if not lines:
        return float("inf")
    vals = []

    def find(o):
        if isinstance(o, dict):
            for k, v in o.items():
                (vals.append(v) if k == "nll_per_char" and isinstance(v, (int, float)) else find(v))
        elif isinstance(o, list):
            for v in o:
                find(v)

    find(json.loads(lines[-1]))
    return -(sum(vals) / len(vals)) / math.log(2) if vals else float("inf")


def gpu_count():
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=True).stdout
        return sum(1 for l in out.splitlines() if l.strip()) or 1
    except Exception:
        return 1


def run_jobs(jobs, ngpu, log_dir, force):
    """jobs: list of dict(name, dp, cfg, dump). Greedy GPU pack; idempotent via DONE marker."""
    pending = sorted(jobs, key=lambda j: -j["dp"])
    free = list(range(ngpu))
    running = []
    while pending or running:
        i = 0
        while i < len(pending):
            j = pending[i]
            if (Path(j["dump"]) / "DONE").exists() and not force:
                print(f"skip (DONE) {j['name']}", flush=True)
                pending.pop(i)
                continue
            if len(free) >= j["dp"]:
                gpus = [free.pop(0) for _ in range(j["dp"])]
                Path(j["dump"]).mkdir(parents=True, exist_ok=True)
                fh = open(Path(log_dir) / f"{j['name']}.log", "w")
                env = dict(os.environ)
                env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpus))
                env["WANDB_MODE"] = "disabled"
                env["PYTHONUNBUFFERED"] = "1"
                cmd = ["python", "-m", "torch.distributed.run", f"--nproc_per_node={j['dp']}",
                       f"--master_port={29500 + gpus[0]}", "-m", "apps.main.train", f"config={j['cfg']}"]
                proc = subprocess.Popen(cmd, cwd=str(LINGUA), env=env, stdout=fh, stderr=subprocess.STDOUT)
                running.append((proc, gpus, j, fh))
                pending.pop(i)
                print(f"launch {j['name']} on GPUs {gpus}", flush=True)
            else:
                i += 1
        time.sleep(5)
        still = []
        for proc, gpus, j, fh in running:
            if proc.poll() is None:
                still.append((proc, gpus, j, fh))
                continue
            fh.close()
            free.extend(gpus)
            free.sort()
            if proc.returncode == 0:
                (Path(j["dump"]) / "DONE").write_text("ok\n")
            print(f"done {j['name']} rc={proc.returncode}", flush=True)
        running = still


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="runs/branch")
    ap.add_argument("--scales", nargs="*", default=["4M", "34M", "134M"])
    ap.add_argument("--arms", nargs="*", default=["prenorm", "postnorm"])
    ap.add_argument("--gpus", type=int, default=0)
    ap.add_argument("--dp", type=int, help="override data-parallel degree for all scales run")
    ap.add_argument("--coord-results", help="coord_sweep coord_results.json -> retuned HPs + base batch")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.coord_results:
        ladder.read_hps(args.coord_results)
    dps = {sc: (args.dp or DP_DEFAULT[sc]) for sc in args.scales}
    ngpu = args.gpus or gpu_count()
    cfgdir = Path(args.out_root) / "configs"
    log_dir = Path(args.out_root) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    # Phase 1: constant-LR main runs (save 8 ckpts each)
    mains = []
    for scale in args.scales:
        for arm in args.arms:
            cfg = write_main_cfg(scale, arm, dps[scale], args.out_root, cfgdir)
            mains.append({"name": f"{scale}_{arm}_main", "dp": dps[scale],
                          "cfg": str(cfg), "dump": f"{args.out_root}/{scale}/{arm}/main", "scale": scale, "arm": arm})
    print(f"=== Phase 1: {len(mains)} main runs on {ngpu} GPUs ===", flush=True)
    run_jobs(mains, ngpu, log_dir, args.force)

    # Phase 2: decay branches off each main's 8 checkpoints
    branches = []
    for m in mains:
        for bcfg in branch_from_main(m["cfg"]):
            b = yaml.safe_load(open(bcfg))
            branches.append({"name": Path(bcfg).stem, "dp": dps[m["scale"]],
                             "cfg": str(bcfg), "dump": b["dump_dir"], "scale": m["scale"], "arm": m["arm"]})
    print(f"\n=== Phase 2: {len(branches)} decay branches ===", flush=True)
    run_jobs(branches, ngpu, log_dir, args.force)

    # Collect decayed (p, d) points
    results = {}
    for b in branches:
        gb = ladder.plan(b["scale"], dps[b["scale"]])["batch"]
        # branch dump = .../main_decay/<ckpt_step>; branch trained to round(1.25*ckpt_step)
        ckpt_step = int(Path(b["dump"]).name)
        bsteps = round(ckpt_step * 1.25)
        tokens = bsteps * gb * SEQ
        key = f"{b['scale']}/{b['arm']}"
        results.setdefault(key, []).append({"N": ladder.n_eff(b["scale"]), "ckpt_step": ckpt_step,
                                            "branch_steps": bsteps, "tokens": tokens,
                                            "bpc": round(read_bpc(b["dump"]), 5)})
    for k in results:
        results[k].sort(key=lambda r: r["tokens"])
    (Path(args.out_root) / "branch_results.json").write_text(json.dumps(results, indent=2))

    print("\n=== decayed (p,d) points per model ===", flush=True)
    for k in sorted(results):
        pts = results[k]
        print(f"  {k}: " + " ".join(f"{p['tokens']:.2e}:{p['bpc']:.4f}" for p in pts), flush=True)
    print(f"\nwrote {args.out_root}/branch_results.json", flush=True)
    print("=== branch-sweep FINISHED ===", flush=True)


if __name__ == "__main__":
    main()
