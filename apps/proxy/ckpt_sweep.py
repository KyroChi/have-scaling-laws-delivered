"""PHASE 1 of the checkpoint sweep (train + SAVE checkpoints; NO WSD branching).

One constant-LR run per (scale, arm) to 32 TPP, saving 8 checkpoints at steps/8..steps (keep=0
-> keep all 8). NO inline eval (one final eval only). Phase 2 (ckpt_eval.py) then evaluates each
saved checkpoint to get the stable (D, BPC) points -- the 6 largest match Lourie et al.'s kept
budgets. We compare our *stable* points to their *decayed* Fig-15 (decay is negligible at this
scale). Reads retuned per-arm HPs via --coord-results. One run per scale; no branches, no extra runs.

    python apps/proxy/ckpt_sweep.py --ladder hd32n --arms prenorm \
        --coord-results runs/hd32n/coord/prenorm/coord_results.json \
        --out-root runs/hd32n/ckpt/prenorm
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
from apps.proxy import ladder

HERE = Path(__file__).resolve().parent
LINGUA = HERE.parent.parent
DP = {"4M": 1, "34M": 2, "134M": 6, "268M": 4}  # reference dp: sets the global batch; capped at --gpus
SEQ = ladder.CTX
MAXTPP = 32  # our training budget; checkpoints at 4..32 TPP span their kept range
NCKPT = 8  # save 8 checkpoints; phase-2 eval keeps the 6 largest (drop 2 smallest)


def deep_merge(b, o):
    out = copy.deepcopy(b)
    for k, v in o.items():
        out[k] = (
            deep_merge(out[k], v)
            if isinstance(v, dict) and isinstance(out.get(k), dict)
            else v
        )
    return out


def write_cfg(scale, arm, dp, out_root, cfgdir, param="mup"):
    pl = ladder.plan(scale, DP[scale])
    if dp != DP[scale]:
        pl = ladder.refit(pl, dp)
    a, pr = ladder.ARMS[arm], ladder.PARAMS[param]
    steps = max(NCKPT, round(MAXTPP / ladder.TPP * ladder.tokens(scale) / (pl["batch"] * SEQ)))
    every = max(1, steps // NCKPT)
    dump = f"{out_root}/{scale}/{arm}"
    over = {
        "name": f"{scale}_{arm}_ckpt",
        "dump_dir": dump,
        "steps": steps,
        "grad_acc_steps": pl["grad_acc"],
        "optim": {
            "lr": a["lr"],
            "weight_decay": a["wd"],
            "warmup": pl["warmup"],
            "scheduler": "wsd",
            "decay_fraction": 0.0,
        },  # constant LR, no decay
        "model": {
            "dim": pl["dim"],
            "n_layers": pl["n_layers"],
            "n_heads": pl["n_heads"],
            "n_kv_heads": pl["n_heads"],
            "head_dim": pl["head_dim"],
            "prenorm": arm == "prenorm",
            "mup_base_depth": pr["mup_base_depth"],
            "mup_base_head_dim": ladder.MUP_BASE_HEAD_DIM,
        },
        "data": {"batch_size": pl["micro"]},
        # dump 8 checkpoints (keep=0 -> keep all); eval only once at the end (phase 2 does the real eval)
        "checkpoint": {
            "dump": {"every": every, "keep": 0},
            "eval": {"every": steps, "keep": 0},
        },
    }
    over["optim"].update(pr.get("optim", {}))
    if param == "mup":
        over["optim"]["mup_base_std"] = a["std"]
    cfg = deep_merge(yaml.safe_load(open(HERE / pr["base"])), over)
    src = ladder.LADDERS[ladder.LADDER].get("data_source", {}).get(scale)
    if src:
        cfg["data"]["sources"] = {src: 1.0}
    p = Path(cfgdir) / f"{scale}_{arm}_ckpt.yaml"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return {
        "name": f"{scale}_{arm}",
        "dp": dp,
        "cfg": str(p),
        "dump": dump,
        "scale": scale,
        "arm": arm,
        "batch": pl["batch"],
    }


def read_points(dump, N, batch):
    p = Path(dump) / "metrics.validation.jsonl"
    if not p.exists():
        return []
    pts = []
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            o = json.loads(line)
        except Exception:
            continue
        step = o.get("global_step")
        vals = []

        def f(x):
            if isinstance(x, dict):
                for k, v in x.items():
                    vals.append(v) if k == "nll_per_char" and isinstance(
                        v, (int, float)
                    ) else f(v)
            elif isinstance(x, list):
                for v in x:
                    f(v)

        f(o)
        if step and vals:
            bpc = -(sum(vals) / len(vals)) / math.log(2)
            D = step * batch * SEQ
            pts.append(
                {
                    "step": step,
                    "tokens": D,
                    "tpp": round(D / N, 2),
                    "flops": 6 * N * D,
                    "bpc": round(bpc, 5),
                }
            )
    pts.sort(key=lambda r: r["tokens"])
    return pts


def gpu_count():
    try:
        out = subprocess.run(
            ["nvidia-smi", "-L"], capture_output=True, text=True, check=True
        ).stdout
        return sum(1 for l in out.splitlines() if l.strip()) or 1
    except Exception:
        return 1


def run_jobs(jobs, ngpu, log_dir, force):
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
                cmd = [
                    "python",
                    "-m",
                    "torch.distributed.run",
                    f"--nproc_per_node={j['dp']}",
                    f"--master_port={29500 + gpus[0]}",
                    "-m",
                    "apps.main.train",
                    f"config={j['cfg']}",
                ]
                proc = subprocess.Popen(
                    cmd, cwd=str(LINGUA), env=env, stdout=fh, stderr=subprocess.STDOUT
                )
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
    ap.add_argument("--out-root", default="runs/hd32n/ckpt")
    ap.add_argument("--scales", nargs="*", default=["4M", "34M", "134M"])
    ap.add_argument("--arms", nargs="*", default=["prenorm", "postnorm"])
    ap.add_argument("--coord-results")
    ap.add_argument("--param", default="mup", help="a key of the ladder's params")
    ap.add_argument("--ladder", choices=sorted(ladder.LADDERS), default="hd32n")
    ap.add_argument("--gpus", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    ladder.use(args.ladder)
    if args.coord_results:
        ladder.read_hps(args.coord_results)
    ngpu = args.gpus or gpu_count()
    cfgdir = Path(args.out_root) / "configs"
    log_dir = Path(args.out_root) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    jobs = [
        write_cfg(s, arm, min(DP[s], ngpu), args.out_root, cfgdir, args.param)
        for s in args.scales
        for arm in args.arms
    ]
    print(
        f"=== PHASE 1 (train+save): {len(jobs)} runs (constant LR, {MAXTPP} TPP, {NCKPT} ckpts each) on {ngpu} GPUs ===",
        flush=True,
    )
    run_jobs(jobs, ngpu, log_dir, args.force)
    manifest = {}
    for j in jobs:
        ck = (
            sorted(d.name for d in Path(j["dump"], "checkpoints").iterdir())
            if Path(j["dump"], "checkpoints").is_dir()
            else []
        )
        manifest[f"{j['scale']}/{j['arm']}"] = {
            "dump": j["dump"],
            "batch": j["batch"],
            "dp": j["dp"],
            "n_eff": ladder.n_eff(j["scale"]),
            "checkpoints": ck,
        }
    (Path(args.out_root) / "ckpt_manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )
    print("\n=== checkpoints saved per model ===", flush=True)
    for k in sorted(manifest):
        print(
            f"  {k}: {len(manifest[k]['checkpoints'])} ckpts {manifest[k]['checkpoints']}",
            flush=True,
        )
    print(
        f"\nwrote {args.out_root}/ckpt_manifest.json\n=== PHASE1 FINISHED (now run ckpt_eval.py) ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
