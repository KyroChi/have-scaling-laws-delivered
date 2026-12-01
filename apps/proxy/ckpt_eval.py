"""PHASE 2 of the checkpoint sweep: evaluate the saved checkpoints -> stable val-BPC points.

Reads ckpt_manifest.json (written by ckpt_sweep.py phase 1) and runs apps.main.eval on every
saved checkpoint (1 GPU each, GPU-packed). Each checkpoint is consolidated on first eval (cached
in its own `consolidated/` subdir) and scored on the SAME FineWeb-Edu `*.val.jsonl` the model
trained on (eval_on_val always pulls train_cfg.data.sources from the ckpt's params.json), so the
metric matches our zero-shot points exactly. Collects (step -> D, C=6ND, BPC) into
ckpt_eval_results.json; the 6 largest per scale give 18 points/curve to compare against Lourie's
Fig-15 (their decayed points; decay is negligible here).

    python apps/proxy/ckpt_eval.py \
        --manifest runs/hd32n/ckpt/prenorm/ckpt_manifest.json \
        --out-root runs/hd32n/ckpt/prenorm/eval
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

HERE = Path(__file__).resolve().parent
LINGUA = HERE.parent.parent
SEQ = 1024
VAL_MAX_STEPS = 500     # val sequences scored per checkpoint; plenty for a stable BPC


def write_eval_cfg(ckpt_dir, dump, step, name, cfgdir):
    cfg = {
        "name": name,
        "ckpt_dir": str(ckpt_dir),
        "dump_dir": dump,
        "metric_log_dir": dump,
        "global_step": step,
        "generator": {"dtype": "bf16", "max_tokens": 2048},   # temperature/top_p default; LL eval ignores them
        "harness": None,       # validation-only
        "validation": {"max_steps": VAL_MAX_STEPS, "use_val_from_train_src": True, "root_dir": "", "sources": []},
    }
    p = Path(cfgdir) / f"{name}.yaml"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return str(p)


def read_bpc(dump):
    """mean nll_per_char across val sources -> BPC (bits per char)."""
    p = Path(dump) / "validation.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    vals = []

    def f(x):
        if isinstance(x, dict):
            for k, v in x.items():
                vals.append(v) if (k == "nll_per_char" and isinstance(v, (int, float))) else f(v)
        elif isinstance(x, list):
            for v in x:
                f(v)

    f(d)
    if not vals:
        return None
    return -(sum(vals) / len(vals)) / math.log(2)


def gpu_count():
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=True).stdout
        return sum(1 for l in out.splitlines() if l.strip()) or 1
    except Exception:
        return 1


def run_jobs(jobs, ngpu, log_dir, force):
    """1 GPU per eval, greedy pack. Skips a job whose validation.json already exists (unless force)."""
    pending = list(jobs)
    free = list(range(ngpu))
    running = []
    while pending or running:
        i = 0
        while i < len(pending):
            j = pending[i]
            if (Path(j["dump"]) / "validation.json").exists() and not force:
                print(f"skip (done) {j['name']}", flush=True)
                pending.pop(i)
                continue
            if free:
                gpu = free.pop(0)
                Path(j["dump"]).mkdir(parents=True, exist_ok=True)
                fh = open(Path(log_dir) / f"{j['name']}.log", "w")
                env = dict(os.environ)
                env["CUDA_VISIBLE_DEVICES"] = str(gpu)
                env["WANDB_MODE"] = "disabled"
                env["PYTHONUNBUFFERED"] = "1"
                cmd = ["python", "-m", "torch.distributed.run", "--nproc_per_node=1",
                       f"--master_port={29500 + gpu}", "-m", "apps.main.eval", f"config={j['cfg']}"]
                proc = subprocess.Popen(cmd, cwd=str(LINGUA), env=env, stdout=fh, stderr=subprocess.STDOUT)
                running.append((proc, gpu, j, fh))
                pending.pop(i)
                print(f"launch {j['name']} on GPU {gpu}", flush=True)
            else:
                i += 1
        time.sleep(5)
        still = []
        for proc, gpu, j, fh in running:
            if proc.poll() is None:
                still.append((proc, gpu, j, fh))
                continue
            fh.close()
            free.append(gpu)
            free.sort()
            print(f"done {j['name']} rc={proc.returncode}", flush=True)
        running = still


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-root", help="default: <manifest dir>/eval")
    ap.add_argument("--gpus", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    out_root = Path(args.out_root) if args.out_root else Path(args.manifest).parent / "eval"
    cfgdir = out_root / "configs"
    log_dir = out_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    jobs = []
    for key, m in manifest.items():
        scale, arm = key.split("/")
        for ck in m["checkpoints"]:
            step = int(ck)
            ckpt_dir = Path(m["dump"]) / "checkpoints" / ck
            dump = str(out_root / scale / arm / ck)
            name = f"{scale}_{arm}_{ck}"
            cfg = write_eval_cfg(ckpt_dir, dump, step, name, cfgdir)
            jobs.append({"name": name, "cfg": cfg, "dump": dump, "key": key, "step": step,
                         "batch": m["batch"], "n_eff": m["n_eff"]})

    ngpu = args.gpus or gpu_count()
    print(f"=== PHASE 2 (eval): {len(jobs)} checkpoint evals on {ngpu} GPUs (1 GPU each) ===", flush=True)
    run_jobs(jobs, ngpu, log_dir, args.force)

    results = {}
    for j in jobs:
        bpc = read_bpc(j["dump"])
        D = j["step"] * j["batch"] * SEQ
        N = j["n_eff"]
        results.setdefault(j["key"], []).append({
            "step": j["step"], "tokens": D, "tpp": round(D / N, 2),
            "flops": 6 * N * D, "bpc": (round(bpc, 5) if bpc is not None else None),
        })
    for k in results:
        results[k].sort(key=lambda r: r["tokens"])

    (out_root / "ckpt_eval_results.json").write_text(json.dumps(results, indent=2))
    print("\n=== eval points (step  tpp  flops  BPC) ===", flush=True)
    for k in sorted(results):
        print(f"  {k}:", flush=True)
        for r in results[k]:
            print(f"    {r['step']:>7}  tpp={r['tpp']:>6}  C={r['flops']:.3e}  BPC={r['bpc']}", flush=True)
    print(f"\nwrote {out_root}/ckpt_eval_results.json\n=== PHASE2 FINISHED ===", flush=True)


if __name__ == "__main__":
    main()
