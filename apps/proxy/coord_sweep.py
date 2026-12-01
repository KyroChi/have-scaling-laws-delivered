"""Staged coordinate-ascent HP tune at the 4M muP base (Lourie-style pre/post-norm).

Tunes four coordinates in order -- batch -> lr -> base_std -> weight_decay -- one at a
time, fixing the others at the running best and picking each by decayed validation BPC.
Runs the 4M muP+CompleteP base given by --base (hd32n: base_hd32_mup.yaml, d64/L4; seed-noise
reference: base_depth_mup.yaml, d80/L2); the winning base_lr / base_std / base_wd / batch then
zero-shot up the ladder (ckpt_sweep.py) via width-muP + CompleteP depth.

Each run is a full WSD schedule (warmup + stable + 20% linear cooldown) to a fixed token
horizon (32 tokens/param), so the final-step validation BPC is the decayed val loss. Runs
fan out one-per-GPU; a per-config DONE marker makes the whole sweep resumable.
Both arms (prenorm, postnorm) are tuned independently but their stage runs are launched
together to fill the GPUs. Results stream to <out_root>/coord_results.json.

    python apps/proxy/coord_sweep.py --out-root runs/coord_sweep
"""

import argparse
import json
import math
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # lingua root, for apps.* imports
from apps.proxy.run_sweep import LINGUA, gpu_count, single_gpu_env

HERE = Path(__file__).resolve().parent

VOCAB, CTX = 50536, 1024
# 4M @ L2 exact param count: 12*L*d^2 + d*(V + 1024*L) with d=80, L=2.
N_EFF = 12 * 2 * 80 ** 2 + 80 * (VOCAB + 1024 * 2)  # = 4,360,320
TOKENS = 32 * N_EFF                 # 32 tokens/param horizon (~139.5M)
MICRO_CAP = 64                      # max sequences per grad-acc step

# Coordinate grids.
BATCH = [64, 96, 128, 192, 256]
LR = [4.0e-4 * 2 ** (k / 2) for k in range(-4, 14)]  # x sqrt(2), 18 pts 1e-4..3.62e-2 (postnorm pins high @L2)
STD = [0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32]
WD = [1e-4, 1e-3, 1e-2, 1e-1]
GRID = {"batch": BATCH, "lr": LR, "std": STD, "wd": WD}
ORDER = ["batch", "lr", "std", "wd"]
DEFAULTS = {"batch": 128, "lr": 4.0e-4, "std": 0.02, "wd": 1e-2}  # pre-tune anchors


def hp_for(best, coord, v):
    """Anchors with one coordinate moved."""
    return {**best, coord: v}


def tag(hp, std=True):
    s = f"_s{hp['std']:.1e}" if std else ""
    return f"b{hp['batch']}_lr{hp['lr']:.3e}{s}_wd{hp['wd']:.1e}"


def set_horizon(base_cfg, horizon_n=None):
    """32 TPP of the base config's own shape (N_eff = 12*L*d^2 + d*(V + 1024*L)), or of horizon_n."""
    global N_EFF, TOKENS
    import yaml
    m = yaml.safe_load(open(base_cfg))["model"]
    d, L = m["dim"], m["n_layers"]
    N_EFF = 12 * L * d ** 2 + d * (VOCAB + 1024 * L)
    TOKENS = 32 * (horizon_n or N_EFF)


def steps_for(batch, smoke_steps):
    s = max(1, round(TOKENS / (batch * CTX)))
    return min(s, smoke_steps) if smoke_steps else s


def make_job(arm, hp, args):
    batch = hp["batch"]
    grad_acc = max(1, math.ceil(batch / MICRO_CAP))  # keep micro <= MICRO_CAP (e.g. b96 -> ga2 micro48)
    micro = batch // grad_acc
    steps = steps_for(batch, args.smoke_steps)
    warmup = max(1, min(round(0.1 * steps), steps - 1))
    use_std = "std" in args.stages
    dump = f"{args.out_root}/{arm}/{tag(hp, use_std)}"
    name = f"{arm}_{tag(hp, use_std)}"
    cmd = [
        "python", "-m", "apps.main.train", f"config={args.base}",
        f"dump_dir={dump}", f"logging.wandb.name={name}",
        f"model.prenorm={'true' if arm == 'prenorm' else 'false'}",
        f"data.batch_size={micro}", f"grad_acc_steps={grad_acc}", f"steps={steps}",
        f"optim.warmup={warmup}", f"optim.lr={hp['lr']}",
        f"optim.weight_decay={hp['wd']}",
        f"checkpoint.dump.every={steps}", f"checkpoint.eval.every={steps}",
    ]
    if use_std:
        cmd.append(f"optim.mup_base_std={hp['std']}")
    if args.data_root:
        cmd.append(f"data.root_dir={args.data_root}")
    if args.tokenizer:
        cmd.append(f"data.tokenizer.path={args.tokenizer}")
    return {"arm": arm, "hp": hp, "name": name, "dump": dump, "cmd": cmd}


def read_bpc(dump):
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
                if k == "nll_per_char" and isinstance(v, (int, float)):
                    vals.append(v)
                else:
                    find(v)
        elif isinstance(o, list):
            for v in o:
                find(v)

    find(json.loads(lines[-1]))
    # Lingua's "nll_per_char" is actually mean LOG-LIKELIHOOD per char (<=0); negate for true BPC.
    return -(sum(vals) / len(vals)) / math.log(2) if vals else float("inf")


def run_jobs(jobs, ngpu, log_dir, force, dry_run):
    """Fan out jobs one-per-GPU. Idempotent via a DONE marker in each dump dir."""
    uniq = {}
    for j in jobs:
        uniq[j["dump"]] = j          # dedup configs shared across stages
    pending = list(uniq.values())
    if dry_run:
        for j in pending:
            print(f"  DRY {j['name']}\n      {' '.join(j['cmd'])}", flush=True)
        return
    q = queue.Queue()
    for j in pending:
        q.put(j)
    lock = threading.Lock()

    def worker(gpu):
        while True:
            try:
                j = q.get_nowait()
            except queue.Empty:
                return
            done = Path(j["dump"]) / "DONE"
            if done.exists() and not force:
                with lock:
                    print(f"[gpu{gpu}] {j['name']}: skipped (DONE)", flush=True)
                continue
            Path(j["dump"]).mkdir(parents=True, exist_ok=True)
            logf = Path(log_dir) / f"{j['name']}.log"
            env = single_gpu_env(gpu)
            env["WANDB_MODE"] = os.environ.get("WANDB_MODE", "disabled")
            env["PYTHONUNBUFFERED"] = "1"
            with open(logf, "w") as f:
                rc = subprocess.run(j["cmd"], cwd=str(LINGUA), env=env,
                                    stdout=f, stderr=subprocess.STDOUT).returncode
            status = "done" if rc == 0 else f"FAILED rc={rc}"
            if rc == 0:
                done.write_text("ok\n")
            with lock:
                print(f"[gpu{gpu}] {j['name']}: {status} ({logf})", flush=True)

    threads = [threading.Thread(target=worker, args=(g,)) for g in range(ngpu)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(HERE / "base_depth_mup.yaml"))
    ap.add_argument("--out-root", default="runs/coord_sweep")
    ap.add_argument("--arms", nargs="*", default=["prenorm", "postnorm"])
    ap.add_argument("--stages", nargs="*", default=ORDER, help="subset/order of coordinates")
    ap.add_argument("--gpus", type=int, default=0, help="0 = auto-detect")
    ap.add_argument("--data-root")
    ap.add_argument("--tokenizer")
    ap.add_argument("--anchors", help='JSON {arm: {hp: value}} overriding DEFAULTS, e.g. a previous stage\'s winner')
    ap.add_argument("--horizon-n", type=int, help="token budget = 32 x this (e.g. nominal 2^22) instead of N_eff")
    ap.add_argument("--smoke-steps", type=int, default=0, help=">0 caps steps (quick pipeline test)")
    ap.add_argument("--limit", type=int, help="run only the first N grid values of each stage")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    set_horizon(args.base, args.horizon_n)

    ngpu = args.gpus or gpu_count()
    log_dir = Path(args.out_root) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    anchors = json.loads(args.anchors) if args.anchors else {}
    best = {arm: {**DEFAULTS, **anchors.get(arm, {})} for arm in args.arms}
    results = {"tokens": TOKENS, "n_eff": N_EFF, "order": args.stages,
               "grids": {k: GRID[k] for k in args.stages}, "defaults": DEFAULTS, "anchors": anchors,
               "arms": args.arms, "stages": [], "final_best": {}}

    def dump_results():
        Path(args.out_root).mkdir(parents=True, exist_ok=True)
        results["final_best"] = {a: dict(best[a]) for a in args.arms}
        (Path(args.out_root) / "coord_results.json").write_text(json.dumps(results, indent=2))

    print(f"coord-ascent: {args.arms} x {args.stages} on {ngpu} GPU(s); "
          f"tokens={TOKENS:,}; out={args.out_root}", flush=True)

    for coord in args.stages:
        vals = GRID[coord][:args.limit] if args.limit else GRID[coord]
        jobs = [make_job(arm, hp_for(best[arm], coord, v), args) for arm in args.arms for v in vals]
        print(f"\n=== stage '{coord}': {vals} -> {len(jobs)} runs "
              f"(anchors {{{', '.join(f'{a}:{best[a]}' for a in args.arms)}}}) ===", flush=True)
        run_jobs(jobs, ngpu, log_dir, args.force, args.dry_run)
        if args.dry_run:
            continue
        stage = {"coord": coord, "values": vals, "arms": {}}
        for arm in args.arms:
            scored = [(v, read_bpc(f"{args.out_root}/{arm}/{tag(hp_for(best[arm], coord, v), 'std' in args.stages)}")) for v in vals]
            vbest, bbest = min(scored, key=lambda t: t[1])
            if math.isinf(bbest):
                print(f"  !! {arm}/{coord}: all runs failed (inf BPC) -- keeping {best[arm][coord]}", flush=True)
            else:
                best[arm] = hp_for(best[arm], coord, vbest)
            stage["arms"][arm] = {"scored": [{"val": v, "bpc": b} for v, b in scored],
                                  "best_val": vbest, "best_bpc": bbest}
            print(f"  {arm}: best {coord}={vbest} (BPC {bbest:.4f}) | "
                  + " ".join(f"{v}:{b:.4f}" for v, b in scored), flush=True)
        results["stages"].append(stage)
        dump_results()

    dump_results()
    print("\n=== FINAL tuned HPs (4M base) ===", flush=True)
    for arm in args.arms:
        b = best[arm]
        print(f"  {arm}: batch={b['batch']} lr={b['lr']:.3e} base_std={b['std']} wd={b['wd']}", flush=True)
    print(f"\nwrote {args.out_root}/coord_results.json", flush=True)


if __name__ == "__main__":
    main()
