"""Fan out single-GPU Lingua training runs across the local GPUs.

Each manifest config runs as its own `python -m apps.main.train config=...` subprocess
pinned to one GPU (CUDA_VISIBLE_DEVICES), with the torchrun/distributed env scrubbed so
Lingua inits a world of 1. A queue keeps every GPU busy. Idempotent: a config whose
dump_dir holds a DONE marker is skipped, so a re-run resumes where it left off.

paper_protocol.py and coord_sweep.py reuse gpu_count and single_gpu_env from here. Run directly,
it trains each config in a generate_configs.py manifest once, with no checkpoint branching:

    python apps/proxy/run_sweep.py --manifest runs/paper4m/configs/manifest.jsonl \
      --configs-root runs/paper4m/configs --arms prenorm --scales 4M --limit 2 \
      --out-root runs/sweep_test --override steps=20
"""

import argparse
import json
import os
import queue
import subprocess
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
LINGUA = HERE.parent.parent  # apps/proxy -> apps -> lingua root

STRIP_ENV = (
    "RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "GROUP_RANK",
    "ROLE_RANK", "ROLE_NAME", "MASTER_ADDR", "MASTER_PORT",
    "TORCHELASTIC_RUN_ID", "TORCHELASTIC_RESTART_COUNT", "TORCHELASTIC_MAX_RESTARTS",
)


def gpu_count():
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=True).stdout
        return sum(1 for line in out.splitlines() if line.strip()) or 1
    except Exception:
        return 1


def single_gpu_env(gpu):
    env = {k: v for k, v in os.environ.items() if k not in STRIP_ENV}
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["WORLD_SIZE"] = "1"
    env["RANK"] = "0"
    env["LOCAL_RANK"] = "0"
    env["MASTER_ADDR"] = "127.0.0.1"
    env["MASTER_PORT"] = str(29500 + gpu)
    cache = f"/tmp/sweep_cache_gpu{gpu}"
    env["TRITON_CACHE_DIR"] = f"{cache}/triton"
    env["TORCHINDUCTOR_CACHE_DIR"] = f"{cache}/inductor"
    return env


def run_one(job, gpu, args, log_dir):
    name = f"{job['arm']}_{job['scale']}_{job['index']:04d}"
    dump = f"{args.out_root}/{job['arm']}/{job['scale']}/run_{job['index']:04d}"
    done = Path(dump) / "DONE"
    if done.exists() and not args.force:
        return name, "skipped"
    cfg = (args.configs_root / job["config"]).resolve()
    cmd = ["python", "-m", "apps.main.train", f"config={cfg}",
           f"dump_dir={dump}", f"logging.wandb.name={name}"]
    if args.data_root:
        cmd.append(f"data.root_dir={args.data_root}")
    if args.tokenizer:
        cmd.append(f"data.tokenizer.path={args.tokenizer}")
    cmd += args.override
    if args.dry_run:
        return name, "DRY CUDA_VISIBLE_DEVICES=%d %s" % (gpu, " ".join(cmd))
    logf = Path(log_dir) / f"{name}.log"
    with open(logf, "w") as f:
        rc = subprocess.run(cmd, cwd=str(LINGUA), env=single_gpu_env(gpu),
                            stdout=f, stderr=subprocess.STDOUT).returncode
    if rc == 0:
        done.parent.mkdir(parents=True, exist_ok=True)
        done.write_text("ok\n")
        return name, "done"
    return name, f"FAILED rc={rc} ({logf})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=HERE / "configs_paper/manifest.jsonl")
    ap.add_argument("--configs-root", type=Path, default=HERE / "configs_paper")
    ap.add_argument("--out-root", default="runs/outputs")
    ap.add_argument("--gpus", type=int, default=0, help="0 = auto-detect via nvidia-smi")
    ap.add_argument("--arms", nargs="*")
    ap.add_argument("--scales", nargs="*")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--data-root")
    ap.add_argument("--tokenizer")
    ap.add_argument("--override", nargs="*", default=[], help="extra OmegaConf KEY=VALUE overrides")
    ap.add_argument("--force", action="store_true", help="re-run even if DONE exists")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rows = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    jobs = [r for r in rows
            if (not args.arms or r["arm"] in args.arms)
            and (not args.scales or r["scale"] in args.scales)]
    jobs.sort(key=lambda r: -r.get("n_eff_actual", 0))  # longest first, to balance GPUs
    if args.limit:
        jobs = jobs[:args.limit]

    ngpu = args.gpus or gpu_count()
    log_dir = Path(args.out_root) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(jobs)} jobs across {ngpu} GPU(s); out={args.out_root}", flush=True)

    q = queue.Queue()
    for j in jobs:
        q.put(j)
    results = []
    lock = threading.Lock()

    def worker(gpu):
        while True:
            try:
                j = q.get_nowait()
            except queue.Empty:
                return
            name, status = run_one(j, gpu, args, log_dir)
            with lock:
                results.append(status.split()[0])
                print(f"[gpu{gpu}] {name}: {status}", flush=True)

    threads = [threading.Thread(target=worker, args=(g,)) for g in range(ngpu)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    done = results.count("done")
    skipped = results.count("skipped")
    failed = sum(1 for r in results if r.startswith("FAILED"))
    print(f"\nsummary: {done} done, {skipped} skipped, {failed} failed, {len(jobs)} total", flush=True)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
