"""Seed-noise check: rerun a tuned 4M config with different model-init seeds (data order fixed).

Each run is the same full-WSD 32-TPP run as a coord_sweep point, with model.seed varied. Reads the
tuned per-arm HPs from a coord_results.json; writes seed_results.json with per-seed BPC and stats.

    python apps/proxy/seed_sweep.py --coord-results runs/seed_noise/hd80/coord/prenorm/coord_results.json \
        --arm prenorm --out-root runs/seed_noise/hd80/prenorm
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from apps.proxy import coord_sweep as cs

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coord-results", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--base", default=str(HERE / "base_depth_mup.yaml"))
    ap.add_argument("--seeds", type=int, nargs="*", default=list(range(10, 20)))
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--gpus", type=int, default=0)
    args = ap.parse_args()
    cs.set_horizon(args.base)
    hp = json.loads(Path(args.coord_results).read_text())["final_best"][args.arm]
    run_args = argparse.Namespace(out_root=args.out_root, base=args.base, smoke_steps=0,
                                  data_root=None, tokenizer=None, stages=["std"])
    jobs = []
    for s in args.seeds:
        j = cs.make_job(args.arm, hp, run_args)
        j["dump"] = f"{args.out_root}/seed{s}"
        j["name"] = f"{args.arm}_seed{s}"
        j["cmd"] = [c for c in j["cmd"] if not c.startswith(("dump_dir=", "logging.wandb.name="))]
        j["cmd"] += [f"dump_dir={j['dump']}", f"logging.wandb.name={j['name']}", f"model.seed={s}"]
        jobs.append(j)
    log_dir = Path(args.out_root) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    cs.run_jobs(jobs, args.gpus or cs.gpu_count(), log_dir, force=False, dry_run=False)
    bpc = {s: cs.read_bpc(f"{args.out_root}/seed{s}") for s in args.seeds}
    vals = [v for v in bpc.values() if v != float("inf")]
    out = {"arm": args.arm, "hp": hp, "seeds": bpc, "n": len(vals),
           "mean": statistics.mean(vals), "std": statistics.stdev(vals) if len(vals) > 1 else None,
           "min": min(vals), "max": max(vals)}
    (Path(args.out_root) / "seed_results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
