"""Generate the pre-norm / post-norm sweep configs from Lourie et al.

Reproduces the random-search sampling of the paper's prenorm/postnorm experiment
(Appendix A.2, Figs. 16-17): three scales (4M/34M/134M effective params), two
architecture arms sharing hyperparameters by index, WSD schedule with the paper's
"+25% steps, decay over last 20%" cooldown.

Usage:
    python generate_configs.py --base base_paper.yaml --out configs_paper \
        --dump-root runs/outputs_paper

Each config here is a constant-LR main run (warmup + stable, decay_fraction=0) that
saves 8 checkpoints at 1/8..8/8. The linear WSD cooldown lives in lingua/optim.py;
the decay branches off each checkpoint are produced by branch.py.
"""

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import yaml

VOCAB = 50536
CTX = 1024
BATCH_CHOICES = [64, 128, 256, 512, 1024, 2048, 4096]
TOKENS_PER_PARAM = 32

SCALE_NAMES = {22: "4M", 25: "34M", 27: "134M"}

# scale_exp -> number of sampled configurations per arm (paper Appendix A.2).
EXPERIMENTS = {
    "prenorm": {22: 128, 25: 128, 27: 128},
    "postnorm": {22: 511, 25: 512, 27: 128},
}


def loguniform(rng, lo, hi):
    return float(np.exp(rng.uniform(math.log(lo), math.log(hi))))


def logituniform(rng, lo, hi):
    logit = lambda p: math.log(p / (1.0 - p))
    x = rng.uniform(logit(lo), logit(hi))
    return float(1.0 / (1.0 + math.exp(-x)))


def solve_dim(n_eff_target, n_layers):
    """Positive root of 12*l*d^2 + (V + CTX*l)*d - N_eff = 0, rounded to a multiple of 8.

    From N_eff = (3*d_ff + 4*d)*d*l + d*V + CTX*d*l with d_ff = 8/3*d (SwiGLU/Llama).
    """
    a = 12 * n_layers
    b = VOCAB + CTX * n_layers
    disc = b * b + 4 * a * n_eff_target
    d = (-b + math.sqrt(disc)) / (2 * a)
    return max(8, int(round(d / 8)) * 8)


def effective_params(dim, n_layers):
    return int(12 * n_layers * dim * dim + dim * (VOCAB + CTX * n_layers))


def divisors(n):
    ds = set()
    i = 1
    while i * i <= n:
        if n % i == 0:
            ds.add(i)
            ds.add(n // i)
        i += 1
    return sorted(ds)


def sample_n_heads(rng, dim):
    """DiscreteProportional over divisors k of dim/8 with head_dim=dim/k even and >=16."""
    m = dim // 8
    upper = min(24, m)
    cands = [k for k in divisors(m) if 1 <= k < upper and (m // k) >= 2]
    if not cands:
        return 1  # head_dim = dim
    w = np.array(cands, dtype=float)
    return int(rng.choice(cands, p=w / w.sum()))


def sample_point(sampling_seed, scale_exp, index):
    """Sample one configuration. Depends only on (scale, index) so prenorm/postnorm
    at the same index share every hyperparameter -- the paper's controlled comparison."""
    rng = np.random.default_rng([sampling_seed, scale_exp, index])
    # Fixed draw order so both arms reproduce identical values.
    n_layers = max(2, int(round(rng.uniform(math.sqrt(2), math.sqrt(48)) ** 2)))
    dim = solve_dim(2 ** scale_exp, n_layers)
    n_heads = sample_n_heads(rng, dim)
    head_dim = dim // n_heads
    batch = int(rng.choice(BATCH_CHOICES))
    lr = loguniform(rng, 1e-5, 1e-1)
    beta1 = logituniform(rng, 0.7, 0.999)
    beta2 = logituniform(rng, 0.9, 0.9999)
    weight_decay = loguniform(rng, 1e-4, 1e0)
    rope_theta = loguniform(rng, 2 ** 10, 2 ** 20)
    warmup_frac = loguniform(rng, 1e-3, 1.0 / 8.0)
    return {
        "n_layers": n_layers,
        "dim": dim,
        "n_heads": n_heads,
        "head_dim": head_dim,
        "n_eff_actual": effective_params(dim, n_layers),
        "batch": batch,
        "lr": lr,
        "beta1": beta1,
        "beta2": beta2,
        "weight_decay": weight_decay,
        "rope_theta": rope_theta,
        "warmup_frac": warmup_frac,
    }


def build_overrides(pt, arm, scale_exp, index, dump_root, micro_batch_cap):
    tokens = TOKENS_PER_PARAM * (2 ** scale_exp)  # target params, per the paper
    base_steps = max(1, round(tokens / (pt["batch"] * CTX)))
    warmup = max(1, round(base_steps * pt["warmup_frac"]))

    if pt["batch"] <= micro_batch_cap:
        grad_acc, micro = 1, pt["batch"]
    else:
        grad_acc = pt["batch"] // micro_batch_cap
        micro = pt["batch"] // grad_acc

    ckpt_every = max(1, base_steps // 8)
    name = f"{arm}_{SCALE_NAMES[scale_exp]}_{index:04d}"
    return {
        "name": name,
        "dump_dir": f"{dump_root}/{arm}/{SCALE_NAMES[scale_exp]}/run_{index:04d}",
        "steps": base_steps,
        "grad_acc_steps": grad_acc,
        "optim": {
            "lr": pt["lr"],
            "weight_decay": pt["weight_decay"],
            "beta1": pt["beta1"],
            "beta2": pt["beta2"],
            "warmup": warmup,
            "decay_fraction": 0.0,
        },
        "model": {
            "dim": pt["dim"],
            "n_layers": pt["n_layers"],
            "n_heads": pt["n_heads"],
            "head_dim": pt["head_dim"],
            "rope_theta": pt["rope_theta"],
            "prenorm": arm == "prenorm",
        },
        "data": {"batch_size": micro},
        "checkpoint": {"dump": {"every": ckpt_every}, "eval": {"every": ckpt_every}},
    }


def deep_merge(base, over):
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    here = Path(__file__).resolve().parent
    ap.add_argument("--base", type=Path, default=here / "base_paper.yaml")
    ap.add_argument("--out", type=Path, default=here / "configs_paper")
    ap.add_argument("--dump-root", type=str, default=str(here / "outputs_paper"),
                    help="Root for per-run dump_dir (checkpoints/metrics); prefer shared storage.")
    ap.add_argument("--sampling-seed", type=int, default=0,
                    help="Seeds the HP RNG; fixed => reproducible sweep.")
    ap.add_argument("--micro-batch-cap", type=int, default=64,
                    help="Max sequences per grad-acc step; larger global batches split "
                         "into grad_acc_steps. Power of two.")
    ap.add_argument("--scales", nargs="*", default=list(SCALE_NAMES.values()),
                    help="subset of scale names to write, e.g. 4M")
    args = ap.parse_args()

    base = yaml.safe_load(args.base.read_text())
    manifest = []
    n_written = 0
    for arm, per_scale in EXPERIMENTS.items():
        for scale_exp, count in per_scale.items():
            if SCALE_NAMES[scale_exp] not in args.scales:
                continue
            out_dir = args.out / arm / SCALE_NAMES[scale_exp]
            out_dir.mkdir(parents=True, exist_ok=True)
            for index in range(count):
                pt = sample_point(args.sampling_seed, scale_exp, index)
                over = build_overrides(pt, arm, scale_exp, index,
                                       args.dump_root, args.micro_batch_cap)
                cfg = deep_merge(base, over)
                path = out_dir / f"run_{index:04d}.yaml"
                path.write_text(yaml.safe_dump(cfg, sort_keys=False))
                manifest.append({
                    "arm": arm,
                    "scale": SCALE_NAMES[scale_exp],
                    "scale_exp": scale_exp,
                    "index": index,
                    "config": str(path.relative_to(args.out)),
                    "dump_dir": over["dump_dir"],
                    "steps": over["steps"],
                    "grad_acc_steps": over["grad_acc_steps"],
                    "global_batch": pt["batch"],
                    **{k: pt[k] for k in ("dim", "n_layers", "n_heads", "head_dim",
                                          "n_eff_actual", "lr", "weight_decay",
                                          "beta1", "beta2", "rope_theta")},
                })
                n_written += 1

    (args.out).mkdir(parents=True, exist_ok=True)
    with (args.out / "manifest.jsonl").open("w") as f:
        for row in manifest:
            f.write(json.dumps(row) + "\n")

    print(f"Wrote {n_written} configs to {args.out}")
    for arm, per_scale in EXPERIMENTS.items():
        counts = ", ".join(f"{SCALE_NAMES[s]}:{c}" for s, c in per_scale.items())
        print(f"  {arm}: {counts}  (total {sum(per_scale.values())})")


if __name__ == "__main__":
    main()
