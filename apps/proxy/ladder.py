"""Model ladder and muP/CompleteP constants shared by the pipeline scripts.

Width-muP (mup_base_dim) transfers lr/std/wd across width; CompleteP (mup_base_depth) makes the
base_depth/L residual multiplier == 1 at the base and keeps the tuned HPs valid across depth. Model
shapes are fixed by the table; batch and steps are derived from the tuned 4M base batch via sqrt(D)
scaling at a fixed 32 TPP.

"hd32" scales head_dim 32 -> 64 -> 128 at constant aspect d/L = 16 (dim 64/L4 -> 256/L16 -> 512/L32).
head_dim grows with width, so muP adds the sqrt(base_head_dim)/head_dim attention scale
(model.mup_base_head_dim). "hd32n" is the ladder in the paper: the same shapes plus a 268M rung, trained
to the nominal token budget 32 x 2^k instead of 32 x N_eff.
"""

import json
import math
from pathlib import Path

VOCAB, CTX, TPP = 50536, 1024, 32
MICRO_CAP = 64  # max sequences per micro-step (grad-acc inner)
BASE_SCALE = "4M"

LADDERS = {
    "hd32": {
        "shapes": {
            "4M": {"dim": 64, "n_layers": 4, "n_heads": 2, "head_dim": 32},
            "34M": {"dim": 256, "n_layers": 16, "n_heads": 4, "head_dim": 64},
            "134M": {"dim": 512, "n_layers": 32, "n_heads": 4, "head_dim": 128},
        },
        "base_dim": 64, "base_depth": 4, "base_head_dim": 32,
        "params": {"mup": {"base": "base_hd32_mup.yaml"}},
    },
}


# "hd32n": the hd32 shapes trained to the paper's nominal token budget, TPP x 2^k (2^22, 2^25, 2^27),
# instead of TPP x actual N_eff.
# 268M rung (d640/L40, 5 x 128, aspect 16) trains on fineweb_edu_268m_shuffled (prep_data_268m.py): the 6bt
# chunk followed by new disjoint documents, same validation file, so 10.7B tokens without repetition.
LADDERS["hd32n"] = {**LADDERS["hd32"], "nominal_tokens": True,
                    "shapes": {**LADDERS["hd32"]["shapes"],
                               "268M": {"dim": 640, "n_layers": 40, "n_heads": 5, "head_dim": 128}},
                    "micro_cap": {"134M": 32, "268M": 32},  # d512/L32 OOMs at micro 60
                    "data_source": {"268M": "fineweb_edu_268m_shuffled"}}
NOMINAL_N = {"4M": 2**22, "34M": 2**25, "134M": 2**27, "268M": 2**28}


def use(name):
    """Select the active ladder: rebinds SHAPES / MUP_BASE_* / PARAMS for every helper here."""
    global LADDER, SHAPES, MUP_BASE_DIM, MUP_BASE_DEPTH, MUP_BASE_HEAD_DIM, PARAMS
    lad = LADDERS[name]
    LADDER, SHAPES = name, lad["shapes"]
    MUP_BASE_DIM, MUP_BASE_DEPTH, MUP_BASE_HEAD_DIM = lad["base_dim"], lad["base_depth"], lad["base_head_dim"]
    PARAMS = {k: {**v, "mup_base_depth": MUP_BASE_DEPTH} for k, v in lad["params"].items()}


use("hd32n")
# Per-arm muP base constants (filled by the retune; read_hps() overrides from coord_results).
ARMS = {
    "prenorm": {"std": 0.02, "wd": 1e-4, "lr": 9.050966799187809e-3},
    "postnorm": {"std": 0.04, "wd": 1e-3, "lr": 1.131370849898476e-3},
}
# Retuned 4M base batch (sequences). Overridden by read_hps() once the L2 retune lands.
BASE_BATCH = 256


def n_eff(scale):
    s = SHAPES[scale]
    d, L = s["dim"], s["n_layers"]
    return 12 * L * d**2 + d * (VOCAB + CTX * L)


def tokens(scale):
    if LADDERS[LADDER].get("nominal_tokens"):
        return TPP * NOMINAL_N[scale]
    return TPP * n_eff(scale)


def _decompose(batch_seq, dp, cap=MICRO_CAP):
    """batch_seq sequences across dp GPUs -> (micro<=MICRO_CAP, grad_acc, actual_batch)."""
    per_gpu = max(1, round(batch_seq / dp))
    grad_acc = max(1, math.ceil(per_gpu / cap))
    micro = max(1, round(per_gpu / grad_acc))
    return micro, grad_acc, micro * grad_acc * dp


def plan(scale, dp, base_batch=None):
    """Return the launch plan for a scale: shape + sqrt(D)-scaled batch/steps at 32 TPP."""
    base_batch = base_batch or BASE_BATCH
    ratio = math.sqrt(tokens(scale) / tokens(BASE_SCALE))
    target = base_batch * ratio
    micro, grad_acc, batch = _decompose(target, dp, LADDERS[LADDER].get("micro_cap", {}).get(scale, MICRO_CAP))
    tok = tokens(scale)
    steps = max(1, round(tok / (batch * CTX)))
    warmup = max(1, round(0.1 * steps))
    s = SHAPES[scale]
    return {
        "scale": scale,
        "dim": s["dim"],
        "n_layers": s["n_layers"],
        "n_heads": s["n_heads"],
        "head_dim": s["head_dim"],
        "dp": dp,
        "micro": micro,
        "grad_acc": grad_acc,
        "batch": batch,
        "steps": steps,
        "warmup": warmup,
        "tokens": batch * steps * CTX,
        "n_eff": n_eff(scale),
        "tpp": batch * steps * CTX / n_eff(scale),
    }


def refit(pl, dp):
    """Re-split a plan's global batch over dp GPUs, keeping batch (and so steps) unchanged.

    The reference dp only sets how the batch was rounded; fewer GPUs just means more grad-acc.
    """
    cap = LADDERS[LADDER].get("micro_cap", {}).get(pl["scale"], MICRO_CAP)
    b = pl["batch"]
    for ga in range(1, b + 1):
        if b % (dp * ga) == 0 and b // (dp * ga) <= cap:
            return {**pl, "dp": dp, "grad_acc": ga, "micro": b // (dp * ga)}
    raise ValueError(f"{pl['scale']}: batch {b} has no split over {dp} GPUs with micro <= {cap}")


def model_overrides(scale, arm):
    """OmegaConf model.* overrides for a scale+arm (shape + prenorm; muP constants stay base)."""
    s = SHAPES[scale]
    return {
        "model.dim": s["dim"],
        "model.n_layers": s["n_layers"],
        "model.n_heads": s["n_heads"],
        "model.n_kv_heads": s["n_heads"],
        "model.prenorm": "true" if arm == "prenorm" else "false",
        "model.mup_base_depth": MUP_BASE_DEPTH,
    }


def read_hps(coord_results):
    """Load retuned per-arm HPs + base batch from a coord_sweep coord_results.json.

    Mutates ARMS/BASE_BATCH in place and returns (arms, base_batch). Batch is taken from
    the prenorm arm (shared across the ladder for a clean per-arm-only comparison).
    """
    global BASE_BATCH
    data = json.loads(Path(coord_results).read_text())
    fb = data.get("final_best", {})
    for arm, hp in fb.items():
        if arm in ARMS:
            ARMS[arm] = {"std": hp["std"], "wd": hp["wd"], "lr": hp["lr"]}
    # Base batch: prefer prenorm, else whichever arm the file holds (coord_sweep run on one arm).
    for pref in ("prenorm", "postnorm"):
        if pref in fb and "batch" in fb[pref]:
            BASE_BATCH = fb[pref]["batch"]
            break
    return ARMS, BASE_BATCH


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Print the ladder plan.")
    ap.add_argument("--ladder", choices=sorted(LADDERS), default="hd32n")
    ap.add_argument(
        "--coord-results", help="coord_sweep coord_results.json to read HPs from"
    )
    ap.add_argument(
        "--dp",
        type=lambda s: dict(x.split("=") for x in s.split(",")),
        default={"4M": 1, "34M": 1, "134M": 3},
        help="per-scale dp, e.g. 4M=1,34M=1,134M=3",
    )
    a = ap.parse_args()
    use(a.ladder)
    if a.coord_results:
        read_hps(a.coord_results)
        print(f"loaded retune: BASE_BATCH={BASE_BATCH}  ARMS={ARMS}\n")
    dp = {k: int(v) for k, v in a.dp.items()}
    print(
        f"{'scale':>5} {'dim':>4} {'L':>3} {'h':>3} {'dp':>3} {'micro':>6} {'ga':>3} "
        f"{'batch':>6} {'steps':>6} {'warm':>5} {'tokens':>12} {'N':>12} {'TPP':>5}"
    )
    for sc in SHAPES:
        p = plan(sc, dp.get(sc, 1))
        print(
            f"{sc:>5} {p['dim']:>4} {p['n_layers']:>3} {p['n_heads']:>3} {p['dp']:>3} "
            f"{p['micro']:>6} {p['grad_acc']:>3} {p['batch']:>6} {p['steps']:>6} "
            f"{p['warmup']:>5} {p['tokens']:>12,} {p['n_eff']:>12,} {p['tpp']:>5.1f}"
        )
