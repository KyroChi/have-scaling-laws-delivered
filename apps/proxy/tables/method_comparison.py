"""Table: RSSL random search vs PTZS coordinate ascent, what each sweeps. The RSSL column is the sampler in
generate_configs.py (realized ranges over our 4M rerun in brackets); the PTZS column is coord_sweep.py's grids."""
import math

from tablelib import ARMS, load, table
from coord_sweep import BATCH, LR, STD, WD
from generate_configs import BATCH_CHOICES

draws = [c for arm in ARMS for c in load("search_configs.json")[arm]]
rows = {r["run"]: r for arm in ARMS for r in load("rows.json")[arm]}


def rng(key, f=lambda v: v, fmt="{:.3g}"):
    v = [f(c) for c in draws]
    return f"[{fmt.format(min(v))}, {fmt.format(max(v))}]"


table(["", "RSSL", "PTZS"], [
    ["Method", "Random search", "Coordinate ascent (batch → lr → σ → wd)"],
    ["Swept model sizes", "4M, 34M, 134M", "4M"],
    ["Zero-shot model sizes", "None", "34M, 134M, 268M (held out)"],
    ["Depth", f"L = round(U²), U ~ U(√2, √48) {rng('L', lambda c: c['n_layers'], '{}')}", "Fixed by ladder"],
    ["Width", f"solved from depth, multiple of 8, to hit N_eff {rng('d', lambda c: c['dim'], '{}')}",
     "Fixed by ladder"],
    ["Head size", f"heads from divisors of dim/8, weighted to more heads {rng('h', lambda c: c['head_dim'], '{}')}",
     "Fixed by ladder"],
    ["Batch size", f"{{{', '.join(map(str, BATCH_CHOICES))}}}", f"{{{', '.join(map(str, BATCH))}}}"],
    ["Learning rate", f"log-uniform [1e-5, 1e-1] {rng('lr', lambda c: c['lr'])}",
     f"{len(LR)} points, ×√2 spacing, {LR[0]:.1e} to {LR[-1]:.2e}"],
    ["Init std σ", "Lingua default", f"{len(STD)} values, {STD[0]} to {STD[-1]}"],
    ["β1", f"logit-uniform [0.7, 0.999] {rng('b1', lambda c: c['beta1'])}", "0.9"],
    ["β2", f"logit-uniform [0.9, 0.9999] {rng('b2', lambda c: c['beta2'])}", "0.95"],
    ["Weight decay", f"log-uniform [1e-4, 1] {rng('wd', lambda c: c['weight_decay'])}", f"{{{', '.join(f'{w:g}' for w in WD)}}}"],
    ["RoPE θ", f"log-uniform [2^10, 2^20] {rng('th', lambda c: math.log2(c['rope_theta']), '2^{:.1f}')}", "1e4"],
    ["Warmup fraction", f"log-uniform [1e-3, 1/8] {rng('w', lambda c: c['warmup'] / c['steps'])}", "~10% of steps"],
])
print(f"RSSL rerun at 4M: {len(load('search_configs.json')['prenorm'])} pre-norm + "
      f"{len(load('search_configs.json')['postnorm'])} post-norm draws; batch sizes drawn: "
      f"{sorted({r['B'] for r in rows.values()})}")
