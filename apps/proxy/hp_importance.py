"""Hyperparameter importance from Lourie et al.'s random search (our 4M rerun), fANOVA-style.

Fits a random-forest surrogate of log final validation BPC on the sampled hyperparameters (in the
spaces they were sampled in) and reports, per hyperparameter, its main-effect share of the
surrogate's variance and its permutation importance. The share is the variance of the 1-D partial
dependence over the variance of the surrogate under the product of the marginals (each column
resampled independently), the measure fANOVA decomposes. The search samples hyperparameters
independently, but the finite sample is not: depth and head_dim are coupled and n is small, so the
variance on the sampled configs runs ~1/3 higher and would show up as spurious "interactions".
Runs on the full set and on the better half of configs, per arm. See hp_importance_note.md.

    python apps/proxy/hp_importance.py --configs runs/paper4m/configs \
        --results runs/paper4m/final_decayed_k8.json
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import yaml
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance

FEATURES = ["log10 lr", "log2 batch", "logit beta1", "logit beta2", "log10 wd",
            "log2 rope theta", "log10 warmup frac", "sqrt n_layers", "log2 head_dim"]
CLIP = 3.0  # BPC; diverged (NaN/inf) and blown-up runs are clipped here


def logit(p):
    return math.log(p / (1 - p))


def features(row, cfg):
    return [math.log10(row["lr"]), math.log2(row["global_batch"]), logit(row["beta1"]),
            logit(row["beta2"]), math.log10(row["weight_decay"]), math.log2(row["rope_theta"]),
            math.log10(cfg["optim"]["warmup"] / cfg["steps"]), math.sqrt(row["n_layers"]),
            math.log2(row["head_dim"])]


def load(configs, results, arm):
    manifest = {(r["arm"], f"{r['index']:04d}"): r
                for r in map(json.loads, open(configs / "manifest.jsonl"))}
    X, y = [], []
    for r in json.load(open(results))[arm]:
        bpc = r["bpc"]
        bpc = CLIP if bpc is None or bpc != bpc or bpc > CLIP else bpc
        cfg = yaml.safe_load(open(configs / f"{arm}/4M/run_{r['run']}.yaml"))
        X.append(features(manifest[(arm, r["run"])], cfg))
        y.append(math.log(bpc))
    return np.array(X), np.array(y)


def surrogate(X, y, seed=0):
    return RandomForestRegressor(n_estimators=1000, min_samples_leaf=3, max_features=0.5,
                                 oob_score=True, random_state=seed, n_jobs=-1).fit(X, y)


def product_variance(rf, X, n=4000, seed=0):
    """Variance of rf under the product of X's column marginals."""
    rng = np.random.default_rng(seed)
    return np.var(rf.predict(np.column_stack([rng.choice(X[:, j], n) for j in range(X.shape[1])])))


def importance(X, y):
    rf = surrogate(X, y)
    perm = permutation_importance(rf, X, y, n_repeats=30, random_state=0, n_jobs=-1).importances_mean
    total = product_variance(rf, X)
    main = []
    for j in range(X.shape[1]):
        pd = []
        for g in np.quantile(X[:, j], np.linspace(0.02, 0.98, 25)):
            Xg = X.copy()
            Xg[:, j] = g
            pd.append(rf.predict(Xg).mean())
        main.append(np.var(pd) / total)
    return rf.oob_score_, np.array(main), perm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", type=Path, required=True, help="paper4m configs dir (with manifest.jsonl)")
    ap.add_argument("--results", type=Path, required=True, help="final_decayed_k8.json")
    args = ap.parse_args()
    for arm in ("prenorm", "postnorm"):
        X, y = load(args.configs, args.results, arm)
        for subset in ("all", "better half"):
            keep = np.ones(len(y), bool) if subset == "all" else y <= np.quantile(y, 0.5)
            oob, me, perm = importance(X[keep], y[keep])
            print(f"== {arm} / {subset}: n={keep.sum()}, surrogate OOB R^2 {oob:.2f}, "
                  f"main effects {me.sum():.0%}, interactions {1 - me.sum():.0%}")
            for j in np.argsort(-me):
                print(f"   {FEATURES[j]:18s} main effect {me[j]:6.1%}   permutation {perm[j]:+.3f}")


if __name__ == "__main__":
    main()
