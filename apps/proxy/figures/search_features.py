"""Features of our 4M rerun of the RSSL random search, in the spaces the RSSL sampler draws them in."""
import json
import math
import sys

import numpy as np

from common import HERE, RESULTS

sys.path.insert(0, str(HERE.parent))
from hp_importance import CLIP, logit  # noqa: E402

NAMES = ["learning rate", "batch size", "β1", "β2", "weight decay", "RoPE θ", "warmup fraction", "depth", "head_dim"]


def load(arm):
    """(X, y): X columns follow NAMES (log10 lr, log2 B, logit β1, logit β2, log10 wd, log2 θ, log10 warmup frac,
    sqrt depth, log2 head_dim); y is log final BPC with diverged runs clipped to CLIP."""
    rows = {r["run"]: r for r in json.load(open(RESULTS / "rows.json"))[arm]}
    cfgs = {c["run"]: c for c in json.load(open(RESULTS / "search_configs.json"))[arm]}
    X, y = [], []
    for r in json.load(open(RESULTS / "final_decayed_k8.json"))[arm]:
        c = cfgs[r["run"]]
        X.append([math.log10(c["lr"]), math.log2(rows[r["run"]]["B"]), logit(c["beta1"]), logit(c["beta2"]),
                  math.log10(c["weight_decay"]), math.log2(c["rope_theta"]), math.log10(c["warmup"] / c["steps"]),
                  math.sqrt(c["n_layers"]), math.log2(c["head_dim"])])
        b = r["bpc"]
        y.append(math.log(CLIP if b is None or b != b or b > CLIP else b))
    return np.array(X), np.array(y)
