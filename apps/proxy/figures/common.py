"""Shared data and constants for the paper figures.

Inputs come from apps/proxy/results/ (override with PROXY_RESULTS). Figures go to the directory given as the first
command-line argument, else FIGURES_OUT, else apps/proxy/figures/out/.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import ListedColormap, to_hex

HERE = Path(__file__).resolve().parent
RESULTS = Path(os.environ.get("PROXY_RESULTS", HERE.parent / "results"))
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("FIGURES_OUT", HERE / "out"))
ARMS = ("prenorm", "postnorm")

# Palette: every figure color is defined here. Methods have fixed colors (PTZS magenta, RSSL near-black); PTZS is drawn
# solid with filled markers and RSSL dashed with hollow, white-filled markers. Every other categorical color (arms,
# hyperparameters) is sampled from PLASMA80; the rest are neutrals.
PLASMA80 = ListedColormap(colormaps["plasma"](np.linspace(0, 0.8, 256)), name="plasma80")


def plasma80(x):
    """Hex color at position x in [0, 1] of PLASMA80 (plasma 0-0.8)."""
    return to_hex(PLASMA80(x))


def plasma80_series(n):
    """n categorical colors at the midpoints of n equal bins of PLASMA80."""
    return [plasma80((i + 0.5) / n) for i in range(n)]


COLOR = {"prenorm": plasma80(0.25), "postnorm": plasma80(0.9)}  # plasma 0.20 / 0.72
PRE, POST = COLOR["prenorm"], COLOR["postnorm"]
OURS_C = plasma80(0.625)  # PTZS: plasma 0.50
RSSL_C = "#343a40"   # RSSL
INK, MUTED = "#1b1f24", "#5c6672"
SPINE = "#adb5bd"    # axes edges, shaded ranges, neutral bars
FAINT = "#ced4da"    # out-of-range / diverged points
FRAME = "#dee2e6"    # legend frames
GRID = "#e9ecef"
HP_INTER, HP_REST = "#8a939c", "#d9dde1"  # neutral grays for fanova_summary's interaction / remainder segments
HP_HUE = dict(zip(("lr", "batch", "depth"), plasma80_series(3)))  # fanova_summary hyperparameter segments
RSSL_LS = (0, (5, 3))
STYLE = {"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": SPINE,
         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED}

VOCAB, CTX = 50536, 1024
N_EFF_4M = 12 * 4 * 64**2 + 64 * (VOCAB + CTX * 4)  # d64/L4
COORD_RUN_FLOPS = 6 * N_EFF_4M * 32 * 2**22          # coord-ascent runs: 32 x 2^22 tokens, WSD decay in-schedule
FINAL_4M_FLOPS = 6 * N_EFF_4M * 40 * 2**22           # ladder 4M rung: 32 TPP stable + 25% decay tail
OURS_FINAL_4M = {"prenorm": 1.32693, "postnorm": 1.32632}


def random_search(arm):
    """Our rerun of Lourie et al.'s 4M random search: (flops, bpc) per draw; diverged runs have bpc = nan."""
    runs = json.load(open(RESULTS / "final_decayed_k8.json"))[arm]
    return [(r["flops"], r["bpc"] if r["bpc"] is not None else float("nan")) for r in runs]


def coord_runs(arm):
    """Unique coordinate-ascent runs in execution order: list of (stage, hp, bpc); repeated incumbents dropped."""
    res = json.load(open(RESULTS / f"hd32n_coord_{arm}.json"))
    best = dict(res["defaults"])
    seen, out = set(), []
    for st in res["stages"]:
        a = st["arms"][arm]
        for s in a["scored"]:
            hp = {**best, st["coord"]: s["val"]}
            key = tuple(sorted(hp.items()))
            if key not in seen:
                seen.add(key)
                out.append((st["coord"], hp, s["bpc"]))
        best[st["coord"]] = a["best_val"]
    return out


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name)
    print("saved", OUT / name)


def finite(x):
    return x is not None and np.isfinite(x)
