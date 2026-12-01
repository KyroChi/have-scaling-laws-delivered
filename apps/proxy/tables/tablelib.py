"""Shared loaders and the floored law for the table scripts. Inputs come from apps/proxy/results/ (override with
PROXY_RESULTS)."""
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

HERE = Path(__file__).resolve().parent
PROXY = HERE.parent
RESULTS = Path(os.environ.get("PROXY_RESULTS", PROXY / "results"))
sys.path.insert(0, str(PROXY))
sys.path.insert(0, str(PROXY / "figures"))

VOCAB, CTX = 50536, 1024
ARMS = ("prenorm", "postnorm")
SHORT = {"prenorm": "pre", "postnorm": "post"}
FINAL_TPP = 40      # 32 TPP stable + 25% WSD decay tail
SEARCH_TPP = 68     # RSSL per config: 32 TPP main + 8 decay branches of +25% each (0.25 * 4 * (1 + ... + 8) = 36)
COORD_TPP = 32      # PTZS coordinate-ascent runs: full WSD schedule to 32 TPP


def load(name):
    return json.load(open(RESULTS / name))


def n_eff(d, L):
    return 12 * L * d**2 + d * (VOCAB + CTX * L)


def law(logc, eps, loga, alpha):
    return eps + np.exp(loga - alpha * logc)


def fit(c, y):
    p, _ = curve_fit(law, np.log(c), y, p0=(0.5, 10.0, 0.13), bounds=([0, -50, 0], [min(y), 100, 1]), maxfev=200000)
    return p


def nominal_c(k, tpp=FINAL_TPP):
    return 6 * 2.0**k * tpp * 2.0**k


def actual_c(d, L, k, tpp=FINAL_TPP):
    return 6 * n_eff(d, L) * tpp * 2.0**k


def table(header, rows):
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for r in rows:
        print("| " + " | ".join(str(x) for x in r) + " |")
    print()
