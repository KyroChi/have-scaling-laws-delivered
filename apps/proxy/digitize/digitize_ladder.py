"""Digitize RSSL main-study (ladder) parity plots: Fig 2 (comparing-best-practices.svg) and
Fig 3 (the-importance-of-hyperparameter-tuning.svg), arXiv 2608.11859v2.

Each panel: x = predicted BPC, y = actual BPC (linear), y=x diagonal. Colours: blue #648fff
train (4M-34M), orange #ffb000 val (67M-134M), magenta #dc267f test (268M); 6 budgets/scale.
Gridlines and diagonal live in the y-flipped frame matrix(1,0,0,-1,0,H); markers are
origin-centred glyphs at display (tx, ty), so raw y = H - ty.
Y is calibrated from gridlines + tick labels read off the render; X is calibrated from the y=x
diagonal (no x labels needed) and cross-checked against the x gridlines.
Usage: python digitize_ladder.py <dir with the two SVGs>
"""

import re
import sys
from pathlib import Path

SPLIT = {"#648fff": "train", "#ffb000": "val", "#dc267f": "test"}
FIGS = {
    "comparing-best-practices.svg": (
        ["Best Run", "+ Best Configuration", "+ Learning Rate Decay", "+ Tied Exponents"],
        0.8,
        0.2,
    ),
    "the-importance-of-hyperparameter-tuning.svg": (
        ["4 configs", "16 configs", "64 configs", "256 configs"],
        None,
        None,
    ),
}


def parse(path):
    svg = open(path).read()
    H = float(re.search(r'viewBox="0 0 [\d.]+ ([\d.]+)"', svg).group(1))
    boxes = [
        tuple(map(float, b))
        for b in re.findall(
            r'transform="matrix\(1,0,0,-1,0,[\d.]+\)" d="M([\d.]+) ([\d.]+)H([\d.]+)V([\d.]+)H[\d.]+Z" fill="#ffffff"', svg
        )
    ][1:]
    xg = [float(v) for v in re.findall(r'stroke="#b0b0b0" d="M([\d.]+) [\d.]+V', svg)]
    yg = sorted({float(v) for v in re.findall(r'stroke="#b0b0b0" d="M[\d.]+ ([\d.]+)H', svg)})
    diag = [tuple(map(float, d)) for d in re.findall(r'stroke="#696969" d="M([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+)"', svg)]
    mk = []
    for a in re.findall(r"<path ([^>]*)>", svg):
        m = re.search(r"matrix\(1,0,0,-1,([\d.-]+),([\d.-]+)\)", a)
        f = re.search(r'fill="(#[0-9a-f]{6})"', a)
        if m and f and f.group(1) in SPLIT and re.search(r' d="M0-3C', a):
            mk.append((SPLIT[f.group(1)], float(m.group(1)), H - float(m.group(2))))
    return H, boxes, xg, yg, diag, mk


def run(path, names, y0, dy):
    H, boxes, xg, yg, diag, mk = parse(path)
    if y0 is None:
        # infer tick values: y gridlines are evenly spaced; first label read off the render
        y0, dy = 0.8, 0.2
    yv = [y0 + dy * i for i in range(len(yg))]
    k = (yg[-1] - yg[0]) / (yv[-1] - yv[0])
    resid = max(abs(y0 + (g - yg[0]) / k - v) for g, v in zip(yg, yv))
    fy = lambda raw: y0 + (raw - yg[0]) / k
    print(f"\n### {path}: y {k:.4f} px/BPC, tick resid {resid:.1e}")
    out = {}
    for p, (bx0, _, bx1, _) in enumerate(boxes):
        dg = [d for d in diag if bx0 - 1 < d[0] < bx1][0]
        v0, v1 = fy(dg[1]), fy(dg[3])
        fx = lambda px, dg=dg, v0=v0, v1=v1: v0 + (px - dg[0]) * (v1 - v0) / (dg[2] - dg[0])
        xt = [round(fx(g), 4) for g in xg if bx0 < g < bx1]
        print(f"-- panel {p} ({names[p]}): diag {v0:.4f}->{v1:.4f}; x gridlines map to {xt}")
        pts = {}
        for s, tx, ry in mk:
            if bx0 - 5 < tx < bx1 + 5:
                pts.setdefault(s, []).append((fx(tx), fy(ry)))
        for s in ("train", "val", "test"):
            ps = sorted(set((round(a, 5), round(b, 5)) for a, b in pts.get(s, [])), key=lambda q: q[1])
            mse = sum((a - b) ** 2 for a, b in ps) / len(ps)
            print(f"   {s}: n={len(ps)} MSE {mse:.3e}")
            if s == "train":
                # full-budget point per scale = lowest actual in each cluster of 6 (sorted by actual)
                srt = sorted(ps, key=lambda q: -q[1])
                for i in range(0, len(srt), 6):
                    g = srt[i : i + 6]
                    print("      cluster actual " + " ".join(f"{b:.4f}" for _, b in g))
            else:
                for a, b in ps:
                    print(f"      pred {a:.4f} actual {b:.4f} err {1000 * (a - b):+.1f} mBPC")
        out[names[p]] = pts
    return out


if __name__ == "__main__":
    svg_dir = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    for f, (names, y0, dy) in FIGS.items():
        run(svg_dir / f, names, y0, dy)
