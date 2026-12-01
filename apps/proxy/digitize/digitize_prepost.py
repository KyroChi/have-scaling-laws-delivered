"""Digitize RSSL (Lourie et al. 2026, arXiv 2608.11859v2) Fig 20 "Validating the Scaling Law".

Parity plot per architecture: x = predicted BPC, y = actual BPC (both linear).
Markers: x = free-epsilon law, o = joint (shared-epsilon) law. Blue #648fff = fit (train)
scales, orange #ffb000 = validation (held-out) scale.

    python digitize_prepost.py validating-the-scaling-law.svg
    python digitize_prepost.py --fig21 prenorm-vs-postnorm-compute-optimal-scaling.svg   # results/lourie_fig15*.json
"""

import re
import sys
from collections import defaultdict

MAT = re.compile(r'transform="matrix\(([^)]*)\)"')


def elements(svg: str):
    body = svg[svg.find("</defs>") :]
    for m in re.finditer(r"<(path|use)\b([^>]*)>", body):
        a = m.group(2)
        mt = MAT.search(a)
        mat = [float(v) for v in mt.group(1).split(",")] if mt else None
        attrs = dict(re.findall(r'([\w-]+)="([^"]*)"', a))
        yield m.group(1), mat, attrs


def markers(svg: str):
    """Filled marker glyphs: one record per (shape, colour, opacity, tx, ty)."""
    out = []
    for tag, mat, at in elements(svg):
        if tag != "path" or mat is None or at.get("fill", "none") == "none":
            continue
        d = at.get("d", "")
        if mat[:4] != [1, 0, 0, -1]:
            continue
        if re.match(r"M-(1\.936492|3)-(1\.936492|3) ", d):
            shape = "x"
        elif re.match(r"M0-(1\.936492|3)C", d):
            shape = "o"
        else:
            continue
        out.append((shape, at["fill"], at.get("fill-opacity", "1"), mat[4], mat[5]))
    return out


def lines(svg: str, colour: str):
    """Straight 2-point paths with the given stroke; returns display coordinates."""
    res = []
    for tag, mat, at in elements(svg):
        if at.get("stroke") != colour:
            continue
        nums = [float(v) for v in re.findall(r"-?\d*\.?\d+(?:e-?\d+)?", at.get("d", ""))]
        if len(nums) != 4:
            continue
        x0, y0, x1, y1 = nums
        a, b, c, dd, e, f = mat if mat else (1, 0, 0, 1, 0, 0)
        res.append((a * x0 + c * y0 + e, b * x0 + dd * y0 + f, a * x1 + c * y1 + e, b * x1 + dd * y1 + f))
    return res


def main_fig20(path: str) -> None:
    svg = open(path).read()
    H = float(re.search(r'viewBox="0 0 [\d.]+ ([\d.]+)"', svg).group(1))
    clips = re.findall(r'<clipPath id="clip_0">\s*<path transform="matrix\(1,0,0,-1,0,[\d.]+\)" d="M([\d.]+) ([\d.]+)H([\d.]+)V([\d.]+)', svg)
    print("H", H, "axes0 clip", clips)
    grid = lines(svg, "#b0b0b0")
    print("gridlines (display coords):")
    for g in sorted(grid):
        print("  ", [round(v, 3) for v in g])
    diag = lines(svg, "#696969")
    print("diagonal-ish (#696969):", diag)
    mk = markers(svg)
    groups = defaultdict(list)
    for s, c, o, x, y in mk:
        groups[(s, c, o)].append((x, y))
    for k, v in groups.items():
        print(k, len(v), [(round(x, 2), round(y, 2)) for x, y in v])


def calibrate_fig20(svg: str):
    """Linear axes. Gridlines are in the y-flipped frame matrix(1,0,0,-1,0,H): raw y = H - display y."""
    H = float(re.search(r'viewBox="0 0 [\d.]+ ([\d.]+)"', svg).group(1))
    xs = sorted({round(float(v), 5) for v in re.findall(r'stroke="#b0b0b0" d="M([\d.]+) [\d.]+V', svg)})
    ys = sorted({round(float(v), 5) for v in re.findall(r'stroke="#b0b0b0" d="M[\d.]+ ([\d.]+)H', svg)})
    # tick labels (glyph paths, read off the render): x 0.8,1.0,1.2,1.4 per panel; y 0.8..1.4 step 0.1
    left, right = xs[:4], xs[4:]
    xv = [0.8, 1.0, 1.2, 1.4]
    yv = [0.8 + 0.1 * i for i in range(len(ys))]
    def fit(px, val):
        n = len(px); mx = sum(px) / n; mv = sum(val) / n
        k = sum((p - mx) * (v - mv) for p, v in zip(px, val)) / sum((p - mx) ** 2 for p in px)
        resid = max(abs(mv + k * (p - mx) - v) for p, v in zip(px, val))
        return (lambda p: mv + k * (p - mx)), 1 / k, resid
    fxl, kxl, rxl = fit(left, xv)
    fxr, kxr, rxr = fit(right, xv)
    fy, ky, ry = fit(ys, yv)
    print(f"x px/BPC left {kxl:.4f} right {kxr:.4f}; y px/BPC {ky:.4f}; max tick resid {max(rxl, rxr, ry):.2e} BPC")
    return H, fxl, fxr, fy, left[0], right[0]


def report_fig20(path: str) -> dict:
    svg = open(path).read()
    H, fxl, fxr, fy, x0l, x0r = calibrate_fig20(svg)
    # diagonal check: endpoints should map to y = x
    for d in re.findall(r'stroke="#696969" d="M([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+)"', svg)[::2]:
        x0, y0, x1, y1 = map(float, d)
        fx = fxl if x0 < 270 else fxr
        print(f"diagonal: ({fx(x0):.4f},{fy(y0):.4f}) -> ({fx(x1):.4f},{fy(y1):.4f})")
    res = {}
    for shape, col, _, tx, ty in markers(svg):
        arch = "pre" if tx < 270 else "post"
        fx = fxl if arch == "pre" else fxr
        fit = {"x": "free", "o": "joint"}[shape]
        split = {"#648fff": "train", "#ffb000": "val"}[col]
        res.setdefault((arch, fit, split), []).append((fx(tx), fy(H - ty)))
    for key in sorted(res):
        pts = sorted(res[key], key=lambda p: p[1])
        res[key] = pts
        print(key)
        for p, a in pts:
            print(f"   pred {p:.4f}  actual {a:.4f}  err(pred-act) {1000 * (p - a):+.1f} mBPC")
        if key[2] == "val":
            mse = sum((p - a) ** 2 for p, a in pts) / len(pts)
            print(f"   MSE over {len(pts)} val points: {mse:.3e}")
        else:
            mse = sum((p - a) ** 2 for p, a in pts) / len(pts)
            print(f"   MSE over {len(pts)} train points: {mse:.3e}")
    return res


def report_fig21(path: str) -> None:
    """Log-log compute-optimal figure; y gridline 10^0 + minor ticks 0.9/0.8/0.7 in flipped frame."""
    import math
    svg = open(path).read()
    H = float(re.search(r'viewBox="0 0 [\d.]+ ([\d.]+)"', svg).group(1))
    xg = sorted({round(float(v), 5) for v in re.findall(r'stroke="#b0b0b0" d="M([\d.]+) [\d.]+V', svg)})
    y1 = float(re.search(r'stroke="#b0b0b0" d="M[\d.]+ ([\d.]+)H', svg).group(1))
    minors = sorted({float(v) for v in re.findall(r'd="M[\d.]+ ([\d.]+)H[\d.]+"', svg)} - {y1})
    minors = [m for m in minors if 60 < m < y1]
    ks = [(y1 - m) / -math.log10(v) for m, v in zip(sorted(minors, reverse=True), [0.9, 0.8, 0.7])]
    ky = sum(ks) / len(ks)
    print("y px/decade from minors:", [round(k, 2) for k in ks])
    def fy(raw):
        return 10 ** ((raw - y1) / ky)
    by = {}
    for shape, col, _, tx, ty in markers(svg):
        panel = "left" if tx < (xg[2] + xg[3]) / 2 - 30 else "right"
        xl = xg[:3] if panel == "left" else xg[3:]
        kx = (xl[2] - xl[0]) / 4
        C = 10 ** (16 + (tx - xl[0]) / kx)
        by.setdefault((panel, col, shape), []).append((C, fy(H - ty)))
    for key in sorted(by):
        pts = sorted(by[key])
        print(key, len(pts))
        groups = []
        for C, L in pts:
            if groups and math.log10(C) - math.log10(groups[-1][-1][0]) < 0.4:
                groups[-1].append((C, L))
            else:
                groups.append([(C, L)])
        for g in groups:
            print("   " + "  ".join(f"{C:.2e}:{L:.4f}" for C, L in g))


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--fig21":
        report_fig21(args[1] if len(args) > 1 else "prenorm-vs-postnorm-compute-optimal-scaling.svg")
    elif args and args[0] == "--raw":
        main_fig20(args[1])
    else:
        report_fig20(args[0] if args else "validating-the-scaling-law.svg")
