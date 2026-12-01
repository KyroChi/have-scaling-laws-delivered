"""Report overlapping text / legend / marker bounding boxes in a matplotlib figure."""
import itertools
import numpy as np
from matplotlib.text import Text
from matplotlib.legend import Legend
from matplotlib.collections import PathCollection

def check(fig, pad=1.0, markers=True):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    items = []
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        if isinstance(t.axes, type(None)) and t.figure is None:
            continue
        # skip legend texts (legend box handled as a unit)
        if any(t in L.get_texts() for L in fig.findobj(Legend)):
            continue
        bb = t.get_window_extent(r)
        ax = t.axes
        if ax is not None and (t in ax.xaxis.get_ticklabels(which="both") or t in ax.yaxis.get_ticklabels(which="both")):
            ab = ax.get_window_extent(r)
            cx, cy = (bb.x0 + bb.x1) / 2, (bb.y0 + bb.y1) / 2
            if t in ax.xaxis.get_ticklabels(which="both") and not (ab.x0 - 2 <= cx <= ab.x1 + 2):
                continue  # off-range tick label, not drawn
            if t in ax.yaxis.get_ticklabels(which="both") and not (ab.y0 - 2 <= cy <= ab.y1 + 2):
                continue
        items.append((f"text {t.get_text()[:40]!r}", bb))
    for L in fig.findobj(Legend):
        items.append((f"legend[{L.get_texts()[0].get_text()[:20]!r}...]", L.get_window_extent(r)))
    issues = []
    for (na, a), (nb, b) in itertools.combinations(items, 2):
        if a.x0 < b.x1 - pad and b.x0 < a.x1 - pad and a.y0 < b.y1 - pad and b.y0 < a.y1 - pad:
            issues.append(f"OVERLAP {na}  <->  {nb}")
    for n, b in items:
        if b.x0 < 0 or b.y0 < 0 or b.x1 > W or b.y1 > H:
            issues.append(f"OUTSIDE FIGURE {n}")
    if markers:
        for pc in fig.findobj(PathCollection):
            if pc.axes is None:
                continue
            offs = pc.get_offsets()
            if len(offs) == 0 or len(offs) > 40:   # skip dense clouds
                continue
            pts = pc.axes.transData.transform(offs)
            for n, b in items:
                if n.startswith("legend"):
                    hit = [(x, y) for x, y in pts if b.x0 <= x <= b.x1 and b.y0 <= y <= b.y1]
                else:
                    hit = [(x, y) for x, y in pts if b.x0 - 3 <= x <= b.x1 + 3 and b.y0 - 3 <= y <= b.y1 + 3]
                if hit:
                    issues.append(f"MARKER UNDER {n} ({len(hit)} pts)")
    return issues
