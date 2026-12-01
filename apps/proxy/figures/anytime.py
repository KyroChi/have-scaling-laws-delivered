"""Best BPC found so far vs cumulative 4M tuning compute: RSSL random search (our rerun, resampled in random
order) vs PTZS coordinate ascent, followed by the final 4M model at the random search's per-draw budget."""
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (ARMS, COLOR, COORD_RUN_FLOPS, FINAL_4M_FLOPS, MUTED, OURS_C, OURS_FINAL_4M, RSSL_C, RSSL_LS,
                    coord_runs, random_search, save)

PERMS, WINDOW = 4000, 0.010
rng = np.random.default_rng(0)
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=200, sharey=True)
for ax, arm in zip(axes, ARMS):
    rs = random_search(arm)
    c = np.array([f for f, _ in rs])
    y = np.array([b if np.isfinite(b) else np.inf for _, b in rs])
    best = y.min()
    grid = np.logspace(np.log10(c.min()), np.log10(c.sum()), 400)
    curves = np.full((PERMS, grid.size), np.nan)
    hit = []
    for p in range(PERMS):
        o = rng.permutation(len(y))
        cum, run = np.cumsum(c[o]), np.minimum.accumulate(y[o])
        i = np.searchsorted(cum, grid, side="right") - 1
        curves[p] = np.where(i >= 0, run[np.clip(i, 0, None)], np.nan)
        k = np.argmax(run <= best + WINDOW)
        hit.append(cum[k])
    curves[~np.isfinite(curves)] = np.nan
    lo, med, hi = (np.nanpercentile(curves, q, axis=0) for q in (10, 50, 90))
    ax.fill_between(grid, lo, hi, color=RSSL_C, alpha=0.15, lw=0, label="random search: 10–90% over orderings")
    ax.plot(grid, med, color=RSSL_C, lw=1.8, ls=RSSL_LS, label="random search: median best-so-far")

    cr = coord_runs(arm)
    cum = COORD_RUN_FLOPS * np.arange(1, len(cr) + 1)
    run = np.minimum.accumulate([b if np.isfinite(b) else np.inf for _, _, b in cr])
    ax.step(cum, run, where="post", color=OURS_C, lw=1.6, alpha=0.55,
            label=f"coordinate ascent ({len(cr)} runs, selection BPC at 32 TPP)")
    total = cum[-1] + FINAL_4M_FLOPS
    ax.scatter(total, OURS_FINAL_4M[arm], marker="*", s=220, color=OURS_C, edgecolor="white", lw=0.8, zorder=4,
               label=f"PTZS: final 4M at 40 TPP, {OURS_FINAL_4M[arm]:.4f}")
    ax.axhline(best, color=MUTED, lw=0.9, ls=":")
    ax.axhline(best + WINDOW, color=MUTED, lw=0.9, ls=(0, (4, 3)))
    ax.text(grid[-1], best + WINDOW, f"search best + 10 mBPC ({best + WINDOW:.4f})", ha="right", va="bottom",
            fontsize=7.5, color=MUTED)
    ax.text(grid[-1], best, f"search best ({best:.4f}, all {len(y)} draws)", ha="right", va="top", fontsize=7.5,
            color=MUTED)
    ax.set_xscale("log")
    ax.set_xlim(2e16, grid[-1] * 1.1)
    ax.set_ylim(1.30, 1.70)
    ax.set_title({"prenorm": "Pre-norm", "postnorm": "Post-norm"}[arm], fontsize=11, color=COLOR[arm], fontweight="bold")
    ax.set_xlabel("cumulative 4M training compute (FLOPs, 6·N_eff·D per run)")
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    hit = np.array(hit)
    print(f"{arm}: ours total {total:.3e} -> {OURS_FINAL_4M[arm]:.4f}; random search reaches best+10 mBPC at "
          f"median {np.median(hit):.3e} ({np.median(hit) / total:.1f}x ours), p90 {np.percentile(hit, 90):.3e}; "
          f"median best-so-far at our compute {np.interp(total, grid, med):.4f}")
axes[0].set_ylabel("best validation BPC so far")
fig.tight_layout()
save(fig, "anytime_4m.png")
