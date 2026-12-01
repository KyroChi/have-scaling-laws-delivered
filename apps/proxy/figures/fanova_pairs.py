"""Pairwise fANOVA on our 4M rerun of the RSSL random search, and a test of removing the top interaction.

Second-order functional ANOVA on the random-forest surrogate of hp_importance.py. On a product grid of per-feature
quantiles (equal mass, valid because their sampler draws hyperparameters independently), the pairwise term is the
doubly-centred 2-D partial dependence, f_ij = PD_ij - row mean - column mean + grand mean, and its share is
mean(f_ij^2) / Var(surrogate under the product of the marginals). Diagonal = main effects (variance of the 1-D
partial dependence). Shares are grid estimates, so the total can land a few points off 100%.

Coordinate test: for a learning-rate pair (lr, x), read the valley lr*(x) off the 2-D partial dependence, fit
log10 lr* = a + s * x, refit the surrogate with u = log10 lr - s * x in place of log10 lr, and recompute the matrix.
u is not independent of x under their sampler (its range shifts with x), so the transformed shares are approximate.
"""
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import ARMS, INK, MUTED, PLASMA80, save
from search_features import load  # puts apps/proxy on sys.path
from hp_importance import product_variance, surrogate  # noqa: E402

G, NBG = 12, 200
TITLE = {"prenorm": "Pre-norm", "postnorm": "Post-norm"}
SHORT = ["LR", "batch", "β1", "β2", "wd", "RoPE θ", "warmup", "depth", "head_dim"]


def grid(x, g=G):
    return np.quantile(x, np.linspace(0.02, 0.98, g))


def pd(rf, bg, cols, values):
    """Partial dependence of rf on columns `cols` over the product of `values` (list of 1-D arrays), averaged over bg."""
    mesh = np.stack(np.meshgrid(*values, indexing="ij"), -1).reshape(-1, len(cols))
    Xq = np.repeat(bg[None], len(mesh), 0)
    Xq[:, :, cols] = mesh[:, None, :]
    return rf.predict(Xq.reshape(-1, bg.shape[1])).reshape(len(mesh), len(bg)).mean(1).reshape([len(v) for v in values])


def decompose(rf, X):
    bg = X[np.random.default_rng(0).choice(len(X), min(NBG, len(X)), replace=False)]
    total = product_variance(rf, X)
    gr = [grid(X[:, j]) for j in range(X.shape[1])]
    M = np.zeros((X.shape[1],) * 2)
    for j in range(X.shape[1]):
        M[j, j] = np.var(pd(rf, bg, [j], [gr[j]])) / total
    for i in range(X.shape[1]):
        for j in range(i):
            P = pd(rf, bg, [i, j], [gr[i], gr[j]])
            f = P - P.mean(1, keepdims=True) - P.mean(0, keepdims=True) + P.mean()
            M[i, j] = M[j, i] = np.mean(f**2) / total
    return M


def valley_slope(rf, X, k):
    """Slope s of the lr valley, log10 lr*(x_k) = a + s x_k, from the 2-D partial dependence over (lr, x_k)."""
    bg = X[np.random.default_rng(0).choice(len(X), min(NBG, len(X)), replace=False)]
    lr = np.linspace(*np.quantile(X[:, 0], [0.02, 0.98]), 40)
    xk = np.unique(X[:, k]) if len(np.unique(X[:, k])) <= 10 else grid(X[:, k], 10)
    P = pd(rf, bg, [0, k], [lr, xk])
    lr_star = lr[P.argmin(0)]
    s, a = np.polyfit(xk, lr_star, 1)
    return s, xk, lr_star


def report(arm, label, M, oob):
    off = M[np.tril_indices(len(M), -1)].sum()
    print(f"== {arm} / {label}: OOB R^2 {oob:.2f}; main {np.trace(M):.0%}, pairwise {off:.0%}, "
          f"higher-order/remainder {1 - np.trace(M) - off:.0%}")
    pairs = sorted(((M[i, j], SHORT[i], SHORT[j]) for i in range(len(M)) for j in range(i)), reverse=True)
    print("   top pairs: " + ", ".join(f"{a}×{b} {v:.1%}" for v, a, b in pairs[:6]))



if __name__ == "__main__":
    mats = {}
    for arm in ARMS:
        X, y = load(arm)
        rf = surrogate(X, y)
        M = decompose(rf, X)
        mats[arm] = (M, rf.oob_score_)
        report(arm, "original coords", M, rf.oob_score_)
        for k in (1, 7):  # batch, depth
            s, xk, lr_star = valley_slope(rf, X, k)
            Xt = X.copy()
            Xt[:, 0] = X[:, 0] - s * X[:, k]
            rft = surrogate(Xt, y)
            Mt = decompose(rft, Xt)
            print(f"   valley along {SHORT[k]}: log10 lr* slope {s:+.3f} per unit "
                  f"({'log2 B' if k == 1 else 'sqrt depth'}); lr* = {np.round(10**lr_star, 5).tolist()}")
            print(f"   after u = log10 lr - ({s:+.3f})·{SHORT[k]}: LR×{SHORT[k]} {M[0, k]:.1%} -> {Mt[0, k]:.1%}; "
                  f"all pairwise {M[np.tril_indices(9, -1)].sum():.0%} -> {Mt[np.tril_indices(9, -1)].sum():.0%}; "
                  f"OOB R^2 {rft.oob_score_:.2f}")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), dpi=200)
    for ax, arm in zip(axes, ARMS):
        M, oob = mats[arm]
        show = np.where(np.tril(np.ones_like(M)) > 0, M, np.nan) * 100
        im = ax.imshow(show, cmap=PLASMA80.reversed(), vmin=0, vmax=max(10, np.nanmax(np.tril(M, -1)) * 100))
        for i in range(9):
            for j in range(i + 1):
                v = show[i, j]
                ax.text(j, i, f"{v:.0f}" if v >= 9.5 else f"{v:.1f}", ha="center", va="center", fontsize=7,
                        color="white" if v > 0.45 * im.get_clim()[1] else INK, fontweight="bold" if i == j else None)
        ax.set_xticks(range(9), SHORT, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(9), SHORT, fontsize=8)
        ax.spines[:].set_visible(False)
        off = np.nansum(np.tril(M, -1))
        ax.set_title(f"{TITLE[arm]}: diagonal = main effects {np.trace(M):.0%}, off-diagonal = pairs {off:.0%}\n"
                     f"(surrogate OOB R² {oob:.2f}; grid estimates, sum within a few % of 100)", fontsize=9, color=INK)
    fig.colorbar(im, ax=axes, shrink=0.7, label="share of surrogate variance (%, colour capped)")
    fig.suptitle("Second-order fANOVA of the RSSL 4M search space (our rerun)", fontsize=11, color=MUTED)
    save(fig, "fanova_pairs.png")
