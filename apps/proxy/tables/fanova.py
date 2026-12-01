"""fANOVA on the RSSL 4M random search (our rerun): random-forest surrogate of log final BPC, main-effect share of
each hyperparameter, and the largest pairwise terms (hp_importance.py, figures/fanova_pairs.py)."""
from tablelib import ARMS, table  # first: puts apps/proxy and apps/proxy/figures on sys.path

from fanova_pairs import decompose
from hp_importance import CLIP, importance, surrogate
from search_features import NAMES, load as features

me, pairs, oob = {}, {}, {}
for a in ARMS:
    X, y = features(a)
    oob[a], me[a], _ = importance(X, y)
    pairs[a] = decompose(surrogate(X, y), X)
print(f"Divergent / blown-up runs clipped to {CLIP} BPC before taking logs.\n")
table(["hyperparameter"] + [f"{a} main effect" for a in ARMS],
      [[n] + [f"{100 * me[a][j]:.1f}%" for a in ARMS] for j, n in enumerate(NAMES)]
      + [["sum of main effects"] + [f"{100 * me[a].sum():.0f}%" for a in ARMS],
         ["surrogate OOB R²"] + [f"{oob[a]:.2f}" for a in ARMS]])
rows = []
for a in ARMS:
    M = pairs[a]
    off = sorted(((M[i, j], NAMES[i], NAMES[j]) for i in range(len(M)) for j in range(i)), reverse=True)
    rows.append([a, f"{100 * sum(v for v, *_ in off):.0f}%", ", ".join(f"{x} × {y} {100 * v:.1f}%" for v, x, y in off[:4])])
table(["arm", "all pairwise terms", "largest pairs"], rows)
