# Hyperparameter importance in the RSSL 4M search

Lourie et al. ("Small-Scale Experiments: Are We There Yet?") argue that small-scale experiments
need large per-scale random searches: 9 hyperparameters sampled jointly, ~128–512 configurations
per scale. A search like that already contains the data to ask which of those 9 hyperparameters
matter. The paper doesn't report per-hyperparameter importance; its Appendix C fits models of the
loss surface in the "asymptotic regime". This note runs the standard attribution on our rerun of
their protocol at 4M.

## Data

- **Runs:** our rerun of their pre- vs post-norm protocol at N_eff = 2²² (`drive_paper4m.sh`).
  128 pre-norm and 511 post-norm configs from their sampling distribution (App. B.2).
- **Target:** final validation BPC, WSD-decayed, at the largest budget (40 × 2²² tokens).
  Diverged runs (10 post-norm, NaN) and blown-up runs are clipped to 3.0 BPC; the fit is on log BPC.
- **Data:** `runs/paper4m/final_decayed_k8.json` and `runs/paper4m/configs/` (or the shipped
  `results/final_decayed_k8.json` and `results/search_configs.json`, which the figures use).

| Hyperparameter | Their sampling distribution | Feature used |
|---|---|---|
| Learning rate | log-uniform [1e-5, 1e-1] | log10 lr |
| Batch size | {64, …, 4096} sequences | log2 batch |
| β1 | logit-uniform [0.7, 0.999] | logit β1 |
| β2 | logit-uniform [0.9, 0.9999] | logit β2 |
| Weight decay | log-uniform [1e-4, 1] | log10 wd |
| RoPE θ | log-uniform [2¹⁰, 2²⁰] | log2 θ |
| Warmup fraction | log-uniform [1e-3, 1/8] | log10 warmup frac |
| Depth | round(U²), U ~ U(√2, √48) | √n_layers |
| Heads → head_dim | divisors of dim/8, weighted to more heads | log2 head_dim |

Width is solved from depth at fixed N_eff, so it isn't a free coordinate.

## Method

Functional ANOVA (Hutter et al., 2014) with a random-forest surrogate:

1. **Surrogate:** fit a random forest (1000 trees, min leaf 3) predicting log BPC from the 9
   features. Report its out-of-bag R².
2. **Main effect of hyperparameter j:** the variance of the surrogate's 1-D partial dependence on
   j, divided by the surrogate's variance under the product of the marginals (each hyperparameter
   resampled independently). fANOVA decomposes that measure. The variance on the sampled configs
   themselves is ~1/3 higher, because the finite sample has feature correlations up to |r| ≈ 0.3
   (depth and head_dim are coupled, and pre-norm has n = 128). An earlier version divided by that,
   which inflated the "interactions" remainder to 28–34%.
3. **Interactions:** pairwise terms are the doubly-centred 2-D partial dependence on a product
   grid (`figures/fanova_pairs.py`). Mains plus pairs reconstruct the surrogate under the product
   measure with R² 0.99 (pre) and 0.98 (post), so third-order terms are negligible; the
   LR × batch × depth term is 0.0% / 0.4%.
4. **Permutation importance** is reported as a cross-check. It counts interaction effects under
   every parameter involved, so it doesn't sum to anything meaningful.

Both the full set and the better half of configs (by BPC) are analysed. The better half is a crude
"reasonable region"; the median config is ~2.1 BPC against a best of 1.32, so it is not truly
near-optimal.

## Results

Main-effect share of the surrogate's variance:

| Hyperparameter | Pre-norm, all (128) | Post-norm, all (511) | Pre-norm, better half (64) | Post-norm, better half (256) |
|---|---|---|---|---|
| Learning rate | **71%** | **58%** | 9% | 10% |
| Batch size | **20%** | **15%** | 35% | 3% |
| Depth | 0.3% | **10%** | 0.1% | **72%** |
| β1 | 3.5% | 1.3% | **47%** | 1.5% |
| Warmup fraction | 1.2% | 0.3% | 1.3% | 0% |
| β2 | 0.1% | 0.6% | 0.5% | 0.1% |
| Weight decay | 0% | 0.1% | 0.6% | 1.1% |
| RoPE θ | 0.1% | 0% | 0.1% | 0.1% |
| head_dim | 0.1% | 0% | 0.4% | 0.2% |
| *Sum of main effects* | *96%* | *86%* | *94%* | *88%* |
| *Pairwise interactions* | *3%* | *13%* | — | — |
| *Surrogate OOB R²* | *0.75* | *0.79* | *0.31* | *0.54* |

Permutation importance gives the same ordering.

Partial-dependence directions (from the same surrogates):

- **Batch:** smallest is best (64) in every cut, at a fixed token budget.
- **β1:** best around 0.76–0.88, below the sampler's median of ~0.98.
- **Depth, post-norm:** shallow models (2–3 layers) are best; deep post-norm models fail.

## Takeaways

1. **Two hyperparameters carry most of the signal: learning rate and batch size.** Together they
   are 73–91% of the variance on the full sets. Depth matters only for post-norm, where deep models
   fail to train.
2. **Five of their nine searched dimensions are close to irrelevant at this scale:** β2, weight
   decay, RoPE θ, warmup fraction and head_dim. Together they're under ~3% in every cut. A joint
   random search spends most of its samples varying parameters that don't move the loss, which is
   part of why it needs hundreds of configs per scale.
3. **β1 matters modestly,** and in the direction of convention: the good region is around
   0.8–0.9, not the sampler's high-β1 bulk.
4. **This supports a staged, low-dimensional tune.** Our protocol tunes batch → LR → init std →
   weight decay at the base and fixes β1 = 0.9, β2 = 0.95, warmup 10% and RoPE θ = 10⁴. The
   coordinates their own data says matter are the ones we tune; the ones we fix are the ones it
   says don't (β1 is fixed near its good region). Our flat weight-decay stages agree with the 0%
   weight-decay main effect here.
5. **Pre-norm is almost additive; post-norm's coupling is learning rate × batch.** Pairwise terms
   are 3% of pre-norm's variance (largest: β1 × LR 0.8%) and 13% of post-norm's, led by LR × batch
   (8.3%), then depth × batch (1.7%) and LR × depth (1.6%). In post-norm the LR valley moves with
   batch, lr* ≈ 1.3e-3 at B = 64 rising to ≈ 5e-3 at B = 4096 (about B^0.33); in pre-norm it
   doesn't move (lr* ≈ 4.6e-3 at every batch). Re-coordinatising with u = log10 lr − 0.098·log2 B
   halves the LR × batch term (8.3% → 3.9%; all pairs 13% → 8%). The rest is a nonlinear,
   divergence-boundary-shaped coupling that a linear shear can't remove. The better-half
   partial dependence for post-norm still prefers a low LR (~1.5e-4); read it as "survivable", not
   "optimal".

## Caveats

- **One scale only (4M), from our rerun's random draw, not the paper's own runs.** The paper
  argues importance shrinks with scale ("the effective number of hyperparameters decreases"), so the
  irrelevant set could grow at larger scales, not shrink.
- **The "better half" is not near-optimal,** and its surrogates are weak (R² 0.31 / 0.54). Read
  those columns as suggestive. A true near-optimal analysis needs many more good configs: pre-norm's
  top 10% is 13 configs.
- **Single seeds.** Seed noise (σ ≈ 1.8 mBPC per run at 4M) sits in the unexplained 21–25%.
- **Main effects are averages over the other hyperparameters' sampling distributions.** A
  parameter can look unimportant on average and still matter inside a narrow region (e.g. near the
  optimum). Pairwise terms (`figures/fanova_pairs.py`) show
  this for the full sets; the better-half cuts are too small to resolve them.

## Reproduce

```
python apps/proxy/hp_importance.py --configs runs/paper4m/configs \
    --results runs/paper4m/final_decayed_k8.json
```
