# Proxy-tuning on Lingua

Code and results for "Have Scaling Laws Delivered?", a response to Lourie et al. 2026, "Small-Scale Experiments: Are
We There Yet?" (arXiv 2608.11859), referred to as RSSL.

RSSL fits scaling laws by random search over 9 hyperparameters at every scale. PTZS (proxy-tune, zero-shot) tunes
once at 4M with μP + CompleteP by coordinate ascent over batch size, learning rate, init std and weight decay
(31 runs per arm), then runs each larger model once with the transferred hyperparameters: 34M, 134M, and a held-out
268M. Both are run for pre-norm and post-norm Llama-style models on FineWeb-Edu with the p50k tokenizer, scored in
validation bits per character (BPC).

## Experiments

| Stage | Driver | What it runs | Output under `runs/` | Est. GPU-h |
|---|---|---|---|---|
| `data` | `prepare_data.sh` | Tokenizer and the two FineWeb-Edu splits | `data/` | CPU |
| `hd32n` | `drive_hd32n_arm.sh <arm>` | PTZS ladder: 4M coordinate ascent (batch → lr → std → wd, 31 runs), then constant-LR 4M/34M/134M runs with 8 checkpoints each, evals, and WSD decay branches off the 6 largest | `hd32n/coord/<arm>/coord_results.json`, `hd32n/ckpt/<arm>/decay_results.json` | ~32 |
| `268m` | `drive_268m.sh` | Held-out 268M rung, zero-shot from both arms' 4M tunes; final decay branch only | `hd32n/ckpt268/decay_results.json` | ~45 |
| `seeds` | `drive_seeds.sh <arm>` | Seed noise: 4M coordinate ascent on the d80/L2 config, then the tuned config with model seeds 10–19 | `seed_noise/hd80/<arm>/seed_results.json` | ~1 plus the 4M ascent |
| `paper4m` | `drive_paper4m.sh` | Our rerun of the RSSL random search at 4M: 128 pre-norm + 511 post-norm sampled configs, a constant-LR main run plus 8 decay branches each (~5,300 single-GPU jobs), then `collect_paper4m.py` | `paper4m/final_decayed_k8.json`, `rows.json`, `search_configs.json` | ~195 |
| `analysis` | `hp_importance.py` | fANOVA main effects on the RSSL rerun | stdout | CPU |

The ladder (`ladder.py`, `hd32n`) is d64/L4 → d256/L16 → d512/L32 → d640/L40 (head_dim 32 → 64 → 128 → 128, aspect
ratio 16), trained to 32 × 2^k tokens at the nominal sizes 2^22, 2^25, 2^27, 2^28, plus a 25% decay tail.

## Setup

```bash
cd have-scaling-laws-delivered                 # repo root; every command below runs from here
uv venv --python 3.11.10 .venv && source .venv/bin/activate
uv pip install -r apps/proxy/requirements-lock.txt
ln -s /path/to/big/disk runs                   # data, checkpoints and logs go under runs/
```

The lock pins torch 2.13.0 for CUDA 13.0, Python 3.11.10 and xformers 0.0.35. The runs used H100 80GB GPUs. On a
different CUDA version, install the matching torch build and keep the remaining pins. To only regenerate figures,
`numpy scipy matplotlib scikit-learn pyyaml` is enough.

Configs read `runs/data` and `tokenizers/` relative to the repo root. The drivers honor `PROXY_ROOT` in place of
`runs`, but the base YAMLs hardcode `runs/data`, so the symlink is simpler. wandb is off in every driver
(`WANDB_MODE=disabled`); results come from `metrics.validation.jsonl` in each run directory.

## Data

```bash
bash apps/proxy/prepare_data.sh
```

This downloads the p50k tokenizer and builds two splits:

- FineWeb-Edu 6bt: sample/10BT files 000–007, about 6.0B tokens. Every rung from 4M to 134M and the RSSL rerun
  train on it.
- 268M split: the 6bt chunk plus further deduplicated FineWeb-Edu, about 10.9B tokens. Only the 268M rung uses it.

Both are scored on the same 10,000-line validation file. The script header covers disk use and why the shuffle is
not bit-identical across machines.

## Running

```bash
bash apps/proxy/run_all.sh                     # every stage, in order
bash apps/proxy/run_all.sh hd32n 268m          # selected stages
```

A finished run leaves a `DONE` marker and is skipped on rerun, so an interrupted stage resumes. `268m` needs both
arms of `hd32n`. Total is about 280 GPU-hours, most of it the RSSL rerun. The estimates come from measured per-run
times on 8×H100 nodes.

Every driver passes `--gpus "${GPUS:-0}"`; `0` uses every GPU `nvidia-smi -L` lists. `coord_sweep.py`,
`seed_sweep.py`, `ckpt_eval.py` and `paper_protocol.py` run one single-GPU job per GPU. `ckpt_sweep.py` and
`decay_existing.py` launch each rung with `torch.distributed.run` at `min(reference dp, GPUs)`; the reference dp
(34M: 2, 134M: 6, 268M: 4) fixes the global batch, and with fewer GPUs gradient accumulation rises instead
(`ladder.refit`). Decay branches resume at the dp recorded in `ckpt_manifest.json`. On GPUs with less than 80 GB,
lower `MICRO_CAP` or the per-rung `micro_cap` in `ladder.py`; the global batch is unchanged.

`paper_protocol.py` claims jobs through `O_EXCL` lock files under `runs/paper4m`, so `drive_paper4m.sh` can run on
several nodes at once against shared storage. Some RSSL draws diverge by design (10 post-norm draws have no finite
decayed BPC in our rerun); `collect_paper4m.py` records them as missing.

## Figures and tables

`results/` holds the small derived files the figures and tables read:

| File | Contents | Produced by |
|---|---|---|
| `final_decayed_k8.json` | RSSL rerun: per draw, decayed BPC at 40 TPP and actual FLOPs | `collect_paper4m.py` |
| `rows.json` | RSSL rerun: per draw, depth, width, lr, batch, BPC | `collect_paper4m.py` |
| `search_configs.json` | RSSL rerun: per draw, the sampled hyperparameters | `collect_paper4m.py` |
| `hd32n_coord_{prenorm,postnorm}.json` | PTZS 4M coordinate ascent, every scored value per stage | `coord_sweep.py` |
| `seed_noise_hd80_{prenorm,postnorm}.json` | Seed-noise runs | `seed_sweep.py` |
| `lourie_fig15.json`, `lourie_fig15_points.json` | RSSL pre/post-norm BPC read from their figure | `digitize/digitize_prepost.py` |
| `rssl_ladder.json` | RSSL fixed-architecture pre-norm ladder, 4M–268M | `digitize/digitize_ladder.py` |
| `ptzs_ladder.json` | PTZS ladder: decayed BPC at each rung's full budget, 4M–268M | `decay_existing.py` (`decay_results.json`) |

The figure scripts also carry the PTZS ladder endpoints and digitized RSSL values as constants; the table scripts read
them from `results/`.

```bash
bash apps/proxy/figures/make_all.sh [out_dir]  # default apps/proxy/figures/out
python apps/proxy/figures/gap.py [out_dir]     # one figure
```

`PROXY_RESULTS` points the scripts at another results directory, for example `runs/paper4m` after a rerun.

| Figure in the post | Script | Output |
|---|---|---|
| Headline (laws, 4M search vs PTZS, total compute) | `headline_v3.py` | `headline_figure_v3.png` |
| Best-so-far vs compute at 4M | `anytime.py` | `anytime_4m.png` |
| Pre/post-norm gap per scale | `gap.py` | `prepost_gap.png` |
| PTZS vs RSSL laws, actual FLOPs, 268M held out | `laws_vs_lourie.py` | `laws_vs_lourie_actual.png` (also `_nominal`) |
| PTZS vs RSSL fixed-architecture ladder | `ladder_vs_rssl_ladder.py` | `ladder_vs_rssl_ladder.png` |
| RSSL laws over the nominal-FLOPs band | `nominal_flops_band.py` | `nominal_flops_band.png` |
| Actual FLOPs of the 4M random-search draws | `search_flops.py` | `random_search_flops.png` |
| RSSL vs PTZS pre/post-norm crossover | `crossover.py` | `rssl_crossover.png` |
| Seed noise vs top-10 spread | `seed_spread.py` | `seed_vs_top10.png` |
| fANOVA main effects | `fanova_bars.py` | `fanova_main_effects.png` |
| fANOVA pairwise terms | `fanova_pairs.py` | `fanova_pairs.png` |
| Coordinate-ascent stages | `coord_stages.py` | `coord_stages.png` |

`ladder_nominal_shift.py` draws an extra figure that is not in the post. `hp_importance_note.md` describes the fANOVA
analysis in more detail.

`tables/` prints every table in the post, and the numbers quoted in its text, as markdown:

```bash
bash apps/proxy/tables/make_all_tables.sh > tables.md
python apps/proxy/tables/laws.py                 # one table
```

| Table or numbers in the post | Script |
|---|---|
| RSSL vs PTZS: what each sweeps | `method_comparison.py` |
| Same or better models (BPC per scale, total compute, 220× / 200× / 240×); pre/post gap; rerun vs reported 4M | `model_quality.py` |
| 268M held-out prediction, RSSL ladder vs PTZS; error at 268M, nominal vs actual FLOPs | `heldout_268m.py` |
| RSSL fixed-architecture ladder search vs PTZS ladder compute (350× to build, 114× to verify) | `ladder_cost.py` |
| PTZS 268M errors (0.1 / 3.0 mBPC), fitted laws, pre/post crossovers | `laws.py` |
| Nominal vs min/max actual FLOPs per scale; exponent ranges | `nominal_flops.py` |
| Seed noise vs top-10 spread | `seed_noise.py` |
| Random-search draws for a 90% chance of landing within seed noise of the PTZS 4M optimum | `search_draws.py` |
| fANOVA main effects and pairwise terms | `fanova.py` |
| Coordinate-ascent stages | `coord_stages.py` |

## Released runs and checkpoints

The runs that the figures and tables read are in the dataset `krchickering/ptzs-runs`: one row per configuration of the
RSSL rerun, the PTZS coordinate ascent, the seed-noise runs and the ladder, with hyperparameters, shapes, final
decayed BPC and FLOPs, plus the coordinate-ascent stages. The final ladder weights, one per rung and arm, are in the
model repo `krchickering/ptzs-ladder` under `<arm>/<scale>/`. `export_hf.py` builds both from the
`runs/` tree and rebuilds `results/*.json` from the Parquet files to check them; its docstring has the commands.

```python
import json
import pandas as pd
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors.torch import load_file
from apps.main.transformer import LMTransformer, LMTransformerArgs

runs = pd.read_parquet(hf_hub_download("krchickering/ptzs-runs", "runs.parquet", repo_type="dataset"))
ladder = runs[runs.group == "ptzs_ladder"]
print(ladder.pivot(index="scale", columns="arm", values="final_decayed_bpc"))

d = snapshot_download("krchickering/ptzs-ladder", allow_patterns="prenorm/134M/*")
cfg = json.load(open(f"{d}/prenorm/134M/config.json"))
model = LMTransformer(LMTransformerArgs(**cfg["model"]))
model.load_state_dict(load_file(f"{d}/prenorm/134M/model.safetensors"))
```

## Digitizing RSSL

RSSL released neither data nor code. `digitize/` reads values from the SVG figures of arXiv 2608.11859v2, which store
exact marker positions. Fetch them first:

```bash
python apps/proxy/digitize/fetch_rssl_svgs.py [--source]   # -> apps/proxy/digitize/svgs/
```

The source tarball (`https://arxiv.org/src/2608.11859v2`) contains the figures only as PDFs, and converting those
locally gives SVGs the digitizers cannot parse. The script downloads the SVGs arXiv's HTML rendering of v2 serves
(`https://arxiv.org/html/2608.11859v2/<name>.svg`) and checks each against the SHA-256 of the file our numbers were
read from. `--source` also downloads the tarball and extracts the matching PDFs, with their hashes checked too.


- `digitize_prepost.py --fig21 apps/proxy/digitize/svgs/prenorm-vs-postnorm-compute-optimal-scaling.svg`: pre/post-norm
  BPC per scale and budget (`results/lourie_fig15*.json`).
- `digitize_ladder.py apps/proxy/digitize/svgs`: the fixed-architecture ladder (`results/rssl_ladder.json`), from
  `comparing-best-practices.svg` and `the-importance-of-hyperparameter-tuning.svg`.

Read-off error is about ±8 mBPC for the log-scale pre/post-norm figure
and under 0.1 mBPC for the linear ladder figure.

## Files

- Parameterization: `mup.py` (μP init and optimizer groups); CompleteP depth scaling, the μP attention scale and
  post-norm live in `lingua/transformer.py`; the linear WSD cooldown in `lingua/optim.py`
- Ladder and constants: `ladder.py`
- Base configs: `base_hd32_mup.yaml` (PTZS ladder), `base_depth_mup.yaml` (seed noise), `base_paper.yaml` (RSSL)
- PTZS pipeline: `coord_sweep.py` → `ckpt_sweep.py` → `ckpt_eval.py` → `decay_existing.py` (with `branch.py`,
  `branch_sweep.py`), `seed_sweep.py`
- RSSL rerun: `generate_configs.py`, `prep_paper4m.sh`, `paper_protocol.py`, `run_sweep.py`, `collect_paper4m.py`
- Hugging Face export: `export_hf.py`
- Data: `prepare_data.sh`, `prep_data_268m.py`, `setup/download_prepare_hf_data.py`, `setup/download_tokenizer.py`
