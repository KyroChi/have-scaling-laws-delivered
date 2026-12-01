"""Export the proxy-tuning run results (and optionally the final ladder checkpoints) for Hugging Face.

Reads the run directories the pipeline drivers write and produces:

- <out>/                  full export, every run: runs.parquet (main runs and decay branches), curves.parquet
                          (training and validation loss keyed by run_id, step, split), coord_stages.parquet, README.md
- <pruned-out>/           with --pruned-out, what the post's figures and tables read (FEEDS below): one row per
                          configuration of the RSSL rerun, PTZS coordinate ascent, seed-noise and ladder groups,
                          plus coord_stages.parquet and README.md. No branches, curves or seed-noise tuning sweep
- <ckpt-out>/<arm>/<scale>/{model.safetensors, config.json} + <ckpt-out>/README.md
                          with --ckpt-out: one model repo holding the 8 final ladder checkpoints, and
                          COLLECTION.md next to <ckpt-out> listing the two repos and the post

Only hyperparameter and shape fields are copied out of the run configs; paths, logging settings and
environment variables are dropped. Every input root is a CLI argument, and each flag can be repeated:

    python apps/proxy/export_hf.py --out export/ptzs-runs-full --pruned-out export/ptzs-runs \\
        --rssl runs/paper4m/runs \\
        --ptzs-coord runs/hd32n/coord/prenorm --ptzs-coord runs/hd32n/coord/postnorm \\
        --seed-coord runs/seed_noise/hd80/coord/prenorm --seed-coord runs/seed_noise/hd80/coord/postnorm \\
        --seeds runs/seed_noise/hd80/prenorm --seeds runs/seed_noise/hd80/postnorm \\
        --ladder runs/hd32n/ckpt/prenorm --ladder runs/hd32n/ckpt/postnorm --ladder runs/hd32n/ckpt268 \\
        --ckpt-out export/ptzs-ladder

    python apps/proxy/export_hf.py --verify export/ptzs-runs --results apps/proxy/results \\
        --forbid <term> [<term> ...] [--verify-ckpt export/ptzs-ladder]

--verify rebuilds the results/*.json inputs of the figures and tables from the Parquet files and compares them with
the released ones, checks the numbers quoted in the post, loads each exported model, and scans every exported string
(case-insensitive) for the --forbid terms, e.g. hostnames, user names or storage paths that must not ship.
"""

import argparse
import json
import math
import re
import statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import yaml

VOCAB, CTX = 50536, 1024
NOMINAL_N = {"4M": 2**22, "34M": 2**25, "134M": 2**27, "268M": 2**28}
ARMS = ("prenorm", "postnorm")
BLOG = "Have Scaling Laws Delivered?"
BLOG_URL = "https://kyrochi.github.io/blog/have-scaling-laws-delivered/"

MODEL_KEYS = ("dim", "n_layers", "n_heads", "n_kv_heads", "head_dim", "ffn_dim_multiplier", "multiple_of",
              "norm_eps", "rope_theta", "max_seqlen", "vocab_size", "prenorm", "weight_tying", "init_base_std",
              "init_std_factor", "mup_base_depth", "mup_base_head_dim", "sliding_window", "seed")
OPTIM_KEYS = ("lr", "weight_decay", "epsilon", "beta1", "beta2", "clip", "scheduler", "warmup", "lr_min_ratio",
              "decay_fraction", "mup_base_dim", "mup_base_std")


def n_eff(d, L):
    return 12 * L * d * d + d * (VOCAB + CTX * L)


def bpc_of(line):
    """True BPC from one metrics.validation.jsonl record (Lingua's nll_per_char is a log-likelihood, <= 0)."""
    vals = [m["nll_per_char"] for m in line.values() if isinstance(m, dict) and "nll_per_char" in m]
    if not vals:
        return None
    v = -(sum(vals) / len(vals)) / math.log(2)
    return v if math.isfinite(v) else None


def nll_tok_of(line):
    vals = [m["nll_per_token"] for m in line.values() if isinstance(m, dict) and "nll_per_token" in m]
    return -(sum(vals) / len(vals)) if vals else None


def jsonl(p):
    if not p.exists():
        return []
    out = []
    for s in p.read_text().splitlines():
        try:
            out.append(json.loads(s))
        except json.JSONDecodeError:
            pass
    return out


def hp_row(cfg):
    """Hyperparameter and shape fields of a Lingua run config; nothing else."""
    m, o, d, dist = cfg["model"], cfg["optim"], cfg["data"], cfg.get("distributed", {})
    dp = int(dist.get("dp_shard", 1) or 1) * int(dist.get("dp_replicate", 1) or 1)
    head_dim = m.get("head_dim") or m["dim"] // m["n_heads"]
    row = {f"model_{k}" if k == "seed" else k: m.get(k) for k in MODEL_KEYS}
    row.update({"head_dim": head_dim, "n_kv_heads": m.get("n_kv_heads") or m["n_heads"]})
    row.update({k: o.get(k) for k in OPTIM_KEYS})
    row["init_std"] = o.get("mup_base_std") if o.get("mup_base_dim") else m.get("init_base_std")
    batch = d["batch_size"] * cfg["grad_acc_steps"] * dp
    row.update({"micro_batch": d["batch_size"], "grad_acc": cfg["grad_acc_steps"], "dp": dp, "batch": batch,
                "seq_len": d["seq_len"], "steps": cfg["steps"], "data_seed": d.get("seed"), "train_seed": cfg.get("seed"),
                "data_source": ",".join(d["sources"]), "tokenizer": Path(d["tokenizer"]["path"]).stem})
    ne = n_eff(m["dim"], m["n_layers"])
    tokens = cfg["steps"] * batch * d["seq_len"]
    row.update({"n_eff": ne, "tokens": tokens, "tpp_actual": tokens / ne, "flops_actual": float(6 * ne * tokens)})
    return row


def read_run(dump, meta, extra_val=()):
    """(run row, curve rows) for one dump dir. extra_val: (step, metrics.validation record) pairs evaluated offline."""
    cfg = yaml.safe_load((dump / "config.yaml").read_text())
    row = {**meta, **hp_row(cfg)}
    if row.get("scale") in NOMINAL_N:
        row["n_nominal"] = NOMINAL_N[row["scale"]]
        row["tpp_nominal"] = row["tokens"] / row["n_nominal"]
    tok_step = row["batch"] * row["seq_len"]
    curves = []
    for r in jsonl(dump / "metrics.jsonl"):
        if "loss/out" in r and r.get("acc_step", 0) == 0:
            s = r["global_step"]
            curves.append({"run_id": meta["run_id"], "step": s, "split": "train", "loss": r["loss/out"], "bpc": None,
                           "lr": r.get("optim/lr"), "grad_norm": r.get("optim/grad_norm"), "tokens": s * tok_step})
    vals = dict(extra_val)
    for r in jsonl(dump / "metrics.validation.jsonl"):
        vals[r["global_step"]] = r
    for s in sorted(vals):
        b = bpc_of(vals[s])
        curves.append({"run_id": meta["run_id"], "step": s, "split": "val", "loss": nll_tok_of(vals[s]), "bpc": b,
                       "lr": None, "grad_norm": None, "tokens": s * tok_step})
    own = jsonl(dump / "metrics.validation.jsonl")
    row["final_bpc"] = bpc_of(own[-1]) if own else None
    row["final_bpc_step"] = own[-1]["global_step"] if own else None
    row["finished"] = (dump / "DONE").exists()
    row["decayed"] = bool(row["decay_fraction"])
    return row, curves


def pmap(fn, items, workers=16):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(fn, items))


def branch_dirs(main):
    d = main.parent / f"{main.name}_decay"
    if not d.is_dir():
        return []
    return sorted((p for p in d.iterdir() if p.is_dir() and re.fullmatch(r"\d+", p.name)
                   and (p / "config.yaml").exists()), key=lambda p: int(p.name))


def with_branches(group, arm, scale, main, main_id, extra_val=()):
    """Main constant-LR run plus every decay branch that was launched (has a config); unfinished ones keep a null BPC."""
    jobs = [(main, {"run_id": main_id, "group": group, "arm": arm, "scale": scale, "run_kind": "main",
                    "parent_run_id": None, "branch_step": None}, extra_val)]
    for b in branch_dirs(main):
        jobs.append((b, {"run_id": f"{main_id}/decay_from_{int(b.name)}", "group": group, "arm": arm,
                         "scale": scale, "run_kind": "decay_branch", "parent_run_id": main_id,
                         "branch_step": int(b.name)}, ()))
    return jobs


def collect_rssl(root):
    jobs = []
    for arm in ARMS:
        for main in sorted(p for p in (root / arm / "4M").glob("run_*") if re.fullmatch(r"run_\d+", p.name)):
            jobs += with_branches("rssl_rerun_4m", arm, "4M", main, f"rssl_rerun_4m/{arm}/{main.name}")
    return jobs


def coord_tag(hp):
    return f"b{hp['batch']}_lr{hp['lr']:.3e}_s{hp['std']:.1e}_wd{hp['wd']:.1e}"


def collect_coord(group, root):
    res = json.loads((root / "coord_results.json").read_text())
    jobs, stages = [], []
    for arm in res["arms"]:
        best = dict(res["defaults"])
        seen = {}
        for i, st in enumerate(res["stages"]):
            a = st["arms"][arm]
            for sc in a["scored"]:
                hp = {**best, st["coord"]: sc["val"]}
                rid = f"{group}/{arm}/{coord_tag(hp)}"
                seen.setdefault(rid, root / arm / coord_tag(hp))
                stages.append({"group": group, "arm": arm, "stage": i, "coord": st["coord"], "value": float(sc["val"]),
                               "bpc": sc["bpc"] if math.isfinite(sc["bpc"]) else None,
                               "chosen": sc["val"] == a["best_val"], "run_id": rid,
                               "batch": hp["batch"], "lr": hp["lr"], "std": hp["std"], "wd": hp["wd"]})
            best[st["coord"]] = a["best_val"]
        for rid, dump in seen.items():
            if (dump / "config.yaml").exists():
                jobs.append((dump, {"run_id": rid, "group": group, "arm": arm, "scale": "4M", "run_kind": "main",
                                    "parent_run_id": None, "branch_step": None, "coord_final_best": False}, ()))
            else:
                print(f"  missing coord run {rid}")
        fb = res["final_best"][arm]
        for j in jobs:
            if j[1]["run_id"] == f"{group}/{arm}/{coord_tag(fb)}":
                j[1]["coord_final_best"] = True
    return jobs, stages


def collect_seeds(root):
    res = json.loads((root / "seed_results.json").read_text())
    arm = res["arm"]
    return [(root / f"seed{s}", {"run_id": f"seed_noise/{arm}/seed{s}", "group": "seed_noise", "arm": arm,
                                 "scale": "4M", "run_kind": "main", "parent_run_id": None, "branch_step": None}, ())
            for s in res["seeds"]]


def collect_ladder(root):
    """root holds <scale>/<arm>/ (main), <scale>/<arm>_decay/<step>/ and eval/<scale>/<arm>/<step>/."""
    jobs = []
    for scale in NOMINAL_N:
        for arm in ARMS:
            main = root / scale / arm
            if not (main / "config.yaml").exists():
                continue
            ev = root / "eval" / scale / arm
            extra = []
            if ev.is_dir():
                for e in sorted(p for p in ev.iterdir() if re.fullmatch(r"\d+", p.name)):
                    for r in jsonl(e / "metrics.validation.jsonl")[-1:]:
                        extra.append((int(e.name), r))
            jobs += with_branches("ptzs_ladder", arm, scale, main, f"ptzs_ladder/{arm}/{scale}", extra)
    return jobs


def finalize(runs):
    """final_decayed_bpc per main: own BPC if the run decays, else its last finished decay branch's BPC."""
    df = pd.DataFrame(runs)
    df["final_decayed_bpc"] = df["final_bpc"].where(df["decayed"])
    df["headline_point"] = False
    br = df[df.run_kind == "decay_branch"].sort_values("branch_step")
    last = br.groupby("parent_run_id").tail(1)
    df.loc[last.index, "headline_point"] = True
    m = df.run_id.map(dict(zip(last.parent_run_id, last.final_bpc)))
    is_main_with_br = (df.run_kind == "main") & df.run_id.isin(last.parent_run_id)
    df.loc[is_main_with_br, "final_decayed_bpc"] = m[is_main_with_br]
    rssl_mains = (df.group == "rssl_rerun_4m") & (df.run_kind == "main")
    df.loc[rssl_mains & ~df.run_id.isin(last.parent_run_id), "final_decayed_bpc"] = None
    # Token count and FLOPs of the point final_decayed_bpc is scored at. A main run that diverged before branching
    # is placed at its would-be branch length, round(1.25 * steps).
    df["decayed_tokens"] = df["tokens"]
    df.loc[is_main_with_br, "decayed_tokens"] = df.run_id.map(dict(zip(last.parent_run_id, last.tokens)))[is_main_with_br]
    nobr = (df.run_kind == "main") & ~df.decayed & ~df.run_id.isin(last.parent_run_id)
    df.loc[nobr, "decayed_tokens"] = (df.steps * 1.25).round().astype("int64")[nobr] * df.batch[nobr] * df.seq_len[nobr]
    df["decayed_tokens"] = df["decayed_tokens"].astype("int64")
    df["decayed_flops_actual"] = [float(6 * int(n) * int(t)) for n, t in zip(df.n_eff, df.decayed_tokens)]
    if "coord_final_best" not in df:
        df["coord_final_best"] = False
    df["coord_final_best"] = df["coord_final_best"].fillna(False).astype(bool)
    lead = ["run_id", "group", "arm", "scale", "run_kind", "parent_run_id", "branch_step", "final_bpc",
            "final_bpc_step", "final_decayed_bpc", "headline_point", "decayed", "finished", "coord_final_best",
            "dim", "n_layers", "n_heads", "head_dim", "n_kv_heads", "n_eff", "n_nominal", "lr", "init_std",
            "weight_decay", "batch", "steps", "warmup", "decay_fraction", "tokens", "tpp_actual", "tpp_nominal",
            "flops_actual", "decayed_tokens", "decayed_flops_actual"]
    return df[lead + [c for c in df.columns if c not in lead]].sort_values("run_id").reset_index(drop=True)


# Figures and tables of the post (apps/proxy/figures/make_all.sh, apps/proxy/tables/make_all_tables.sh) and the
# results/ inputs they read, per group. The pruned export keeps exactly these groups, one row per configuration.
FEEDS = {
    "rssl_rerun_4m": {
        "what": "Our rerun of the RSSL random search at 4M: 128 pre-norm and 511 post-norm sampled configurations "
                "(depth, width, head size, lr, batch, β1, β2, wd, warmup, RoPE θ). Each is scored at its decay branch "
                "off the last constant-LR checkpoint (40 × 2^22 tokens)",
        "results": "`final_decayed_k8.json`, `rows.json`, `search_configs.json`",
        "figures": "`headline_v3`, `anytime`, `laws_vs_lourie`, `search_flops`, `seed_spread`, `fanova_bars`, "
                   "`fanova_pairs`",
        "tables": "`method_comparison`, `model_quality`, `laws`, `search_draws`, `seed_noise`, `fanova`"},
    "ptzs_coord": {
        "what": "PTZS 4M coordinate ascent on the ladder's base shape (d64/L4), batch → lr → std → wd, one full-WSD "
                "run per configuration at 32 × 2^22 tokens (31 unique configurations per arm)",
        "results": "`hd32n_coord_{prenorm,postnorm}.json` (stages in `coord_stages.parquet`)",
        "figures": "`headline_v3`, `anytime`, `seed_spread`, `coord_stages`",
        "tables": "`coord_stages`, `model_quality`, `ladder_cost`, `seed_noise`"},
    "seed_noise": {
        "what": "One tuned 4M configuration (d80/L2, batch 64, lr 0.0128, std 0.005, wd 0.01) rerun with model seeds "
                "10–19, data order fixed, full WSD at 32 TPP",
        "results": "`seed_noise_hd80_{prenorm,postnorm}.json`",
        "figures": "`seed_spread`",
        "tables": "`seed_noise`, `search_draws`"},
    "ptzs_ladder": {
        "what": "PTZS ladder, one model per rung and arm: 4M d64/L4, 34M d256/L16, 134M d512/L32, 268M d640/L40, "
                "zero-shot from the 4M tune. Constant-LR run to 32 × 2^k tokens, scored after the 25% decay branch "
                "(40 × 2^k tokens)",
        "results": "`ptzs_ladder.json` (also constants in the figure scripts)",
        "figures": "`headline_v3`, `anytime`, `gap`, `laws_vs_lourie`, `crossover`, `ladder_vs_rssl_ladder`",
        "tables": "`model_quality`, `heldout_268m`, `ladder_cost`, `laws`, `search_draws`"},
}
FULL_ONLY = {
    "seed_noise_coord": "Coordinate ascent on the d80/L2 config that the seed-noise runs reuse (not read by any "
                        "figure or table)",
}
PRUNED_DROP = ["run_kind", "parent_run_id", "branch_step", "headline_point", "final_bpc_step"]

CARD_HEAD = """---
pretty_name: PTZS proxy-tuning runs
license: apache-2.0
tags: [scaling-laws, hyperparameter-transfer, mup, completep, fineweb-edu]
configs:
{configs}
---

# PTZS proxy-tuning runs

The training runs behind the figures and tables of the blog post "{blog}" ({url}), a response to Lourie et al.
2026, "Small-Scale Experiments: Are We There Yet?" (arXiv 2608.11859), called RSSL below. PTZS (proxy-tune,
zero-shot) tunes batch size, learning rate, init std and weight decay once at 4M with μP + CompleteP by coordinate
ascent, then trains each larger model once with the transferred hyperparameters. All models are Llama-style
decoders trained on FineWeb-Edu (sample/10BT) with the p50k tokenizer; the 268M rung adds further deduplicated
FineWeb-Edu documents. No training data is included: FineWeb-Edu is on the Hugging Face Hub, and the release code's
`apps/proxy/prepare_data.sh` rebuilds both splits. The final ladder weights are the model repo
`krchickering/ptzs-ladder`.

{scope}

## Files

| File | Rows | Contents |
|---|---|---|
{files}

## Groups

The scripts named here are the release code's `apps/proxy/figures/*.py` and `apps/proxy/tables/*.py`; each group
holds the runs that the listed `apps/proxy/results/` files were reduced from.

{groups}

## Columns of `runs.parquet`

| Column | Meaning |
|---|---|
| `run_id` | Unique id, `<group>/<arm>/<run>`{branch_id} |
| `group` | Experiment group (table above) |
| `arm` | `prenorm` or `postnorm` |
| `scale` | Nominal model size: 4M, 34M, 134M, 268M (N_nominal = 2^22, 2^25, 2^27, 2^28) |
{branch_cols}| `final_bpc` | Validation BPC at the run's own last step. For a constant-LR run (`decay_fraction` = 0) this is undecayed |
| `final_decayed_bpc` | The number the post uses: the WSD-decayed BPC of the configuration. `final_bpc` for runs that decay in-schedule; for a constant-LR run, the BPC of its decay branch off the last checkpoint. Null if the run diverged |
| `decayed_tokens`, `decayed_flops_actual` | Tokens and actual FLOPs (6 · N_eff · tokens) at the point `final_decayed_bpc` is scored: the end of the decay branch for constant-LR runs (round(1.25 · steps) for a run that diverged before branching) |
| `decayed` | The run's own schedule ends with an LR decay (`decay_fraction` > 0) |
| `finished` | The run wrote its completion marker |
| `coord_final_best` | The configuration the coordinate ascent selected (`ptzs_coord` only) |
| `dim`, `n_layers`, `n_heads`, `head_dim`, `n_kv_heads` | Model shape |
| `n_eff` | N_eff = 12·L·d² + d·(50536 + 1024·L) |
| `n_nominal` | 2^22, 2^25, 2^27 or 2^28 by `scale` |
| `lr` | Peak learning rate. With μP (`mup_base_dim` > 0) it is the base-width LR, which Lingua rescales per parameter group |
| `init_std` | Init std: `mup_base_std` for μP runs, `init_base_std` otherwise (null means Lingua's default, fan-in^-1/2) |
| `weight_decay`, `beta1`, `beta2`, `epsilon`, `clip` | AdamW settings |
| `batch` | Global batch in sequences = `micro_batch` × `grad_acc` × `dp` |
| `seq_len` | Sequence length in tokens (1024) |
| `steps`, `warmup` | Optimizer steps of the run itself{branch_steps} and warmup steps |
| `scheduler`, `decay_fraction`, `lr_min_ratio` | WSD schedule: linear warmup, constant LR, then a linear decay over the last `decay_fraction` of `steps` |
| `tokens` | steps × batch × seq_len of the run itself |
| `tpp_actual`, `tpp_nominal` | tokens / `n_eff` and tokens / `n_nominal` |
| `flops_actual` | 6 · N_eff · tokens of the run itself |
| `mup_base_dim`, `mup_base_depth`, `mup_base_head_dim`, `mup_base_std` | μP / CompleteP base shape (0 = off) |
| `rope_theta`, `norm_eps`, `multiple_of`, `ffn_dim_multiplier`, `vocab_size`, `max_seqlen`, `prenorm`, `weight_tying`, `init_std_factor`, `init_base_std`, `sliding_window` | Remaining model arguments |
| `model_seed`, `data_seed`, `train_seed` | Seeds: model init, data order, training loop |
| `data_source`, `tokenizer` | Training split name and tokenizer |

To rebuild the inputs of the figures: `final_decayed_k8.json` is (`final_decayed_bpc`, `decayed_flops_actual`) of the
`rssl_rerun_4m` rows; `rows.json` adds (`n_layers`, `dim`, `lr`, `batch`) with diverged runs set to 9.0;
`search_configs.json` is the sampled fields (`lr`, `beta1`, `beta2`, `weight_decay`, `warmup`, `steps`, `rope_theta`,
`n_layers`, `dim`, `head_dim`); `ptzs_ladder.json` is `final_decayed_bpc` of the `ptzs_ladder` rows; the seed
files are `final_bpc` of the `seed_noise` rows.
{curves}
`coord_stages.parquet`: `stage` (0-based) and `coord` (`batch`, `lr`, `std`, `wd`), the scored `value` and its
decayed `bpc`, `chosen` for the value carried into later stages, and the full configuration (`batch`, `lr`, `std`,
`wd`) with its `run_id`. A configuration scored in two stages appears in both, as in `hd32n_coord_*.json`.

## Definitions

- **BPC** is validation bits per character on a fixed 10,000-line held-out FineWeb-Edu file:
  BPC = (summed token negative log-likelihood in nats) / (number of UTF-8 characters) / ln 2.
- **Decayed** means scored after a WSD decay: a linear LR decay to 0 over the last 20% of training. RSSL rerun and
  ladder runs decay through branches: a 25% tail added to a constant-LR checkpoint at 32 × 2^k tokens, so the reported
  point is at 40 × 2^k tokens. Coordinate-ascent and seed-noise runs use one full WSD run each.
- **FLOPs**: actual = 6 · N_eff · D, N_eff = 12·L·d² + d·(50536 + 1024·L) (non-embedding matmuls, the unembedding,
  and attention over a 1024 context), D = training tokens. RSSL's x-axis is nominal compute, 6 · N_nominal · D.

## Citation

```
{blog} ({url})
```
"""


def write_card(out, df, curves, stages, pruned):
    files = [("runs", len(df), "One row per configuration (main runs only)" if pruned
              else "One row per training run: main runs and their decay branches")]
    if curves is not None:
        files.append(("curves", len(curves), "Training loss every 10 steps and every validation point, keyed by "
                                             "`run_id`, `step`, `split`"))
    files.append(("coord_stages", len(stages), "Each scored value of each coordinate-ascent stage"))
    configs = "\n".join(f"- config_name: {n}\n  data_files: {n}.parquet" + ("\n  default: true" if n == "runs" else "")
                        for n, _, _ in files)
    rows = []
    for g in list(FEEDS) + list(FULL_ONLY):
        sub = df[df.group == g]
        if sub.empty:
            continue
        kind = sub["run_kind"] if "run_kind" in sub else pd.Series("main", index=sub.index)
        n = {a: int(((sub.arm == a) & (kind == "main")).sum()) for a in ARMS}
        nb = int((kind == "decay_branch").sum())
        f = FEEDS.get(g, {"what": FULL_ONLY.get(g), "results": "–", "figures": "–", "tables": "–"})
        rows.append(f"| `{g}` | {f['what']} | {n['prenorm']} / {n['postnorm']}"
                    + ("" if pruned else f" | {nb}") + f" | {f['results']} | {f['figures']} | {f['tables']} |")
    head = ("| Group | What | Rows (pre / post) | `results/` files | Figures | Tables |\n|---|---|---|---|---|---|"
            if pruned else "| Group | What | Main runs (pre / post) | Decay branches | `results/` files | Figures | Tables |"
                           "\n|---|---|---|---|---|---|---|")
    scope = ("This is the pruned export: only the groups and columns that a figure or table of the post reads, one row "
             "per configuration. Intermediate decay branches, loss curves and the seed-noise tuning sweep are left out."
             if pruned else "This is the full export: every main run, every decay branch and every loss curve.")
    branch_cols = "" if pruned else (
        "| `run_kind` | `main` (trained from scratch) or `decay_branch` (resumed from a checkpoint of `parent_run_id` "
        "at `branch_step` and trained with a linear LR decay to 0) |\n"
        "| `headline_point` | The decay branch off the last checkpoint: the 40 × 2^k token point the post reports |\n"
        "| `final_bpc_step` | Step of `final_bpc` |\n")
    curves_txt = "" if curves is None else (
        "\n`curves.parquet`: `split` is `train` (`loss` = training cross-entropy in nats/token, plus `lr` and "
        "`grad_norm`) or `val` (`loss` = validation nats/token, `bpc`). `tokens` = step × global batch × 1024. "
        "Validation points of a ladder main run include the offline evaluations of its saved constant-LR "
        "checkpoints.\n")
    (out / "README.md").write_text(CARD_HEAD.format(
        configs=configs, blog=BLOG, url=BLOG_URL, scope=scope,
        files="\n".join(f"| `{n}.parquet` | {k} | {w} |" for n, k, w in files), groups=head + "\n" + "\n".join(rows),
        branch_id="" if pruned else "; a decay branch is `<main run_id>/decay_from_<step>`",
        branch_cols=branch_cols, branch_steps="" if pruned else " (for a branch, counted from step 0 of its main run)",
        curves=curves_txt))


def prune(df, stages):
    """Groups a figure or table reads, one row per configuration (main runs), branch-only columns dropped."""
    keep = df[df.group.isin(list(FEEDS)) & (df.run_kind == "main")]
    keep = keep.drop(columns=PRUNED_DROP).reset_index(drop=True)
    return keep, stages[stages.group.isin(list(FEEDS))].reset_index(drop=True)


MODEL_CARD = """---
license: apache-2.0
library_name: pytorch
tags: [scaling-laws, mup, completep, fineweb-edu, lingua]
datasets: [HuggingFaceFW/fineweb-edu, krchickering/ptzs-runs]
language: [en]
---

# PTZS ladder

Final weights of the PTZS ladder from the blog post "{blog}" ({url}). PTZS tunes batch size, learning rate, init
std and weight decay once at 4M with μP + CompleteP by coordinate ascent, then trains each larger model once with the
transferred hyperparameters. One model per rung and arm, in `<arm>/<scale>/`: the end of the decay branch off the
last constant-LR checkpoint, about 40 × 2^k tokens for N_nominal = 2^k, the point the post reports. Every run
behind the post is in the dataset `krchickering/ptzs-runs`.

| Arm | Scale | Shape (d / L, heads × head_dim) | Params | N_eff | Tokens | Val BPC |
|---|---|---|---|---|---|---|
{rows}

N_eff = 12·L·d² + d·(50536 + 1024·L). BPC is validation bits per character on a fixed 10,000-line held-out
FineWeb-Edu file. All models: Llama-style decoder, RMSNorm, untied embeddings, vocab 50536, context 1024, tiktoken
`p50k_base`; μP (base d64, head_dim 32) + CompleteP depth scaling (base depth 4); AdamW, WSD schedule with a linear
decay to 0 over the last 20% of steps. Pre-norm: lr 0.0128, init std 0.02, wd 0.01; post-norm: lr 0.0064, init std
0.02, wd 1e-4; batch 64 sequences at 4M, scaled with √D. Training data: FineWeb-Edu sample/10BT (4M–134M), plus
further deduplicated FineWeb-Edu documents for 268M; no data is included here.

Each folder holds float32 safetensors of the Lingua `LMTransformer` state dict and a `config.json` with the model
arguments (`model`), the training hyperparameters (`train`) and the validation BPC.

## Loading

The model class is in the release code (https://github.com/KyroChi/have-scaling-laws-delivered), a fork of Meta Lingua:

```python
# git clone https://github.com/KyroChi/have-scaling-laws-delivered && cd have-scaling-laws-delivered && pip install -r apps/proxy/requirements-lock.txt
import json
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from apps.main.transformer import LMTransformer, LMTransformerArgs

d = snapshot_download("krchickering/ptzs-ladder", allow_patterns="prenorm/134M/*")
cfg = json.load(open(f"{{d}}/prenorm/134M/config.json"))
model = LMTransformer(LMTransformerArgs(**cfg["model"]))
model.load_state_dict(load_file(f"{{d}}/prenorm/134M/model.safetensors"))
```

## Citation

```
{blog} ({url})
```
"""


def export_ckpts(df, ladder_roots, ckpt_out):
    """One model repo dir: <ckpt_out>/<arm>/<scale>/ per final ladder checkpoint and a README.md model card.

    Also writes COLLECTION.md (the dataset, this model repo and the post) next to ckpt_out, outside the repo.
    """
    import torch
    from safetensors.torch import save_file

    heads = df[(df.group == "ptzs_ladder") & df.headline_point]
    heads = heads.assign(_n=heads.scale.map(NOMINAL_N)).sort_values(["arm", "_n"], ascending=[False, True])
    rows = []
    for _, r in heads.iterrows():
        root = next(lr for lr in ladder_roots if (lr / r.scale / f"{r.arm}_decay").is_dir())
        bdir = root / r.scale / f"{r.arm}_decay" / f"{int(r.branch_step):010d}" / "checkpoints"
        ck = sorted(p for p in bdir.iterdir() if re.fullmatch(r"\d+", p.name)) if bdir.is_dir() else []
        cons = ck[-1] / "consolidated" / "consolidated.pth" if ck else None
        if cons is None or not cons.exists():
            print(f"  no checkpoint for {r.run_id}")
            continue
        sd = torch.load(cons, map_location="cpu", weights_only=True, mmap=True)["model"]
        sd = {k: v.contiguous() for k, v in sd.items()}
        dest = ckpt_out / r.arm / r.scale
        dest.mkdir(parents=True, exist_ok=True)
        save_file(sd, dest / "model.safetensors", metadata={"format": "pt"})
        cfg = yaml.safe_load((bdir.parent / "config.yaml").read_text())
        model = {k: cfg["model"][k] for k in MODEL_KEYS if k in cfg["model"] and k != "seed"}
        train = {k: r[k] for k in ("lr", "init_std", "weight_decay", "beta1", "beta2", "epsilon", "clip", "batch",
                                   "seq_len", "steps", "warmup", "decay_fraction", "branch_step", "tokens",
                                   "mup_base_dim", "mup_base_std", "model_seed", "data_seed", "tokenizer",
                                   "data_source")}
        n_params = sum(v.numel() for v in sd.values())
        meta = {"model": model, "train": {k: (v.item() if hasattr(v, "item") else v) for k, v in train.items()},
                "scale": r.scale, "arm": r.arm, "step": int(ck[-1].name), "n_params": n_params,
                "n_eff": int(r.n_eff), "tokens": int(r.tokens), "val_bpc": float(r.final_bpc),
                "dataset_run_id": r.parent_run_id}
        (dest / "config.json").write_text(json.dumps(meta, indent=1))
        rows.append(f"| {r.arm} | {r.scale} | d{r.dim} / L{r.n_layers}, {r.n_heads} × {r.head_dim} | {n_params:,} | "
                    f"{int(r.n_eff):,} | {int(r.tokens):,} | {r.final_bpc:.5f} |")
        print(f"  {r.parent_run_id}: {n_params:,} params -> {dest}")
    (ckpt_out / "README.md").write_text(MODEL_CARD.format(blog=BLOG, url=BLOG_URL, rows="\n".join(rows)))
    (ckpt_out.parent / "COLLECTION.md").write_text(f"""# PTZS: proxy-tuned, zero-shot transferred ladder

Collection for the blog post "{BLOG}": {BLOG_URL}

- `krchickering/ptzs-ladder` (model): final weights of the PTZS ladder, 4M / 34M / 134M / 268M, pre-norm and post-norm,
  one folder per scale and arm
- `krchickering/ptzs-runs` (dataset): every run the post's figures and tables read (RSSL 4M random-search rerun, PTZS
  coordinate ascent, seed noise, ladder), as Parquet
- Blog post, "{BLOG}": {BLOG_URL}
""")


def export(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs, stages = [], []
    for r in args.rssl:
        jobs += collect_rssl(Path(r))
    for r in args.ptzs_coord:
        j, s = collect_coord("ptzs_coord", Path(r))
        jobs, stages = jobs + j, stages + s
    for r in args.seed_coord:
        j, s = collect_coord("seed_noise_coord", Path(r))
        jobs, stages = jobs + j, stages + s
    for r in args.seeds:
        jobs += collect_seeds(Path(r))
    for r in args.ladder:
        jobs += collect_ladder(Path(r))
    print(f"reading {len(jobs)} runs")
    res = pmap(lambda j: read_run(*j), jobs)
    df = finalize([r for r, _ in res])
    curves = pd.DataFrame([c for _, cs in res for c in cs]).sort_values(["run_id", "split", "step"])
    stages = pd.DataFrame(stages)
    df.to_parquet(out / "runs.parquet", index=False)
    curves.to_parquet(out / "curves.parquet", index=False)
    stages.to_parquet(out / "coord_stages.parquet", index=False)
    write_card(out, df, curves, stages, pruned=False)
    print(df.groupby(["group", "arm", "run_kind"]).size().to_string())
    print(f"curves: {len(curves)} rows, coord_stages: {len(stages)} rows")
    if args.pruned_out:
        pout = Path(args.pruned_out)
        pout.mkdir(parents=True, exist_ok=True)
        pdf, pst = prune(df, stages)
        pdf.to_parquet(pout / "runs.parquet", index=False)
        pst.to_parquet(pout / "coord_stages.parquet", index=False)
        write_card(pout, pdf, None, pst, pruned=True)
        print(f"pruned: {len(pdf)} runs, {len(pst)} coord_stages rows -> {pout}")
    if args.ckpt_out:
        export_ckpts(df, [Path(r) for r in args.ladder], Path(args.ckpt_out))


def scrub(dirs, forbid):
    """Every string in the export (file names, text files, Parquet values and schema metadata, safetensors headers)."""
    pat = re.compile("|".join(re.escape(f) for f in forbid), re.I)
    hits = []
    for d in dirs:
        for p in sorted(Path(d).rglob("*")):
            if pat.search(str(p.relative_to(d))):
                hits.append(f"{p}: path")
            if not p.is_file():
                continue
            if p.suffix == ".parquet":
                import pyarrow.parquet as pq

                t = pq.read_table(p)
                texts = [str(t.schema.metadata or {})] + t.column_names
                for c in t.column_names:
                    texts += [str(v) for v in t.column(c).unique().to_pylist()]
            elif p.suffix == ".safetensors":
                n = int.from_bytes(p.open("rb").read(8), "little")
                with p.open("rb") as f:
                    f.seek(8)
                    texts = [f.read(n).decode()]
            else:
                texts = [p.read_text(errors="replace")]
            for t in texts:
                for m in pat.finditer(t):
                    hits.append(f"{p}: {t[max(0, m.start() - 30):m.end() + 30]!r}")
    return hits


def rebuild_results(df):
    """The results/*.json inputs of the figures and tables, rebuilt from one row per configuration."""
    main = df[df["run_kind"] == "main"] if "run_kind" in df else df
    num = lambda v: None if v is None or pd.isna(v) else float(v)  # noqa: E731
    out = {"final_decayed_k8.json": {}, "rows.json": {}, "search_configs.json": {}, "ptzs_ladder.json": {}}
    for arm in ARMS:
        rs = main[(main.group == "rssl_rerun_4m") & (main.arm == arm)].sort_values("run_id")
        run = rs.run_id.str.rsplit("_", n=1).str[-1]
        out["final_decayed_k8.json"][arm] = [{"run": r, "bpc": num(b), "flops": float(f)} for r, b, f in
                                             zip(run, rs.final_decayed_bpc, rs.decayed_flops_actual)]
        out["rows.json"][arm] = [{"L": int(L), "d": int(d), "lr": lr, "B": int(B),
                                  "bpc": 9.0 if num(b) is None else float(b), "run": r}
                                 for r, L, d, lr, B, b in zip(run, rs.n_layers, rs.dim, rs.lr, rs.batch,
                                                              rs.final_decayed_bpc)]
        out["search_configs.json"][arm] = [
            {"run": r, **{k: row[k] for k in ("lr", "beta1", "beta2", "weight_decay", "warmup", "steps", "rope_theta",
                                              "n_layers", "dim", "head_dim")}} for r, (_, row) in zip(run, rs.iterrows())]
        lad = main[(main.group == "ptzs_ladder") & (main.arm == arm)]
        out["ptzs_ladder.json"][arm] = [num(lad[lad.scale == sc].final_decayed_bpc.iloc[0]) if (lad.scale == sc).any()
                                        else None for sc in NOMINAL_N]
        out[f"seed_noise_hd80_{arm}.json"] = {
            r.rsplit("seed", 1)[-1]: float(b) for r, b in
            df[(df.group == "seed_noise") & (df.arm == arm)].sort_values("run_id")[["run_id", "final_bpc"]].values}
    return out


def same(a, b, tol):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k], tol) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y, tol) for x, y in zip(a, b))
    na = a is None or (isinstance(a, float) and math.isnan(a))
    nb = b is None or (isinstance(b, float) and math.isnan(b))
    if na or nb:
        return na and nb
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= tol * max(1.0, abs(b))
    return a == b


def verify(args):
    out = Path(args.verify)
    df = pd.read_parquet(out / "runs.parquet")
    st = pd.read_parquet(out / "coord_stages.parquet")
    has_curves = (out / "curves.parquet").exists()
    ok = True

    def check(name, good, detail=""):
        nonlocal ok
        ok &= bool(good)
        print(f"  {'OK ' if good else 'BAD'} {name}{': ' + detail if detail else ''}")

    by = ["group", "arm"] + (["run_kind"] if "run_kind" in df else [])
    print("row counts:")
    print(df.groupby(by).size().to_string())
    print(f"coord_stages {len(st)} rows" + (f"; files {sorted(p.name for p in out.iterdir())}"))
    assert df.run_id.is_unique
    if has_curves:
        cur = pd.read_parquet(out / "curves.parquet")
        print(f"curves {len(cur)} rows over {cur.run_id.nunique()} runs")
        assert set(cur.run_id) <= set(df.run_id), "curve rows with unknown run_id"

    reb = rebuild_results(df)
    lad = reb["ptzs_ladder.json"]
    print("  ladder final decayed BPC (4M, 34M, 134M, 268M):")
    for arm in ARMS:
        print(f"    {arm}: {[round(v, 5) for v in lad[arm]]}")
    check("pre-norm ladder vs post (1.32693, 0.96980, 0.81781, 0.7697)",
          same([round(v, 5) for v in lad["prenorm"]], [1.32693, 0.96980, 0.81781, 0.7697], 6e-5))
    for arm in ARMS:
        s = list(reb[f"seed_noise_hd80_{arm}.json"].values())
        sd = statistics.stdev(s) * 1e3
        print(f"  seed noise {arm}: n={len(s)} mean={statistics.mean(s):.5f} sd={sd:.3f} mBPC (ddof=1)")
        check(f"seed sd {arm} vs post", abs(round(sd, 2) - {"prenorm": 1.87, "postnorm": 1.77}[arm]) < 0.005)
    k8 = reb["final_decayed_k8.json"]
    for arm in ARMS:
        n_none = sum(r["bpc"] is None for r in k8[arm])
        print(f"  rssl draws {arm}: {len(k8[arm])}, without decayed BPC: {n_none}")
    check("rssl post-norm draws == 511", len(k8["postnorm"]) == 511)
    if args.results:
        res = Path(args.results)
        for name, val in reb.items():
            want = json.loads((res / name).read_text())
            if name == "ptzs_ladder.json":
                want = {a: want[a] for a in ARMS}
                check(f"{name} (BPC to the file's rounding)", same(val, want, 6e-5))
            elif name.startswith("seed_noise"):
                check(f"{name} seeds", same(val, want["seeds"], 0))
            else:
                check(f"{name} rebuilt exactly", same(val, want, 0))
        for arm in ARMS:
            j = json.loads((res / f"hd32n_coord_{arm}.json").read_text())
            ref = [(i, s["coord"], float(sc["val"]), sc["bpc"], sc["val"] == s["arms"][arm]["best_val"])
                   for i, s in enumerate(j["stages"]) for sc in s["arms"][arm]["scored"]]
            ours = st[(st.group == "ptzs_coord") & (st.arm == arm)]
            got = list(zip(ours.stage, ours.coord, ours.value, ours.bpc, ours.chosen))
            check(f"hd32n_coord_{arm}.json stages ({len(ref)} points)", same([list(x) for x in got],
                                                                         [list(x) for x in ref], 0))
    rel = max(abs(6 * int(n) * int(t) / f - 1) for n, t, f in zip(df.n_eff, df.tokens, df.flops_actual))
    check("flops_actual == 6 * N_eff * tokens, all runs", rel < 1e-12, f"max relative error {rel:.1e}")
    hits = scrub([out] + ([args.verify_ckpt] if args.verify_ckpt else []), args.forbid)
    check(f"scrub ({', '.join(args.forbid)})", not hits, f"{len(hits)} hits")
    for h in hits[:50]:
        print("    " + h)
    if args.verify_ckpt:
        import torch
        from safetensors.torch import load_file

        try:
            from apps.main.transformer import LMTransformer, LMTransformerArgs
        except ImportError:
            LMTransformer = None
        card = (Path(args.verify_ckpt) / "README.md").read_text()
        meta = yaml.safe_load(card.split("---")[1])
        check("model card metadata", {"license", "tags", "datasets"} <= set(meta), str(sorted(meta)))
        for cj in sorted(Path(args.verify_ckpt).glob("*/*/config.json")):
            cfg = json.loads(cj.read_text())
            sd = load_file(cj.parent / "model.safetensors")
            n = sum(v.numel() for v in sd.values())
            row = f"| {cfg['arm']} | {cfg['scale']} |"
            good = n == cfg["n_params"] and any(line.startswith(row) and f"{cfg['val_bpc']:.5f}" in line
                                                for line in card.splitlines())
            msg = f"{n:,} params, card row ok"
            if LMTransformer is not None:
                with torch.device("meta"):
                    m = LMTransformer(LMTransformerArgs(**cfg["model"]))
                m.load_state_dict(sd, strict=True, assign=True)
                msg += ", loads into LMTransformer (strict)"
            check(str(cj.parent.relative_to(args.verify_ckpt)), good, msg)
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", help="dataset output dir")
    ap.add_argument("--rssl", action="append", default=[], help="paper_protocol root (<arm>/4M/run_XXXX)")
    ap.add_argument("--ptzs-coord", action="append", default=[], help="coord_sweep out root (coord_results.json)")
    ap.add_argument("--seed-coord", action="append", default=[], help="seed-noise coord_sweep out root")
    ap.add_argument("--seeds", action="append", default=[], help="seed_sweep out root (seed_results.json)")
    ap.add_argument("--ladder", action="append", default=[], help="ladder root (<scale>/<arm>[_decay], eval/)")
    ap.add_argument("--pruned-out", help="also write the pruned export (groups the post's figures and tables read)")
    ap.add_argument("--ckpt-out", help="also export the final ladder checkpoints as one model repo dir")
    ap.add_argument("--verify", help="dataset dir to verify instead of exporting")
    ap.add_argument("--verify-ckpt", help="checkpoint export dir to verify")
    ap.add_argument("--results", help="release apps/proxy/results dir to compare against")
    ap.add_argument("--forbid", nargs="+", help="terms that must not appear in the export (required with --verify)")
    args = ap.parse_args()
    if args.verify:
        if not args.forbid:
            ap.error("--verify needs --forbid")
        raise SystemExit(0 if verify(args) else 1)
    export(args)


if __name__ == "__main__":
    main()
