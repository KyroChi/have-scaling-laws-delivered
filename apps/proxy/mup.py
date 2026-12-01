"""Minimal self-contained muP for the vendored Lingua Llama, following Yang et al. (Tensor Programs V, arXiv 2203.03466).

Init-folded muP (dense-SwiGLU recipe): per-parameter-name rules set the init std and
the optimizer LR/WD as a function of the width ratio m = dim / base_dim. No forward logit
multiplier (the readout correction is folded into its init, base_std/sqrt(m)). head_dim is held
fixed across the width ladder, so the native 1/sqrt(head_dim) attention scale is already
width-invariant (attn_scaling=None) and the forward pass is unchanged.

Rules (m = dim / base_dim):

  group       Lingua params                                   init          lr          wd
  embeddings  tok_embeddings.weight                           base_std      base_lr     0
  attention   layers.*.attention.{wq,wk,wv,wo}.weight         base_std/√m   base_lr/m   base_wd·m
  ffn         layers.*.feed_forward.{w1,w2,w3}.weight         base_std/√m   base_lr/m   base_wd·m
  readout     output.weight                                   base_std/√m   base_lr/m   base_wd·m
  norms       *.attention_norm/ffn_norm.weight, norm.weight   1.0           base_lr     0

Usage: build model, model.init_weights(), apply_mup_init(model, base_dim, base_std), then
opt = build_mup_optimizer(model, base_dim, base_lr, base_wd, betas, eps). Set the model's
init_std_factor="disabled" so Lingua's depth factor does not double-count against muP.
base_std / base_lr / base_wd are the muP base constants tuned at the base (4M) model.
"""

import math
import re

import torch
from torch import nn
from torch.optim import AdamW

_EMBED = re.compile(r"tok_embeddings\.weight")
_ATTN = re.compile(r"layers\.\d+\.attention\.(wq|wk|wv|wo)\.weight")
_FFN = re.compile(r"layers\.\d+\.feed_forward\.(w1|w2|w3)\.weight")
_READOUT = re.compile(r"output\.weight")
_NORM = re.compile(r"(layers\.\d+\.(attention_norm|ffn_norm)|norm)\.weight")


def _group(name):
    for g, pat in (("embed", _EMBED), ("hidden", _ATTN), ("hidden", _FFN),
                   ("hidden", _READOUT), ("norm", _NORM)):
        if pat.fullmatch(name):
            return g
    return None


def mup_spec(named_parameters, dim, base_dim, base_std=0.02, base_lr=1.0, base_wd=0.0):
    """name -> {group, init_std, lr, wd} for every trainable param. Raises on any uncovered."""
    m = dim / base_dim
    spec = {}
    for name, p in named_parameters:
        if not p.requires_grad:
            continue
        g = _group(name)
        if g is None:
            raise ValueError(f"muP: parameter {name!r} matched no group")
        if g == "embed":
            spec[name] = dict(group=g, init_std=base_std, lr=base_lr, wd=0.0)
        elif g == "hidden":
            spec[name] = dict(group=g, init_std=base_std / math.sqrt(m),
                              lr=base_lr / m, wd=base_wd * m)
        else:  # norm
            spec[name] = dict(group=g, init_std=1.0, lr=base_lr, wd=0.0)
    return spec


def apply_mup_init(model, base_dim, base_std=0.02):
    """Re-initialize every trainable param with normal_(0, init_std) per the muP rule.

    Run AFTER model.init_weights() — this overwrites matched params. m = model.dim/base_dim.
    """
    spec = mup_spec(model.named_parameters(), model.dim, base_dim, base_std=base_std)
    params = dict(model.named_parameters())
    for name, s in spec.items():
        w = params[name].data
        local = getattr(w, "_local_tensor", w)  # FSDP2 DTensor-aware
        with torch.no_grad():
            nn.init.normal_(local, mean=0.0, std=s["init_std"])
    return model.dim / base_dim


def build_mup_optimizer(model, base_dim, base_lr, base_wd, betas=(0.9, 0.95), eps=1e-8):
    """AdamW with one param group per muP group (lr = base_lr·lr_scale, wd = base_wd·wd_scale)."""
    spec = mup_spec(model.named_parameters(), model.dim, base_dim,
                    base_lr=base_lr, base_wd=base_wd)
    params = dict(model.named_parameters())
    buckets = {}  # (lr, wd) -> [params]
    for name, s in spec.items():
        buckets.setdefault((s["lr"], s["wd"]), []).append(params[name])
    groups = [{"params": ps, "lr": lr, "weight_decay": wd} for (lr, wd), ps in buckets.items()]
    return AdamW(groups, lr=base_lr, betas=betas, eps=eps, fused=torch.cuda.is_available())
