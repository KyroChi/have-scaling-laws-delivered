"""Derive the decay-branch runs from a completed main (constant-LR) run.

Each branch resumes from one of the main run's 1/8..8/8 checkpoints and cools the
learning rate linearly over 25% more steps (decay over the last 20% of the extended
run), giving that checkpoint's decayed evaluation. Run after the main config's
training has written its checkpoints to disk.
"""

import argparse
import copy
import re
from pathlib import Path

import yaml

EXTEND = 0.25


def branch_from_main(main_config):
    main_config = Path(main_config)
    cfg = yaml.safe_load(main_config.read_text())
    ckpt_dir = cfg["checkpoint"].get("path") or f'{cfg["dump_dir"]}/checkpoints'
    ckpt_dir = Path(ckpt_dir)

    steps = sorted(
        int(p.name) for p in ckpt_dir.iterdir()
        if p.is_dir() and re.fullmatch(r"\d+", p.name)
    )

    written = []
    for s in steps:
        branch_steps = round(s * (1 + EXTEND))
        b = copy.deepcopy(cfg)
        b["name"] = f'{cfg["name"]}_decay{s:010d}'
        b["dump_dir"] = f'{cfg["dump_dir"]}_decay/{s:010d}'
        b["steps"] = branch_steps
        b["optim"]["decay_fraction"] = 0.2

        b_ckpt = Path(b["dump_dir"]) / "checkpoints"
        b_ckpt.mkdir(parents=True, exist_ok=True)
        link = b_ckpt / f"{s:010d}"
        if link.is_symlink() and not link.exists():
            link.unlink()  # dangling link from an earlier relative-path run
        if not link.exists():
            link.symlink_to((ckpt_dir / f"{s:010d}").resolve())  # absolute: a relative target resolves against b_ckpt
        assert (link / ".metadata").exists(), f"branch seed {link} does not resolve to a checkpoint"
        b["checkpoint"]["path"] = str(b_ckpt)
        b["checkpoint"]["dump"] = {"every": branch_steps, "keep": 1}
        b["checkpoint"]["eval"] = {"every": branch_steps, "keep": 1}

        out = main_config.parent / f"{main_config.stem}_decay{s:010d}.yaml"
        out.write_text(yaml.safe_dump(b, sort_keys=False))
        written.append(out)
    return written


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("main_config", type=Path)
    args = ap.parse_args()
    paths = branch_from_main(args.main_config)
    print(f"Wrote {len(paths)} branch configs from {args.main_config.name}")
    for p in paths:
        print(f"  {p}")


if __name__ == "__main__":
    main()
