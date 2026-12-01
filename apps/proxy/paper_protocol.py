"""Lourie et al.'s random-search protocol at one scale, as a baseline (App. B / B.2).

For every sampled config: a constant-LR main run that saves + evals checkpoints at 1/8..8/8 of a
32-TPP horizon, then a decay branch off each checkpoint (+25% steps, LR -> 0 over the last 20%,
branch.py) that evals the decayed model. Jobs are single-GPU and claimed through O_EXCL files on
shared storage, so the same command on several nodes shares one queue. Branches of a finished main run take
precedence over new mains; mains run in manifest priority order (see --order). A branch's own
end-of-run checkpoint is deleted after it succeeds (its BPC is already in metrics.validation.jsonl);
main-run checkpoints are kept.

    python apps/proxy/paper_protocol.py --configs runs/paper4m/configs
"""
import argparse
import json
import os
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path

import yaml

from branch import branch_from_main
from run_sweep import LINGUA, gpu_count, single_gpu_env

HOST = socket.gethostname()


def claim(path):
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, f"{HOST} {os.getpid()} {time.time():.0f}\n".encode())
    os.close(fd)
    return True


def dump_of(cfg):
    return Path(yaml.safe_load(open(cfg))["dump_dir"])


def branch_cfgs(main_cfg):
    """Branch configs for a finished main run, generated exactly once across pods."""
    main_cfg = Path(main_cfg)
    dump = dump_of(main_cfg)
    ready = dump / "BRANCHES_READY"
    if not ready.exists():
        if claim(dump / "BRANCHING"):
            paths = branch_from_main(main_cfg)
            ready.write_text("\n".join(map(str, paths)) + "\n")
        else:
            for _ in range(120):
                if ready.exists():
                    break
                time.sleep(1)
    return [Path(p) for p in ready.read_text().split()] if ready.exists() else []


class Queue:
    """Claimable work, cached in memory so shared storage is only stat'ed for state that can change."""

    def __init__(self, mains):
        self.mains = mains
        self.lock = threading.Lock()
        self.main_state = {m: None for m in mains}   # None | "mine" | "other" | "done" | "failed"
        self.branches = {}                           # main -> [branch cfgs not yet taken]

    def _refresh(self, m):
        md = dump_of(m)
        if (md / "DONE").exists():
            self.main_state[m] = "done"
            self.branches[m] = [b for b in branch_cfgs(m)]
        elif (md / "FAILED").exists():
            self.main_state[m] = "failed"

    def next_job(self):
        with self.lock:
            for m in self.mains:
                for b in list(self.branches.get(m, [])):
                    self.branches[m].remove(b)
                    bd = dump_of(b)
                    if not (bd / "DONE").exists() and claim(bd.parent / f"{bd.name}.CLAIM"):
                        return "branch", b
            for m in self.mains:
                if self.main_state[m] is None:
                    md = dump_of(m)
                    md.mkdir(parents=True, exist_ok=True)
                    self._refresh(m)
                    if self.main_state[m] is None:
                        if claim(md / "CLAIM"):
                            self.main_state[m] = "mine"
                            return "main", m
                        self.main_state[m] = "other"
        return None, None

    def finished_main(self, m):
        with self.lock:
            self._refresh(m)

    def poll_others(self):
        """True while another node still owns mains whose branches may become claimable."""
        with self.lock:
            others = [m for m, s in self.main_state.items() if s in ("other", "mine")]
            for m in others:
                if self.main_state[m] == "other":
                    self._refresh(m)
            return any(s in ("other", "mine") for s in self.main_state.values()) or \
                any(self.branches.values())


def run(kind, cfg, gpu, log_dir):
    dump = dump_of(cfg)
    name = Path(cfg).stem if kind == "branch" else f"{Path(cfg).parent.name}_{Path(cfg).stem}"
    env = single_gpu_env(gpu)
    env["WANDB_MODE"] = "disabled"
    env["PYTHONUNBUFFERED"] = "1"
    logf = Path(log_dir) / f"{dump.parent.parent.name}_{name}.log"
    t0 = time.time()
    with open(logf, "w") as f:
        rc = subprocess.run(["python", "-m", "apps.main.train", f"config={cfg}"], cwd=str(LINGUA),
                            env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        (dump / "FAILED").write_text(f"rc={rc} {logf}\n")
        return f"FAILED rc={rc}"
    (dump / "DONE").write_text("ok\n")
    if kind == "branch":
        for c in (dump / "checkpoints").iterdir():
            if not c.is_symlink():
                shutil.rmtree(c, ignore_errors=True)
    return f"done {time.time() - t0:.0f}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", type=Path, required=True, help="dir with order.txt + per-run yamls")
    ap.add_argument("--order", default="order.txt", help="file in --configs listing mains by priority")
    ap.add_argument("--gpus", type=int, default=0)
    args = ap.parse_args()
    mains = [args.configs / l for l in (args.configs / args.order).read_text().split()]
    log_dir = args.configs.parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    q = Queue(mains)
    ngpu = args.gpus or gpu_count()
    print(f"{HOST}: {len(mains)} configs, {ngpu} GPUs", flush=True)

    def worker(gpu):
        while True:
            kind, cfg = q.next_job()
            if kind is None:
                if not q.poll_others():
                    return
                time.sleep(60)  # another node's mains may finish and free up branches
                continue
            status = run(kind, cfg, gpu, log_dir)
            if kind == "main":
                q.finished_main(cfg)
            print(f"{time.strftime('%H:%M:%S')} [{HOST} gpu{gpu}] {kind} {cfg.relative_to(args.configs)}: {status}",
                  flush=True)

    threads = [threading.Thread(target=worker, args=(g,)) for g in range(ngpu)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"=== {HOST} PAPER PROTOCOL DONE {time.strftime('%Y-%m-%d %H:%M:%S')} ===", flush=True)


if __name__ == "__main__":
    main()
