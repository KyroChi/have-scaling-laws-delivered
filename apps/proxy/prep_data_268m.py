"""Extend the FineWeb-Edu training data for the 268M rung without changing the validation set.

The 4M-134M rungs train on fineweb_edu_6bt_shuffled (FineWeb-Edu sample/10BT files 000-007,
~6.0B p50k tokens) and are scored on its fineweb_edu_6bt.val.jsonl. 268M at the nominal budget
needs 10.7B tokens. This builds fineweb_edu_268m_shuffled:

  chunk.00 = the existing 6bt chunk (unchanged, first) + new documents (shuffled), where the new
             documents come from sample/10BT files 008-013 and the first sample/100BT files, minus
             any document id already in the 6bt chunk or its validation file, deduped among themselves
  val      = the existing 6bt validation file, copied byte-for-byte

    python apps/proxy/prep_data_268m.py --data-root runs/data
"""
import argparse
import json
import os
import random
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

OLD = "fineweb_edu_6bt_shuffled"
NEW = "fineweb_edu_268m_shuffled"
PATTERNS = [f"sample/10BT/0{i:02d}_*.parquet" for i in range(8, 14)] + \
           [f"sample/100BT/000_0000{i}.parquet" for i in range(2)]
TOKENS_PER_BYTE = 0.198  # p50k tokens per JSONL byte, measured on the 6bt chunk


def ids_of(path):
    ids = set()
    with open(path, "rb") as f:
        for line in f:
            i = line.rfind(b'"id":"')
            ids.add(line[i + 6:line.index(b'"', i + 6)])
    return ids


def read_parquet(path):
    t = pq.read_table(path).to_pylist()
    out = []
    for r in t:
        meta = {k: v for k, v in r.items() if k not in ("text", "id")}
        out.append((r["id"].encode(), json.dumps({"text": r["text"], "id": r["id"], "metadata": meta},
                                                 ensure_ascii=False).encode() + b"\n"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--target-tokens", type=float, default=10.9e9)
    args = ap.parse_args()
    old_dir, new_dir, raw = args.data_root / OLD, args.data_root / NEW, args.data_root / "raw_268m"
    old_chunk, old_val = old_dir / "fineweb_edu_6bt.chunk.00.jsonl", old_dir / "fineweb_edu_6bt.val.jsonl"

    snapshot_download("HuggingFaceFW/fineweb-edu", repo_type="dataset", local_dir=raw, allow_patterns=PATTERNS)
    files = sorted(str(p) for p in raw.rglob("*.parquet"))
    print(f"downloaded {len(files)} parquet files", flush=True)

    seen = ids_of(old_chunk) | ids_of(old_val)
    print(f"existing ids (train + val): {len(seen):,}", flush=True)

    with ProcessPoolExecutor(len(files)) as ex:
        docs = [d for part in ex.map(read_parquet, files) for d in part]
    new, dup = [], 0
    for i, line in docs:
        if i in seen:
            dup += 1
            continue
        seen.add(i)
        new.append(line)
    random.Random(42).shuffle(new)
    new_bytes = sum(map(len, new))
    old_tokens = os.path.getsize(old_chunk) * TOKENS_PER_BYTE
    total = old_tokens + new_bytes * TOKENS_PER_BYTE
    print(f"new docs {len(new):,} (dropped {dup:,} already seen); est. tokens: old {old_tokens / 1e9:.2f}B "
          f"+ new {new_bytes * TOKENS_PER_BYTE / 1e9:.2f}B = {total / 1e9:.2f}B", flush=True)
    if total < args.target_tokens:
        raise SystemExit(f"only {total / 1e9:.2f}B tokens < target {args.target_tokens / 1e9:.2f}B; add files")

    new_dir.mkdir(parents=True, exist_ok=True)
    with open(new_dir / "fineweb_edu_268m.chunk.00.jsonl", "wb") as out:
        with open(old_chunk, "rb") as f:
            shutil.copyfileobj(f, out, 64 << 20)
        out.writelines(new)
    shutil.copyfile(old_val, new_dir / "fineweb_edu_268m.val.jsonl")
    print(f"wrote {new_dir}", flush=True)


if __name__ == "__main__":
    main()
