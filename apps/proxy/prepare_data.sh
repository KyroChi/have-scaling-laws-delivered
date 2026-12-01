#!/usr/bin/env bash
# The one data recipe for every experiment. Run once, from anywhere, before any driver.
#
#   1. tokenizer   tokenizers/p50k_base.tiktoken (raw tiktoken BPE file)
#   2. 6bt split   runs/data/fineweb_edu_6bt_shuffled/  FineWeb-Edu sample/10BT files 000-007 (~6.0B p50k tokens),
#                  shuffled into one chunk with terashuf (SEED=42); the first 10,000 lines become the validation
#                  file fineweb_edu_6bt.val.jsonl. Every rung from 4M to 134M, and the Lourie protocol, trains on it.
#   3. 268M split  runs/data/fineweb_edu_268m_shuffled/  the 6bt chunk unchanged, then sample/10BT 008-013 and
#                  sample/100BT 000_00000-1 (deduped by document id against the 6bt chunk + val), ~10.9B tokens;
#                  the validation file is the 6bt one, copied byte-for-byte. Only the 268M rung uses it.
#
# Disk (at 0.198 p50k tokens per JSONL byte): the shuffled 6bt chunk is ~30 GB and the 268M chunk ~55 GB, plus the
# raw parquet and unshuffled JSONL each step leaves next to them (delete after). Skip 3 with SKIP_268M=1.
# MEMORY is terashuf's buffer in GB (default 48); lower it on a small machine.
#
# Not bit-reproducible across machines: terashuf is seeded, but its input order comes from `find` over the
# downloaded files, which depends on the filesystem. The document set is identical; the order and so the
# 10,000-line validation file can differ. Expect run-to-run differences at the seed-noise level (~2 mBPC at 4M).
set -euo pipefail
LINGUA="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$LINGUA"
[ -f .venv/bin/activate ] && source .venv/bin/activate
DATA="${PROXY_ROOT:-runs}/data"
TOK="${TOKENIZER_DIR:-tokenizers}"
mkdir -p "$DATA" "$TOK"

[ -f "$TOK/p50k_base.tiktoken" ] || python setup/download_tokenizer.py p50k_base "$TOK"

if [ ! -f "$DATA/fineweb_edu_6bt_shuffled/fineweb_edu_6bt.val.jsonl" ]; then
  python setup/download_prepare_hf_data.py fineweb_edu_6bt "${MEMORY:-48}" --data_dir "$DATA" --seed 42 --nchunks 1
fi

if [ -z "${SKIP_268M:-}" ] && [ ! -f "$DATA/fineweb_edu_268m_shuffled/fineweb_edu_268m.chunk.00.jsonl" ]; then
  python apps/proxy/prep_data_268m.py --data-root "$DATA"
fi
ls -la "$DATA"/*_shuffled/
