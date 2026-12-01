"""Download the RSSL figures the digitizers read, from arXiv 2608.11859v2, and check them against the files our
numbers were read from.

The arXiv source tarball (https://arxiv.org/src/2608.11859v2) ships the figures as PDFs only. The SVGs the
digitizers parse are the ones arXiv's HTML rendering of v2 serves next to the paper
(https://arxiv.org/html/2608.11859v2/<name>.svg); converting the PDFs locally (e.g. pdftocairo -svg) gives a
different SVG structure that the digitizers do not read. So this script fetches the HTML SVGs, verifies each against
the SHA-256 of the copy we digitized, and with --source also downloads the source tarball and extracts the matching
PDFs (the vector originals) for reference.

    python apps/proxy/digitize/fetch_rssl_svgs.py [--out apps/proxy/digitize/svgs] [--source]
    python apps/proxy/digitize/digitize_prepost.py --fig21 apps/proxy/digitize/svgs/prenorm-vs-postnorm-compute-optimal-scaling.svg
    python apps/proxy/digitize/digitize_ladder.py apps/proxy/digitize/svgs
"""
import argparse
import hashlib
import io
import sys
import tarfile
import urllib.request
from pathlib import Path

VERSION = "2608.11859v2"
HTML = f"https://arxiv.org/html/{VERSION}"
SOURCE = f"https://arxiv.org/src/{VERSION}"
SVGS = {
    "prenorm-vs-postnorm-compute-optimal-scaling.svg": "d1742b61f1742039112509efc3fb5a001695849f50c992a7361d0c34b18e0bf2",
    "comparing-best-practices.svg": "2f460a4d77e010ebb3c2b10a9f5058bdb94ca8374e3c4df52974ba26526e636b",
    "the-importance-of-hyperparameter-tuning.svg": "0f75b0a777ffcfe59e9ac8a6bddeccdf41c83f0133662e8c2751e165f4bc2387",
    "validating-the-scaling-law.svg": "f9cb3fca1b1d841ae0ff23cfddcaedf5d4d77a8518edfbf62c695749531bfa4d",
}
PDFS = {
    "figures/prenorm-vs-postnorm-compute-optimal-scaling.pdf": "057e73def22a1b785b28e4b654103c842846c83a9c385f817469fb6650156c87",
    "figures/comparing-best-practices.pdf": "0f9dd3a3d76a5a4cadec6165bb17faa1bbe633c8a4cb8eab589f4f21d81e9d13",
    "figures/the-importance-of-hyperparameter-tuning.pdf": "6b88181fc7ca95b362ae7f597b9a7af7a221864008794b077fbe1ab75bc4894b",
    "figures/validating-the-scaling-law.pdf": "d6e608627ea0f563a1ca188f9590bd5442acfc5dfebace5471d5d098e2ff7315",
}


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "rssl-figure-fetch/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def check(name, data, want):
    got = hashlib.sha256(data).hexdigest()
    ok = got == want
    print(f"{'ok      ' if ok else 'MISMATCH'} {name} ({len(data):,} bytes, sha256 {got[:12]})")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "svgs")
    ap.add_argument("--source", action="store_true", help="also fetch the source tarball and extract the figure PDFs")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ok = True
    for name, sha in SVGS.items():
        data = get(f"{HTML}/{name}")
        (args.out / name).write_bytes(data)
        ok &= check(name, data, sha)
    if args.source:
        with tarfile.open(fileobj=io.BytesIO(get(SOURCE)), mode="r:gz") as tar:
            for name, sha in PDFS.items():
                data = tar.extractfile(tar.getmember(name)).read()
                (args.out / Path(name).name).write_bytes(data)
                ok &= check(name, data, sha)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
