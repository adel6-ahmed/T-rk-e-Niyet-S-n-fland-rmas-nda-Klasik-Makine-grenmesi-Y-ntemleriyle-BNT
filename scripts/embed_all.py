"""Compute frozen embeddings for all 16,521 tr-TR utterances (row order = data/tr-TR.jsonl order).

Usage:  python scripts/embed_all.py [--encoders e5 labse] [--limit N]
Output: data/embeddings/<encoder>.npy, data/embeddings/ids.json, data/embeddings/meta.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from toi.data import load_examples  # noqa: E402
from toi.embed import ENCODERS, encode  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoders", nargs="*", default=list(ENCODERS))
    ap.add_argument("--limit", type=int, default=None, help="encode only the first N (testing)")
    ap.add_argument("--out", default="data/embeddings")
    args = ap.parse_args()

    ex = load_examples(ROOT / "data" / "tr-TR.jsonl")[: args.limit]
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "ids.json").write_text(json.dumps([e.id for e in ex]))
    meta_path = out / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    for enc in args.encoders:
        t = time.time()
        X, rev = encode([e.utt for e in ex], enc)
        np.save(out / f"{enc}.npy", X)
        meta[enc] = {**ENCODERS[enc], "revision": rev, "shape": list(X.shape),
                     "seconds": round(time.time() - t, 1), "n": len(ex)}
        print(enc, X.shape, rev, f"{time.time() - t:.0f}s", flush=True)
    meta_path.write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
