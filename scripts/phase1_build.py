"""Phase 1: extract tr-TR, audit it, generate and freeze split manifests.

Usage:
    python scripts/phase1_build.py --tarball data/raw/amazon-massive-dataset-1.1.tar.gz
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toi.audit import audit  # noqa: E402
from toi.data import extract_locale, load_examples, sha256, taxonomy  # noqa: E402
from toi.splits import check_spec, generate_cell  # noqa: E402

REGIMES = ("R1", "R2", "R3")
RATIOS = (0.50, 0.75)
N_SPLITS = 10
BASE_SEED = 20261124


def cell_seed(regime: str, ratio: float) -> int:
    return BASE_SEED + 100 * REGIMES.index(regime) + int(ratio * 100)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tarball", type=Path, required=True)
    args = ap.parse_args()

    out = ROOT / "outputs" / "phase1"
    out.mkdir(parents=True, exist_ok=True)
    jsonl = extract_locale(args.tarball, ROOT / "data" / "tr-TR.jsonl")
    examples = load_examples(jsonl)
    tax = taxonomy(examples)

    rep = audit(examples)
    rep["source"] = {
        "tarball": args.tarball.name,
        "tarball_sha256": sha256(args.tarball),
        "jsonl_sha256": sha256(jsonl),
    }
    (out / "audit.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")

    sup = rep["intent_support"]
    manifests = []
    for regime in REGIMES:
        for ratio in RATIOS:
            specs = generate_cell(tax, regime, ratio, N_SPLITS, cell_seed(regime, ratio))
            for spec in specs:
                check_spec(tax, spec)
                unk = set(spec["unknown_intents"])
                for p in ("train", "dev", "test"):
                    spec[f"n_{p}_known"] = sum(v[p] for i, v in sup.items() if i not in unk)
                    spec[f"n_{p}_unknown"] = sum(v[p] for i, v in sup.items() if i in unk)
                spec["unknown_test_prevalence"] = round(
                    spec["n_test_unknown"] / (spec["n_test_known"] + spec["n_test_unknown"]), 4
                )
                spec["unknown_intents_without_test_support"] = [i for i in unk if sup[i]["test"] == 0]
                manifests.append(spec)
    (out / "splits.json").write_text(json.dumps(manifests, ensure_ascii=False, indent=2), encoding="utf-8")

    # human-readable summary
    lines = ["# Phase 1 summary", ""]
    lines.append(f"- examples: {rep['n_examples']}  partitions: {rep['partition_sizes']}")
    lines.append(f"- scenarios: {rep['n_scenarios']}  intents: {rep['n_intents']}")
    lines.append(f"- scenario sizes: {rep['scenario_sizes']}")
    lines.append(f"- intents missing per partition: {rep['intents_missing_in']}")
    lines.append(
        f"- cross-split duplicate texts: {rep['cross_split_duplicate_texts']}; "
        f"test utterances whose text is in train: {rep['test_utterances_with_text_in_train']}; "
        f"conflicting-label texts: {rep['texts_with_conflicting_labels']}"
    )
    lines.append("")
    lines.append("| cell | #splits | feasible sets | test unknown prevalence (min–max) | train known (min–max) |")
    lines.append("|---|---|---|---|---|")
    for regime in REGIMES:
        for ratio in RATIOS:
            cell = [m for m in manifests if m["regime"] == regime and m["known_ratio"] == ratio]
            prev = [m["unknown_test_prevalence"] for m in cell]
            trk = [m["n_train_known"] for m in cell]
            lines.append(
                f"| {regime} k{int(ratio*100)} | {len(cell)} | {cell[0]['n_feasible_sets']:,} | "
                f"{min(prev):.3f}–{max(prev):.3f} | {min(trk)}–{max(trk)} |"
            )
    lines.append("")
    lines.append("Unknown-intent coverage (how many splits each intent is unknown in, all cells):")
    cov = Counter(i for m in manifests for i in m["unknown_intents"])
    lines.append(", ".join(f"{i}:{cov.get(i, 0)}" for v in tax.values() for i in v))
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
