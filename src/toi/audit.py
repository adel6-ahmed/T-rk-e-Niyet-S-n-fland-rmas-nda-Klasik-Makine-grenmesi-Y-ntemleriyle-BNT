"""Dataset audit: label support per partition, taxonomy, cross-split duplicates."""
from __future__ import annotations

from collections import Counter, defaultdict

from .data import PARTITIONS, Example, norm_for_dedup, taxonomy


def audit(examples: list[Example]) -> dict:
    tax = taxonomy(examples)
    sizes = Counter(e.partition for e in examples)
    support: dict[str, Counter] = {p: Counter() for p in PARTITIONS}
    for e in examples:
        support[e.partition][e.intent] += 1
    all_intents = sorted(i for v in tax.values() for i in v)

    missing = {p: [i for i in all_intents if support[p][i] == 0] for p in PARTITIONS}

    # duplicates (after Turkish-aware normalisation)
    by_text: dict[str, list[Example]] = defaultdict(list)
    for e in examples:
        by_text[norm_for_dedup(e.utt)].append(e)
    cross_split = []
    conflicting_labels = []
    within_split_dups = 0
    for text, group in by_text.items():
        parts = {g.partition for g in group}
        intents = {g.intent for g in group}
        if len(parts) > 1:
            cross_split.append({"text": text, "partitions": sorted(parts), "intents": sorted(intents)})
        if len(intents) > 1:
            conflicting_labels.append({"text": text, "intents": sorted(intents), "partitions": sorted(parts)})
        within_split_dups += sum(c - 1 for c in Counter(g.partition for g in group).values() if c > 1)

    test_ids_in_train_text = sum(
        1
        for e in examples
        if e.partition == "test" and any(g.partition == "train" for g in by_text[norm_for_dedup(e.utt)])
    )

    return {
        "n_examples": len(examples),
        "partition_sizes": {p: sizes[p] for p in PARTITIONS},
        "n_scenarios": len(tax),
        "n_intents": len(all_intents),
        "taxonomy": tax,
        "scenario_sizes": {s: len(v) for s, v in tax.items()},
        "intent_support": {i: {p: support[p][i] for p in PARTITIONS} for i in all_intents},
        "intents_missing_in": missing,
        "cross_split_duplicate_texts": len(cross_split),
        "test_utterances_with_text_in_train": test_ids_in_train_text,
        "within_split_duplicates": within_split_dups,
        "texts_with_conflicting_labels": len(conflicting_labels),
        "examples_cross_split": cross_split[:20],
        "examples_conflicting": conflicting_labels[:20],
    }
