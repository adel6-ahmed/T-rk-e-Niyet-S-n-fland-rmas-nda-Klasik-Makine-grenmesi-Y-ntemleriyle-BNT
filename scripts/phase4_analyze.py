"""Phase 4 analysis: paired effect of sibling exposure on the SAME target's recall (same test utterances).

Delta_sib  = recall_B - recall_A   (adding one known sibling)
Delta_sham = recall_C - recall_A   (adding an unrelated, count-matched known intent)
Effect     = Delta_sib - Delta_sham = recall_B - recall_C

Inference unit = target scenario: deltas are averaged within target scenario first, then a cluster
bootstrap over target scenarios (pairs kept together) gives 95% CIs. Also reported: sign counts, and the
same estimate without count-mismatch-flagged pairs.
Inputs: outputs/phase2/per_unknown_intent.csv (arm A = base R2 split), outputs/phase4/runs/per_unknown_intent.csv
Output: outputs/phase4/paired_targets.csv, outputs/phase4/paired_summary.csv
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
B_BOOT = 5000


def cluster_boot(df, col, rng):
    g = df.groupby("target_scenario")[col].mean()
    vals = g.to_numpy()
    if len(vals) < 2:
        return float(vals.mean()), np.nan, np.nan
    boots = rng.choice(vals, size=(B_BOOT, len(vals)), replace=True).mean(1)
    return float(vals.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def main():
    pairs = pd.DataFrame(json.loads((ROOT / "outputs/phase4/pairs.json").read_text(encoding="utf-8")))
    # arm A = base R2 split; per-pipeline results live in phase2 (TF-IDF/LSA), phase2_e5, and phase2_e5b
    # (e5b overrides e5 for the pipelines it re-ran with widened grids, mirroring make_paper_assets.py)
    base = pd.read_csv(ROOT / "outputs/phase2/per_unknown_intent.csv")
    for sub in ("phase2_e5", "phase2_e5b"):
        p = ROOT / "outputs" / sub / "per_unknown_intent.csv"
        if p.exists():
            extra = pd.read_csv(p)
            base = pd.concat([base[~base.pipeline.isin(extra.pipeline.unique())], extra], ignore_index=True)
    arms = pd.read_csv(ROOT / "outputs/phase4/runs/per_unknown_intent.csv")
    arms["pair_id"] = arms.split_id.str.rsplit("_", n=1).str[0]
    arms["arm"] = arms.split_id.str.rsplit("_", n=1).str[1]

    rows = []
    for _, p in pairs.iterrows():
        for pipe in sorted(arms.pipeline.unique()):
            a = base[(base.split_id == p.base_split) & (base.pipeline == pipe) & (base.intent == p.target)]
            b = arms[(arms.pair_id == p.pair_id) & (arms.arm == "B") & (arms.pipeline == pipe) & (arms.intent == p.target)]
            c = arms[(arms.pair_id == p.pair_id) & (arms.arm == "C") & (arms.pipeline == pipe) & (arms.intent == p.target)]
            if len(a) != 1 or len(b) != 1 or len(c) != 1:
                continue
            assert a.n.iloc[0] == b.n.iloc[0] == c.n.iloc[0]
            rows.append({"pair_id": p.pair_id, "known_ratio": p.known_ratio, "pipeline": pipe, "target": p.target,
                         "target_scenario": p.target_scenario, "n_test": int(a.n.iloc[0]),
                         "flag_count_mismatch": p.flag_count_mismatch,
                         "recall_A": a.recall.iloc[0], "recall_B": b.recall.iloc[0], "recall_C": c.recall.iloc[0]})
    t = pd.DataFrame(rows)
    t["d_sib"] = t.recall_B - t.recall_A
    t["d_sham"] = t.recall_C - t.recall_A
    t["effect"] = t.recall_B - t.recall_C
    t.to_csv(ROOT / "outputs/phase4/paired_targets.csv", index=False)

    rng = np.random.default_rng(0)
    out = []
    for (ratio, pipe), g in t.groupby(["known_ratio", "pipeline"]):
        for subset, gg in (("all", g), ("no_flag", g[~g.flag_count_mismatch])):
            r = {"known_ratio": ratio, "pipeline": pipe, "subset": subset, "n_pairs": len(gg),
                 "n_scenarios": gg.target_scenario.nunique(),
                 "mean_recall_A": gg.recall_A.mean(), "mean_recall_B": gg.recall_B.mean(),
                 "mean_recall_C": gg.recall_C.mean(),
                 "n_effect_neg": int((gg.effect < 0).sum()), "n_effect_pos": int((gg.effect > 0).sum())}
            for col in ("d_sib", "d_sham", "effect"):
                m, lo, hi = cluster_boot(gg, col, rng)
                r.update({col: m, f"{col}_lo": lo, f"{col}_hi": hi})
            out.append(r)
    s = pd.DataFrame(out)
    s.to_csv(ROOT / "outputs/phase4/paired_summary.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(s[s.subset == "all"][["known_ratio", "pipeline", "n_pairs", "n_scenarios", "mean_recall_A",
                                    "mean_recall_B", "mean_recall_C", "d_sib", "d_sham", "effect", "effect_lo",
                                    "effect_hi", "n_effect_neg", "n_effect_pos"]].round(3).to_string(index=False))
        print("\nwithout count-mismatch pairs:")
        print(s[s.subset == "no_flag"][["known_ratio", "pipeline", "n_pairs", "effect", "effect_lo", "effect_hi"]]
              .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
