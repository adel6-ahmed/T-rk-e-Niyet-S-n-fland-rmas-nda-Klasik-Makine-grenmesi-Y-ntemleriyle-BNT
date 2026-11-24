"""Phase 4: build the paired sibling-exposure design (fixed before any paired result is seen).

For a target intent t inside a held-out scenario S of an R2 (scenario-holdout) base split:
  A  base   : the R2 split itself (t unknown, every intent of S unknown).
  B  sibling: one sibling s in S (s != t) moves unknown -> known; to keep K fixed, one known intent d from
              another scenario moves known -> unknown (d's scenario keeps >= 1 known intent).
  C  sham   : identical bookkeeping, but the intent moved unknown -> known (s') comes from a DIFFERENT
              held-out scenario S' != S, so t still has no known sibling.
s' and d are matched to s on official train count (closest; |diff| > 20% is flagged, not excluded).
Measured quantity: unknown recall of t on t's own test utterances (identical across A/B/C).

Eligibility of t: test support >= 5; S has >= 2 intents; base split holds out >= 2 scenarios (for C).
Selection: up to 20 targets per ratio, round-robin over scenarios so as many scenarios as possible are covered,
deterministic given SEED.

Output: outputs/phase4/pairs.json (design) and outputs/phase4/arm_splits.json (B and C arms in the
splits.json format, consumable by phase2_run.py --splits-file).
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 4242
N_PER_RATIO = 20
MIN_TEST = 5


def main():
    audit = json.loads((ROOT / "outputs/phase1/audit.json").read_text(encoding="utf-8"))
    specs = json.loads((ROOT / "outputs/phase1/splits.json").read_text(encoding="utf-8"))
    tax = audit["taxonomy"]
    scen_of = {i: s for s, ints in tax.items() for i in ints}
    sup = audit["intent_support"]
    ntr = {i: v["train"] for i, v in sup.items()}
    rng = random.Random(SEED)

    pairs, arms = [], []
    for ratio in (0.5, 0.75):
        base = [s for s in specs if s["regime"] == "R2" and s["known_ratio"] == ratio and len(s["heldout_scenarios"]) >= 2]
        # candidates grouped by target scenario
        cands = defaultdict(list)
        for b in base:
            for S in b["heldout_scenarios"]:
                if len(tax[S]) < 2:
                    continue
                for t in tax[S]:
                    if sup[t]["test"] >= MIN_TEST:
                        cands[S].append((b, t))
        for S in cands:
            rng.shuffle(cands[S])
        order = sorted(cands)
        rng.shuffle(order)
        chosen, used = [], set()
        while len(chosen) < N_PER_RATIO and any(cands[S] for S in order):
            for S in order:
                while cands[S]:
                    b, t = cands[S].pop()
                    if (b["split_id"], t) in used:
                        continue
                    design = make_design(b, t, S, tax, scen_of, ntr, rng)
                    if design:
                        used.add((b["split_id"], t))
                        chosen.append(design)
                        break
                if len(chosen) >= N_PER_RATIO:
                    break
        for k, d in enumerate(chosen):
            pid = f"P_k{int(ratio * 100)}_{k:02d}"
            d["pair_id"] = pid
            d["known_ratio"] = ratio
            pairs.append(d)
            for arm in ("B", "C"):
                known = set(d["base_known"]) - {d["d"]} | {d[f"in_{arm}"]}
                unknown = set(d["base_unknown"]) - {d[f"in_{arm}"]} | {d["d"]}
                arms.append({"split_id": f"{pid}_{arm}", "regime": f"P{arm}", "known_ratio": ratio, "seed": SEED,
                             "n_feasible_sets": None, "known_intents": sorted(known),
                             "unknown_intents": sorted(unknown), "heldout_scenarios": [], "pair_id": pid,
                             "target": d["target"]})

    out = ROOT / "outputs/phase4"
    out.mkdir(parents=True, exist_ok=True)
    slim = [{k: v for k, v in d.items() if k not in ("base_known", "base_unknown")} for d in pairs]
    (out / "pairs.json").write_text(json.dumps(slim, indent=2), encoding="utf-8")
    (out / "arm_splits.json").write_text(json.dumps(arms, indent=2), encoding="utf-8")
    for ratio in (0.5, 0.75):
        ps = [d for d in slim if d["known_ratio"] == ratio]
        print(f"ratio {ratio}: {len(ps)} pairs, target scenarios {sorted({d['target_scenario'] for d in ps})}, "
              f"flagged count mismatch: {sum(d['flag_count_mismatch'] for d in ps)}")
    for d in slim[:3]:
        print(d)


def make_design(b, t, S, tax, scen_of, ntr, rng):
    known, unknown = set(b["known_intents"]), set(b["unknown_intents"])
    sibs = [s for s in tax[S] if s != t]
    s = rng.choice(sorted(sibs))
    others = [S2 for S2 in b["heldout_scenarios"] if S2 != S]
    sham_pool = [i for S2 in others for i in tax[S2]]
    if not sham_pool:
        return None
    s_sham = min(sorted(sham_pool), key=lambda i: abs(ntr[i] - ntr[s]))
    # d: a known intent whose scenario keeps >= 1 other known intent
    d_pool = [i for i in sorted(known) if sum(1 for j in tax[scen_of[i]] if j in known and j != i) >= 1]
    if not d_pool:
        return None
    d = min(d_pool, key=lambda i: abs(ntr[i] - ntr[s]))

    def rel(a, b_):
        return abs(ntr[a] - ntr[b_]) / max(ntr[b_], 1)

    return {
        "base_split": b["split_id"], "target": t, "target_scenario": S,
        "in_B": s, "in_C": s_sham, "d": d, "d_scenario": scen_of[d], "sham_scenario": scen_of[s_sham],
        "train_count": {"s": ntr[s], "s_sham": ntr[s_sham], "d": ntr[d]},
        "flag_count_mismatch": bool(rel(s_sham, s) > 0.2 or rel(d, s) > 0.2),
        "base_known": sorted(known), "base_unknown": sorted(unknown),
    }


if __name__ == "__main__":
    main()
