"""Fine-tuned BERTurk on frozen splits (GPU). Resumable: finished (split, seed) pairs are skipped.

Usage:
  python scripts/berturk_run.py --set ref18 --seeds 0 1 2     # 3 splits per cell, pre-fixed (s00-s02)
  python scripts/berturk_run.py --set all60 --seeds 0
  python scripts/berturk_run.py --only R1_k75_s00 --seeds 0 --epochs 1   # quick test
Output: outputs/berturk/metrics.csv, per_unknown_intent.csv, predictions/
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from toi.data import load_examples, norm_for_dedup  # noqa: E402
from toi.evaluate import conformal_pvalues, evaluate  # noqa: E402
from toi.finetune import train_and_score  # noqa: E402

ALPHA = 0.05
REF18 = [f"{r}_k{k}_s{i:02d}" for r in ("R1", "R2", "R3") for k in (50, 75) for i in range(3)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["ref18", "all60"], default="ref18")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0])
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--out", default="outputs/berturk")
    args = ap.parse_args()

    out = ROOT / args.out
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    data = pd.DataFrame([e.__dict__ for e in load_examples(ROOT / "data" / "tr-TR.jsonl")])
    train_texts = set(data.loc[data.partition == "train", "utt"].map(norm_for_dedup))
    data["dup_in_train"] = (data.partition == "test") & data.utt.map(norm_for_dedup).isin(train_texts)
    specs = json.loads((ROOT / "outputs" / "phase1" / "splits.json").read_text(encoding="utf-8"))
    wanted = set(args.only) if args.only else (set(REF18) if args.set == "ref18" else {s["split_id"] for s in specs})
    specs = [s for s in specs if s["split_id"] in wanted]

    mpath, upath = out / "metrics.csv", out / "per_unknown_intent.csv"
    done = set()
    if mpath.exists():
        prev = pd.read_csv(mpath)
        done = set(zip(prev.split_id, prev.seed))
    jobs = [(s, seed) for seed in args.seeds for s in specs if (s["split_id"], seed) not in done]
    print(f"{len(jobs)} runs to do ({len(done)} already done)", flush=True)

    for n, (spec, seed) in enumerate(jobs, 1):
        t0 = time.time()
        known, unknown = set(spec["known_intents"]), set(spec["unknown_intents"])
        tr = data[(data.partition == "train") & data.intent.isin(known)]
        cal = data[(data.partition == "dev") & data.intent.isin(known)]
        te = data[data.partition == "test"]
        print(f"[{n}/{len(jobs)}] {spec['split_id']} seed {seed}", flush=True)
        _, res, info = train_and_score(tr.utt.tolist(), tr.intent.tolist(),
                                       {"cal": cal.utt.tolist(), "test": te.utt.tolist()}, seed=seed, epochs=args.epochs)
        _, s_cal = res["cal"]
        pred, s_te = res["test"]
        pv = conformal_pvalues(s_cal, s_te)
        y = te.intent.to_numpy(dtype=object)
        r = evaluate(y, pred, s_te, pv, unknown, ALPHA)
        nd = ~te.dup_in_train.to_numpy()
        r_nd = evaluate(y[nd], pred[nd], s_te[nd], pv[nd], unknown, ALPHA)
        per_unk = r.pop("per_unknown_intent")
        row = {k: spec[k] for k in ("split_id", "regime", "known_ratio")}
        row.update({"pipeline": "berturk_ft", "seed": seed, "n_cal": len(s_cal), **info, **r})
        row.update({f"nodup_{k}": v for k, v in r_nd.items() if k in
                    ("unknown_macro_recall", "known_acceptance", "known_macro_f1", "auroc", "oscr")})
        row["wall_seconds"] = round(time.time() - t0, 1)
        pd.DataFrame([row]).to_csv(mpath, mode="a", header=not mpath.exists(), index=False)
        pd.DataFrame([{"split_id": spec["split_id"], "pipeline": "berturk_ft", "seed": seed, "intent": u, **v}
                      for u, v in per_unk.items()]).to_csv(upath, mode="a", header=not upath.exists(), index=False)
        tag = f"{spec['split_id']}__berturk_ft__seed{seed}"
        pd.DataFrame({"id": te.id.to_numpy(), "intent": y, "is_unknown": te.intent.isin(unknown).to_numpy(),
                      "pred_known": pred, "score": s_te, "pvalue": pv, "dup_in_train": te.dup_in_train.to_numpy()}
                     ).to_csv(out / "predictions" / f"{tag}.csv.gz", index=False)
        np.save(out / "predictions" / f"{tag}__cal.npy", s_cal)
        print(f"  unknown_macro_recall {r['unknown_macro_recall']:.3f}  known_acc {r['known_acceptance']:.3f}  "
              f"auroc {r['auroc']:.3f}  closed_acc {r['closed_set_acc_known']:.3f}  ({row['wall_seconds']:.0f}s)",
              flush=True)


if __name__ == "__main__":
    main()
