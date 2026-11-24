"""Phase 2: run the six pipelines on the frozen splits.

Per split:
  1. hyper-parameters chosen by 3-fold stratified CV on KNOWN official train (closed-set macro-F1);
     every vectoriser / SVD is fitted inside the training fold.
  2. refit on all known train; scores on known dev -> conformal calibration set.
  3. official test: open-set prediction at alpha = 0.05 (target 95% known acceptance).

Usage:
  python scripts/phase2_run.py                       # all 60 splits
  python scripts/phase2_run.py --only R1_k75_s00 R2_k50_s00 --n-jobs 2
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from toi.data import load_examples, norm_for_dedup  # noqa: E402
from toi.evaluate import conformal_pvalues, evaluate  # noqa: E402
from toi.models import LSA, PIPELINES, Embedding, char_vectorizer, word_vectorizer  # noqa: E402

SVD_DIM = 256  # fixed a priori by scripts/choose_svd_dim.py (train-only CV)
ALPHA = 0.05
CV_FOLDS = 3
CV_SEED = 0


EMB: dict[str, np.ndarray] = {}  # encoder -> (n_rows, d) matrix aligned with data rows


def make_features(kind: str):
    if kind == "lsa":
        return LSA(SVD_DIM)
    if kind == "e5":
        return Embedding(EMB["e5"])
    if kind == "e5p":
        return Embedding(EMB["e5"], pca_dim=SVD_DIM)
    return char_vectorizer() if kind == "char" else word_vectorizer()


def fit_transform(feat, rows_fit, *rows_other):
    """rows_* are integer row indices into DATA_TEXT / EMB matrices."""
    if isinstance(feat, Embedding):
        feat.fit(rows_fit)
        return [feat.transform(rows_fit)] + [feat.transform(r) for r in rows_other]
    t_fit = DATA_TEXT[rows_fit]
    if isinstance(feat, LSA):
        feat.fit(t_fit)
        return [feat.transform(t_fit)] + [feat.transform(DATA_TEXT[r]) for r in rows_other]
    Xf = feat.fit_transform(t_fit)
    return [Xf] + [feat.transform(DATA_TEXT[r]) for r in rows_other]


DATA_TEXT = np.array([], dtype=object)


def tune(X, y, pipelines):
    """3-fold CV on known train; returns {pipeline: (best_hp, cv_scores)}."""
    skf = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=CV_SEED)
    scores = {p: {hp: [] for hp in PIPELINES[p][3]} for p in pipelines}
    kinds = sorted({PIPELINES[p][0] for p in pipelines})
    for tr, va in skf.split(X, y):
        feats = {k: fit_transform(make_features(k), X[tr], X[va]) for k in kinds}
        for p in pipelines:
            kind, cls, _, grid = PIPELINES[p]
            Ftr, Fva = feats[kind]
            for hp in grid:
                pred, _ = cls(hp).fit(Ftr, y[tr]).predict_and_score(Fva)
                scores[p][hp].append(f1_score(y[va], pred, average="macro"))
    best = {}
    for p in pipelines:
        mean = {hp: float(np.mean(v)) for hp, v in scores[p].items()}
        best[p] = (max(mean, key=lambda h: (mean[h], -list(mean).index(h))), mean)
    return best


def run_split(spec, data, pipelines, pred_dir: Path, emb: dict):
    global DATA_TEXT, EMB
    warnings.filterwarnings("ignore")
    DATA_TEXT = data.utt.to_numpy(dtype=object)  # data has a 0..n-1 RangeIndex aligned with EMB rows
    EMB = emb
    t0 = time.time()
    known = set(spec["known_intents"])
    unknown = set(spec["unknown_intents"])
    tr = data[(data.partition == "train") & data.intent.isin(known)]
    cal = data[(data.partition == "dev") & data.intent.isin(known)]
    te = data[data.partition == "test"]
    Xtr, ytr = tr.index.to_numpy(), tr.intent.to_numpy()

    best = tune(Xtr, ytr, pipelines)
    kinds = sorted({PIPELINES[p][0] for p in pipelines})
    feats = {k: fit_transform(make_features(k), Xtr, cal.index.to_numpy(), te.index.to_numpy()) for k in kinds}

    rows, per_unk_rows = [], []
    nodup = ~te.dup_in_train.to_numpy()
    for p in pipelines:
        kind, cls, hp_name, _ = PIPELINES[p]
        hp, cv = best[p]
        Ftr, Fcal, Fte = feats[kind]
        m = cls(hp).fit(Ftr, ytr)
        _, s_cal = m.predict_and_score(Fcal)
        pred, s_te = m.predict_and_score(Fte)
        pv = conformal_pvalues(s_cal, s_te)
        res = evaluate(te.intent.to_numpy(dtype=object), pred, s_te, pv, unknown, ALPHA)
        res_nd = evaluate(te.intent.to_numpy(dtype=object)[nodup], pred[nodup], s_te[nodup], pv[nodup], unknown, ALPHA)
        per_unk = res.pop("per_unknown_intent")
        res_nd.pop("per_unknown_intent")
        row = {k: spec[k] for k in ("split_id", "regime", "known_ratio")}
        row.update({"pipeline": p, "hp_name": hp_name, "hp": hp, "cv_macro_f1": cv[hp], "n_cal": len(s_cal)})
        row.update(res)
        row.update({f"nodup_{k}": v for k, v in res_nd.items() if k in
                    ("unknown_macro_recall", "known_acceptance", "known_macro_f1", "auroc", "oscr")})
        rows.append(row)
        for u, v in per_unk.items():
            per_unk_rows.append({"split_id": spec["split_id"], "pipeline": p, "intent": u, **v})
        pd.DataFrame({
            "id": te.id.to_numpy(), "intent": te.intent.to_numpy(), "is_unknown": te.intent.isin(unknown).to_numpy(),
            "pred_known": pred, "score": s_te, "pvalue": pv, "dup_in_train": te.dup_in_train.to_numpy(),
        }).to_csv(pred_dir / f"{spec['split_id']}__{p}.csv.gz", index=False)
        # calibration scores kept for later analyses (e.g. alternative alpha)
        np.save(pred_dir / f"{spec['split_id']}__{p}__cal.npy", s_cal)
    return rows, per_unk_rows, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--pipelines", nargs="*", default=list(PIPELINES))
    ap.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", default="outputs/phase2")
    ap.add_argument("--splits-file", default="outputs/phase1/splits.json")
    args = ap.parse_args()

    out = ROOT / args.out
    pred_dir = out / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    ex = load_examples(ROOT / "data" / "tr-TR.jsonl")
    data = pd.DataFrame([e.__dict__ for e in ex])
    train_texts = set(data.loc[data.partition == "train", "utt"].map(norm_for_dedup))
    data["dup_in_train"] = (data.partition == "test") & data.utt.map(norm_for_dedup).isin(train_texts)

    specs = json.loads((ROOT / args.splits_file).read_text(encoding="utf-8"))
    if args.only:
        specs = [s for s in specs if s["split_id"] in set(args.only)]
    print(f"{len(specs)} splits x {len(args.pipelines)} pipelines, n_jobs={args.n_jobs}", flush=True)

    emb = {}
    if any(PIPELINES[p][0] in ("e5", "e5p") for p in args.pipelines):
        edir = ROOT / "data" / "embeddings"
        if not (edir / "e5.npy").exists():
            sys.exit("data/embeddings/e5.npy missing: run scripts/embed_all.py first")
        ids = json.loads((edir / "ids.json").read_text())
        if ids != data.id.tolist():
            sys.exit("embedding row order does not match data/tr-TR.jsonl")
        emb["e5"] = np.load(edir / "e5.npy")

    t0 = time.time()
    results = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(run_split)(s, data, args.pipelines, pred_dir, emb) for s in specs
    )
    rows = [r for res in results for r in res[0]]
    per_unk = [r for res in results for r in res[1]]
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(per_unk).to_csv(out / "per_unknown_intent.csv", index=False)
    (out / "run_config.json").write_text(json.dumps(
        {"svd_dim": SVD_DIM, "alpha": ALPHA, "cv_folds": CV_FOLDS, "cv_seed": CV_SEED,
         "pipelines": {p: {"features": v[0], "model": v[1].__name__, "hp": v[2], "grid": v[3]}
                       for p, v in PIPELINES.items() if p in args.pipelines},
         "n_splits": len(specs), "wall_seconds": round(time.time() - t0, 1)}, indent=2))

    cols = ["unknown_macro_recall", "known_acceptance", "known_macro_f1", "auroc", "oscr", "closed_set_acc_known"]
    summary = metrics.groupby(["regime", "known_ratio", "pipeline"])[cols].agg(["mean", "std"]).round(3)
    summary.to_csv(out / "summary_by_cell.csv")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(metrics.groupby(["regime", "known_ratio", "pipeline"])[cols].mean().round(3))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
