"""Fix the LSA dimension once, a priori, by 3-fold closed-set CV on official train only.

No dev or test data is used. Output: outputs/phase2/svd_dim_cv.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from toi.data import load_examples  # noqa: E402
from toi.models import LSA, GMMModel, KNNModel, LRModel, SVMModel  # noqa: E402

DIMS = [64, 128, 256, 384]
MODELS = {"lr": (LRModel, 10.0), "svm": (SVMModel, 1.0), "knn": (KNNModel, 10), "gmm": (GMMModel, 10.0)}


def run(dim, fold, tr, va, X, y):
    lsa = LSA(dim).fit(X[tr])
    Ztr, Zva = lsa.transform(X[tr]), lsa.transform(X[va])
    out = {}
    for name, (cls, hp) in MODELS.items():
        pred, _ = cls(hp).fit(Ztr, y[tr]).predict_and_score(Zva)
        out[name] = f1_score(y[va], pred, average="macro")
    return dim, fold, out


def main():
    ex = [e for e in load_examples(ROOT / "data" / "tr-TR.jsonl") if e.partition == "train"]
    X = np.array([e.utt for e in ex], dtype=object)
    y = np.array([e.intent for e in ex])
    skf = StratifiedKFold(3, shuffle=True, random_state=0)
    jobs = [(d, f, tr, va) for d in DIMS for f, (tr, va) in enumerate(skf.split(X, y))]
    res = Parallel(n_jobs=12)(delayed(run)(d, f, tr, va, X, y) for d, f, tr, va in jobs)
    table = {d: {m: float(np.mean([r[2][m] for r in res if r[0] == d])) for m in MODELS} for d in DIMS}
    out = ROOT / "outputs" / "phase2"
    out.mkdir(parents=True, exist_ok=True)
    (out / "svd_dim_cv.json").write_text(json.dumps(table, indent=2))
    for d in DIMS:
        print(d, {m: round(v, 3) for m, v in table[d].items()}, "mean", round(np.mean(list(table[d].values())), 3))


if __name__ == "__main__":
    main()
