"""Known-only conformal calibration and open-set metrics.

Scores: higher = more unknown. UNK is the label used for unknown in predictions/targets.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

UNK = "__unknown__"


def conformal_pvalues(cal_scores: np.ndarray, test_scores: np.ndarray) -> np.ndarray:
    """p(x) = (1 + #{i : s_i >= s(x)}) / (n + 1), with cal scores from KNOWN dev utterances only.

    Under exchangeability of a known test point with the calibration set,
    P(p(x) <= alpha) <= alpha, i.e. known utterances are rejected at most alpha of the time
    on average (marginal guarantee; not per intent, not per split).
    """
    cal = np.sort(np.asarray(cal_scores, dtype=float))
    n = len(cal)
    # number of cal scores >= s  ==  n - (number strictly smaller)
    n_ge = n - np.searchsorted(cal, np.asarray(test_scores, dtype=float), side="left")
    return (1.0 + n_ge) / (n + 1.0)


def open_set_predictions(pred_known: np.ndarray, pvalues: np.ndarray, alpha: float) -> np.ndarray:
    out = np.asarray(pred_known, dtype=object).copy()
    out[pvalues <= alpha] = UNK
    return out


def oscr(y_true_known_mask, correct_known, scores) -> float:
    """Open-Set Classification Rate: area under CCR (known correct & accepted) vs FPR (unknown accepted),
    sweeping an acceptance threshold over all scores (accept if score <= t)."""
    s_k = np.asarray(scores)[y_true_known_mask]
    c_k = np.asarray(correct_known)
    s_u = np.asarray(scores)[~y_true_known_mask]
    if len(s_u) == 0 or len(s_k) == 0:
        return float("nan")
    thr = np.unique(np.concatenate([s_k, s_u, [-np.inf]]))
    s_k_c = np.sort(s_k[c_k])
    s_u_sorted = np.sort(s_u)
    ccr = np.searchsorted(s_k_c, thr, side="right") / len(s_k)
    fpr = np.searchsorted(s_u_sorted, thr, side="right") / len(s_u)
    trap = getattr(np, "trapezoid", None) or np.trapz  # numpy 2 renamed trapz
    return float(trap(ccr, fpr))


def evaluate(y_true: np.ndarray, pred_known: np.ndarray, scores: np.ndarray, pvalues: np.ndarray,
             unknown_intents: set[str], alpha: float = 0.05) -> dict:
    """y_true holds ORIGINAL intent names (so per-unknown-intent recall can be computed)."""
    y_true = np.asarray(y_true, dtype=object)
    is_unk = np.isin(y_true, list(unknown_intents))
    is_known = ~is_unk
    rejected = pvalues <= alpha
    pred_os = open_set_predictions(pred_known, pvalues, alpha)
    y_os = np.where(is_unk, UNK, y_true)

    per_unk = {}
    for u in sorted(unknown_intents):
        m = y_true == u
        if m.sum() > 0:
            per_unk[u] = {"n": int(m.sum()), "recall": float(rejected[m].mean())}
    recalls = [v["recall"] for v in per_unk.values()]
    recalls5 = [v["recall"] for v in per_unk.values() if v["n"] >= 5]

    known_labels = sorted(set(y_true[is_known]))
    correct_known = (np.asarray(pred_known, dtype=object)[is_known] == y_true[is_known])

    res = {
        "n_test_known": int(is_known.sum()),
        "n_test_unknown": int(is_unk.sum()),
        "unknown_prevalence": float(is_unk.mean()),
        "n_unknown_intents_measured": len(per_unk),
        "unknown_macro_recall": float(np.mean(recalls)) if recalls else float("nan"),
        "unknown_macro_recall_min5": float(np.mean(recalls5)) if recalls5 else float("nan"),
        "unknown_micro_recall": float(rejected[is_unk].mean()) if is_unk.any() else float("nan"),
        "known_acceptance": float((~rejected[is_known]).mean()),
        "known_correct_and_accepted": float((correct_known & ~rejected[is_known]).mean()),
        "closed_set_acc_known": float(correct_known.mean()),
        # known-class macro-F1 in the open-set label space (rejections count as misses, unknowns
        # predicted as a known class count as false positives)
        "known_macro_f1": float(f1_score(y_os, pred_os, labels=known_labels, average="macro", zero_division=0)),
        "open_macro_f1_k1": float(f1_score(y_os, pred_os, labels=known_labels + [UNK], average="macro",
                                           zero_division=0)),
        "unknown_f1": float(f1_score(y_os, pred_os, labels=[UNK], average="macro", zero_division=0)),
        "auroc": float(roc_auc_score(is_unk, scores)) if 0 < is_unk.sum() < len(is_unk) else float("nan"),
        "oscr": oscr(is_known, correct_known, scores),
        "per_unknown_intent": per_unk,
    }
    return res
