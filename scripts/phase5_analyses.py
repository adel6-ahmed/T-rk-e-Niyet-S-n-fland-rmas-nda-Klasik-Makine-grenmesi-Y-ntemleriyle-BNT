"""Phase 5: post-hoc analyses on stored predictions (no retraining).

1. Threshold comparison: known-only conformal thresholds (alpha = 0.01 / 0.05 / 0.10) versus an
   ORACLE threshold chosen on the test set with unknown labels (maximises (K+1) macro-F1). The oracle
   is not deployable; it measures how much is lost by never seeing unknowns.
2. Difficulty curve: for each (split, unknown intent), the LaBSE cosine distance from the unknown
   intent's train centroid to the nearest KNOWN intent centroid, related to that intent's rejection
   recall. LaBSE is not used by any classifier, so the distance is an independent difficulty measure.
3. Error table: unknown test utterances accepted as known (char TF-IDF + LR, alpha = 0.05), sampled
   for manual error analysis.

Outputs: outputs/phase5/*.csv, outputs/phase5/error_examples.xlsx, paper/figures/*.pdf
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from toi.data import load_examples  # noqa: E402
from toi.evaluate import UNK  # noqa: E402

OUT = ROOT / "outputs" / "phase5"
FIG = ROOT / "paper" / "figures"
ALPHAS = [0.01, 0.05, 0.10]
PIPES = {  # pipeline -> prediction file pattern (later dirs override earlier)
    "char_lr": "phase2", "lsa_lr": "phase2", "lsa_svm": "phase2", "lsa_knn": "phase2", "lsa_gmm": "phase2",
    "word_lr": "phase2", "e5_lr": "phase2_e5b", "e5p_knn": "phase2_e5", "berturk_ft": "berturk",
}
LABEL = {"char_lr": "TF-IDF (kar.) + LR", "lsa_lr": "LSA + LR", "lsa_svm": "LSA + DVM", "lsa_knn": "LSA + k-NN",
         "lsa_gmm": "LSA + GMM", "word_lr": "TF-IDF (kel.) + LR", "e5_lr": "E5 + LR", "e5p_knn": "E5-PCA + k-NN",
         "berturk_ft": "BERTurk"}


def pred_path(split_id: str, pipe: str) -> Path:
    d = ROOT / "outputs" / PIPES[pipe] / "predictions"
    return d / (f"{split_id}__berturk_ft__seed0.csv.gz" if pipe == "berturk_ft" else f"{split_id}__{pipe}.csv.gz")


def open_f1(y_os, pred_known, rejected, known_labels):
    pred = np.where(rejected, UNK, pred_known)
    return f1_score(y_os, pred, labels=known_labels + [UNK], average="macro", zero_division=0)


def threshold_analysis(splits):
    rows = []
    grid = np.unique(np.concatenate([np.geomspace(1e-3, 0.9, 80), ALPHAS]))
    for s in splits:
        unk = set(s["unknown_intents"])
        for pipe in PIPES:
            d = pd.read_csv(pred_path(s["split_id"], pipe))
            y = d.intent.to_numpy(dtype=object)
            is_unk = np.isin(y, list(unk))
            y_os = np.where(is_unk, UNK, y)
            pk = d.pred_known.to_numpy(dtype=object)
            p = d.pvalue.to_numpy()
            kl = sorted(set(y[~is_unk]))
            units = [u for u in sorted(unk) if (y == u).any()]

            def stats(alpha):
                rej = p <= alpha
                return dict(known_acceptance=float((~rej[~is_unk]).mean()),
                            unknown_macro_recall=float(np.mean([rej[y == u].mean() for u in units])),
                            open_macro_f1=float(open_f1(y_os, pk, rej, kl)))

            base = dict(split_id=s["split_id"], regime=s["regime"], known_ratio=s["known_ratio"], pipeline=pipe)
            for a in ALPHAS:
                rows.append({**base, "rule": f"conformal_{a:.2f}", "alpha": a, **stats(a)})
            best = max(((a, stats(a)) for a in grid), key=lambda t: t[1]["open_macro_f1"])
            rows.append({**base, "rule": "oracle", "alpha": best[0], **best[1]})
    return pd.DataFrame(rows)


def difficulty_analysis(splits, ex):
    ids = json.loads((ROOT / "data" / "embeddings" / "ids.json").read_text())
    assert ids == [e.id for e in ex], "embedding order mismatch"
    emb = np.load(ROOT / "data" / "embeddings" / "labse.npy")
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    intents = np.array([e.intent for e in ex])
    train = np.array([e.partition == "train" for e in ex])
    scen = {e.intent: e.scenario for e in ex}
    cent = {}
    for it in sorted(set(intents)):
        c = emb[train & (intents == it)].mean(0)
        cent[it] = c / np.linalg.norm(c)

    per = []
    for f, pipes in [("phase2", ["char_lr", "lsa_lr", "lsa_knn", "lsa_gmm"]), ("phase2_e5b", ["e5_lr"]),
                     ("phase2_e5", ["e5p_knn"]), ("berturk", ["berturk_ft"])]:
        t = pd.read_csv(ROOT / "outputs" / f / "per_unknown_intent.csv")
        if "seed" in t.columns:
            t = t[t.seed == 0].drop(columns="seed")
        per.append(t[t.pipeline.isin(pipes)])
    per = pd.concat(per, ignore_index=True)

    drows = []
    for s in splits:
        known = s["known_intents"]
        K = np.stack([cent[k] for k in known])
        for u in s["unknown_intents"]:
            sims = K @ cent[u]
            j = int(np.argmax(sims))
            drows.append(dict(split_id=s["split_id"], regime=s["regime"], known_ratio=s["known_ratio"], intent=u,
                              labse_dist=float(1 - sims[j]), nearest_known=known[j],
                              nearest_is_sibling=scen[known[j]] == scen[u],
                              has_known_sibling=any(scen[k] == scen[u] for k in known)))
    dist = pd.DataFrame(drows)
    m = per.merge(dist, on=["split_id", "intent"], how="inner")

    rng = np.random.default_rng(0)
    sids = m.split_id.unique()
    corr = []
    for pipe, g in m.groupby("pipeline"):
        rho = spearmanr(g.labse_dist, g.recall).statistic
        boot = []
        by = {k: v for k, v in g.groupby("split_id")}
        for _ in range(2000):
            gb = pd.concat([by[k] for k in rng.choice(sids, len(sids))])
            boot.append(spearmanr(gb.labse_dist, gb.recall).statistic)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        corr.append(dict(pipeline=pipe, n=len(g), spearman=rho, ci_lo=lo, ci_hi=hi))
    corr = pd.DataFrame(corr)
    m["dist_bin"] = pd.qcut(m.labse_dist, 5, labels=False)
    return dist, m, corr


def error_table(splits, ex, n_total=120, per_intent=3, seed=7):
    byid = {str(e.id): e for e in ex}
    scen_of = {e.intent: e.scenario for e in ex}
    rows = []
    for s in splits:
        a = pd.read_csv(pred_path(s["split_id"], "char_lr"))
        b = pd.read_csv(pred_path(s["split_id"], "berturk_ft"))[["id", "pvalue", "pred_known"]]
        b.columns = ["id", "bert_p", "bert_pred"]
        a = a.merge(b, on="id")
        acc = a[a.is_unknown & (a.pvalue > 0.05)]
        for r in acc.itertuples():
            e = byid[str(r.id)]
            pscen = scen_of[r.pred_known]
            rows.append(dict(split_id=s["split_id"], regime=s["regime"], known_ratio=s["known_ratio"],
                             utt_id=r.id, ifade=e.utt, bilinmeyen_niyet=r.intent, senaryo=e.scenario,
                             tahmin=r.pred_known, tahmin_senaryo=pscen, ayni_senaryo=pscen == e.scenario,
                             berturk_da_kabul=bool(r.bert_p > 0.05), berturk_tahmin=r.bert_pred,
                             egitimde_kopya=bool(r.dup_in_train)))
    pool = pd.DataFrame(rows)
    rng = np.random.default_rng(seed)
    quota = {"R3": n_total // 2, "R1": n_total // 4, "R2": n_total - n_total // 2 - n_total // 4}
    picked = []
    for reg, q in quota.items():
        g = pool[pool.regime == reg].sample(frac=1, random_state=int(rng.integers(1e9)))
        g = g.drop_duplicates("utt_id").groupby("bilinmeyen_niyet").head(per_intent)
        picked.append(g.head(q))
    t = pd.concat(picked, ignore_index=True)
    t.insert(0, "no", range(1, len(t) + 1))
    t["hata_kategorisi"] = ""
    t["not"] = ""
    return pool, t


def write_error_xlsx(t: pd.DataFrame, path: Path):
    guide = pd.DataFrame({"Kategori": [
        "KARDES", "SOZCUK", "OLUMSUZ", "VARLIK", "CEVIRI", "ETIKET", "BELIRSIZ", "DIGER"], "Açıklama": [
        "Aynı senaryodaki kardeş niyetle anlamca çok yakın (ör. alarm_set ↔ alarm_query)",
        "Yüzeysel sözcük örtüşmesi: ortak anahtar kelime yüzünden yanlış bilinen niyete gidiyor",
        "Olumsuzluk / kip eki anlamı değiştiriyor ama model görmüyor (-ma/-me, -mez, değil)",
        "Yerel varlık adı (şehir, sanatçı, uygulama) modeli yanıltıyor",
        "Çeviri izi: ifade doğal Türkçe değil, İngilizceden birebir çevrilmiş",
        "Etiket gürültüsü: ifade aslında tahmin edilen niyete de uyuyor / etiket tartışmalı",
        "İfade tek başına belirsiz, insan da karar veremez",
        "Yukarıdakilerin hiçbiri (not sütununa açıklayın)"]})
    howto = pd.DataFrame({"Yönerge": [
        "Her satır, modelin BİLİNMEYEN olması gerekirken bilinen bir niyete atadığı bir test ifadesidir.",
        "Model: karakter TF-IDF + LR, konformal eşik alpha = 0,05 (bilinenlerin %95'i kabul).",
        "Rejim: R1 rastgele, R2 tüm senaryo bilinmeyen (uzak), R3 kardeş tutulumu (yakın).",
        "'hata_kategorisi' sütununa Kategoriler sayfasındaki kodlardan BİRİNİ yazın (gerekirse iki: KARDES+CEVIRI).",
        "'not' sütununa kısa Türkçe açıklama yazın (ör. hangi ek ya da kelime yanılttı).",
        "berturk_da_kabul = True ise BERTurk de aynı hatayı yapıyor.",
        "Diğer sütunları değiştirmeyin."]})
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        howto.to_excel(w, sheet_name="Yönerge", index=False)
        guide.to_excel(w, sheet_name="Kategoriler", index=False)
        t.to_excel(w, sheet_name="Örnekler", index=False)
        for ws in w.book.worksheets:
            for col in ws.columns:
                width = max(len(str(c.value or "")) for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 70)
            ws.freeze_panes = "A2"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    ex = load_examples(ROOT / "data" / "tr-TR.jsonl")
    splits = json.load(open(ROOT / "outputs" / "phase1" / "splits.json", encoding="utf-8"))

    if "--errors-only" not in sys.argv:
        th = threshold_analysis(splits)
        th.to_csv(OUT / "thresholds.csv", index=False)
        summ = th.groupby(["pipeline", "rule"])[["alpha", "known_acceptance", "unknown_macro_recall",
                                                  "open_macro_f1"]].mean()
        summ.to_csv(OUT / "thresholds_summary.csv")
        print(summ.round(3).to_string())

        dist, m, corr = difficulty_analysis(splits, ex)
        dist.to_csv(OUT / "labse_distance.csv", index=False)
        m.to_csv(OUT / "difficulty_points.csv", index=False)
        corr.to_csv(OUT / "difficulty_spearman.csv", index=False)
        print(corr.round(3).to_string())
        print(dist.groupby("regime")[["labse_dist", "nearest_is_sibling"]].mean().round(3))

    pool, t = error_table(splits, ex)
    pool.to_csv(OUT / "accepted_unknowns_char_lr.csv", index=False, encoding="utf-8-sig")
    t.to_csv(OUT / "error_examples.csv", index=False, encoding="utf-8-sig")
    write_error_xlsx(t, OUT / "error_examples.xlsx")
    print("error pool", len(pool), "sampled", len(t), "same-scenario share pool %.3f" % pool.ayni_senaryo.mean(),
          "berturk also accepts %.3f" % pool.berturk_da_kabul.mean())


if __name__ == "__main__":
    main()
