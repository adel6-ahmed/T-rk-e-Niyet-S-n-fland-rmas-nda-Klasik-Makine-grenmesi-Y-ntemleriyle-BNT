"""Generate LaTeX tables and number macros for the paper from the result files.

Inputs (whatever exists): outputs/phase1/splits.json, outputs/phase2/metrics.csv (classical),
outputs/phase2_e5/metrics.csv overridden per pipeline by outputs/phase2_e5b/metrics.csv,
outputs/phase4/paired_summary.csv, outputs/berturk/metrics.csv.
Outputs: paper/tables/*.tex, paper/numbers.tex, outputs/results_main.csv
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
TAB = PAPER / "tables"

NAMES = {
    "word_lr": ("TF-IDF (kelime)", "LR"), "char_lr": ("TF-IDF (karakter)", "LR"),
    "lsa_lr": ("LSA-256", "LR"), "lsa_svm": ("LSA-256", "DVM"), "lsa_knn": ("LSA-256", "k-NN"),
    "lsa_gmm": ("LSA-256", "GMM"),
    "e5_lr": ("E5", "LR"), "e5_svm": ("E5", "DVM"), "e5_knn": ("E5", "k-NN"), "e5_gmm": ("E5", "GMM"),
    "e5p_lr": ("E5-PCA-256", "LR"), "e5p_svm": ("E5-PCA-256", "DVM"), "e5p_knn": ("E5-PCA-256", "k-NN"),
    "e5p_gmm": ("E5-PCA-256", "GMM"),
    "berturk_ft": ("BERTurk (ince ayar)", "softmax"),
}
ORDER = ["word_lr", "char_lr", "lsa_lr", "lsa_svm", "lsa_knn", "lsa_gmm",
         "e5_lr", "e5_svm", "e5_knn", "e5_gmm", "e5p_lr", "e5p_svm", "e5p_knn", "e5p_gmm"]
CELLS = [("R1", 0.5), ("R1", 0.75), ("R2", 0.5), ("R2", 0.75), ("R3", 0.5), ("R3", 0.75)]


def load_main() -> pd.DataFrame:
    m = pd.read_csv(ROOT / "outputs/phase2/metrics.csv")
    m = m[m.pipeline.isin(["word_lr", "char_lr", "lsa_lr", "lsa_svm", "lsa_knn", "lsa_gmm"])]
    parts = [m]
    p_e5 = ROOT / "outputs/phase2_e5/metrics.csv"
    if p_e5.exists():
        e = pd.read_csv(p_e5)
        p_b = ROOT / "outputs/phase2_e5b/metrics.csv"
        if p_b.exists():
            b = pd.read_csv(p_b)
            e = pd.concat([e[~e.pipeline.isin(b.pipeline.unique())], b])
        parts.append(e)
    out = pd.concat(parts, ignore_index=True)
    out.to_csv(ROOT / "outputs/results_main.csv", index=False)
    return out


def pct(x):
    """Percent with one decimal and a Turkish decimal comma (LaTeX math-safe {,})."""
    return f"{100 * x:.1f}".replace(".", "{,}")


def table_main(m: pd.DataFrame):
    g = m.groupby(["pipeline", "regime", "known_ratio"]).unknown_macro_recall.agg(["mean", "std"])
    best = {c: g.xs(c[0], level="regime").xs(c[1], level="known_ratio")["mean"].max() for c in CELLS}
    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{Bilinen niyetlerin \%95'ini kabul edecek şekilde kalibre edilmiş eşikte bilinmeyen niyet "
             r"makro duyarlılığı (\%, 10 bölme üzerinde ortalama $\pm$ std). Her sütunda en iyi değer kalındır.}",
             r"\label{tab:main}", r"\small", r"\begin{tabular}{llcccccc}", r"\toprule",
             r" & & \multicolumn{2}{c}{R1 rastgele} & \multicolumn{2}{c}{R2 senaryo dışı} & "
             r"\multicolumn{2}{c}{R3 kardeşli} \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
             r"Temsil & Sınıflandırıcı & \%50 & \%75 & \%50 & \%75 & \%50 & \%75 \\", r"\midrule"]
    prev_group = None
    for p in ORDER:
        if p not in g.index.get_level_values(0):
            continue
        rep, clf = NAMES[p]
        group = "e5" if p.startswith("e5") else "tfidf"
        if prev_group and group != prev_group:
            lines.append(r"\midrule")
        prev_group = group
        cells = []
        for c in CELLS:
            mu, sd = g.loc[(p, c[0], c[1])]
            s = f"{pct(mu)}$\\pm${pct(sd)}"
            cells.append(f"\\textbf{{{s}}}" if np.isclose(mu, best[c]) else s)
        lines.append(f"{rep} & {clf} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (TAB / "main_results.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def table_overall(m: pd.DataFrame):
    cols = ["known_acceptance", "closed_set_acc_known", "known_macro_f1", "auroc", "oscr"]
    g = m.groupby("pipeline")[cols].mean()
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{60 bölme üzerinde ortalama genel metrikler (\%). BK: gerçekleşen bilinen kabul oranı "
             r"(hedef \%95); KD: bilinenlerde kapalı küme doğruluğu; F1$_K$: ret hataları dahil bilinen makro F1.}",
             r"\label{tab:overall}", r"\small", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{llccccc}",
             r"\toprule", r"Temsil & Sınıf. & BK & KD & F1$_K$ & AUROC & OSCR \\", r"\midrule"]
    prev = None
    for p in ORDER:
        if p not in g.index:
            continue
        group = "e5" if p.startswith("e5") else "tfidf"
        if prev and group != prev:
            lines.append(r"\midrule")
        prev = group
        rep, clf = NAMES[p]
        lines.append(f"{rep} & {clf} & " + " & ".join(pct(g.loc[p, c]) for c in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB / "overall.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def table_splits():
    specs = json.loads((ROOT / "outputs/phase1/splits.json").read_text(encoding="utf-8"))
    df = pd.DataFrame(specs)
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Bölme rejimleri. Olası küme: kısıtları sağlayan bilinmeyen niyet kümesi sayısı; "
             r"Bilinmeyen oranı: testteki bilinmeyen ifade oranı (10 bölmede min--maks).}",
             r"\label{tab:splits}", r"\small", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lcrcc}",
             r"\toprule", r"Rejim & Bilinen & Olası küme & Bilinmeyen oranı & Eğitim (bilinen) \\", r"\midrule"]
    for reg, ratio in CELLS:
        c = df[(df.regime == reg) & (df.known_ratio == ratio)]
        nf = int(c.n_feasible_sets.iloc[0])
        nf_s = f"{nf:,}".replace(",", ".")  # Turkish thousands separator
        if nf >= 1e6:
            mant, exp = f"{nf:.1e}".split("e+")
            nf_s = f"${mant.replace('.', '{,}')}\\times10^{{{int(exp)}}}$"
        lo, hi = (f"{v:.2f}".replace(".", "{,}") for v in (c.unknown_test_prevalence.min(), c.unknown_test_prevalence.max()))
        lines.append(f"{reg} & \\%{int(ratio * 100)} & {nf_s} & {lo}--{hi} & "
                     f"{c.n_train_known.min():,}--{c.n_train_known.max():,} \\\\".replace(",", ".").replace("{.}", "{,}"))
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB / "splits.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def table_paired():
    p = ROOT / "outputs/phase4/paired_summary.csv"
    if not p.exists():
        (TAB / "paired.tex").write_text(
            "\\begin{table}[t]\\centering\\caption{Eşleştirilmiş kardeş deneyi (sonuçlar bekleniyor).}"
            "\\label{tab:paired}\\small\\begin{tabular}{l}\\toprule \\textit{TODO: deney tamamlanınca otomatik dolacak} "
            "\\\\ \\bottomrule\\end{tabular}\\end{table}\n", encoding="utf-8")
        return
    s = pd.read_csv(p)
    s = s[s.subset == "all"]
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Eşleştirilmiş kardeş deneyi: aynı hedef niyetin aynı test ifadelerindeki ret oranı (\%). "
             r"A: temel, B: bir kardeş niyet bilinen, C: sahte takas. Etki = B$-$C; köşeli parantez: hedef "
             r"senaryo düzeyinde küme bootstrap \%95 GA.}", r"\label{tab:paired}", r"\small",
             r"\setlength{\tabcolsep}{3pt}", r"\resizebox{\columnwidth}{!}{\begin{tabular}{lllcccc}", r"\toprule",
             r"Bilinen & Temsil & Sınıf. & A & B & C & Etki (B$-$C) \\", r"\midrule"]
    for _, r in s.sort_values(["known_ratio", "pipeline"]).iterrows():
        rep, clf = NAMES.get(r.pipeline, (r.pipeline, ""))
        def m(x):  # math mode so negative values get a proper minus sign
            return f"${pct(x)}$"
        lines.append(f"\\%{int(r.known_ratio * 100)} & {rep} & {clf} & {pct(r.mean_recall_A)} & {pct(r.mean_recall_B)} & "
                     f"{pct(r.mean_recall_C)} & {m(r.effect)} [{m(r.effect_lo)}, {m(r.effect_hi)}] \\\\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (TAB / "paired.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def table_berturk(m: pd.DataFrame):
    p = ROOT / "outputs/berturk/metrics.csv"
    if not p.exists():
        (TAB / "berturk.tex").write_text(
            "\\begin{table}[t]\\centering\\caption{BERTurk nöral referans karşılaştırması (sonuçlar bekleniyor).}"
            "\\label{tab:berturk}\\small\\begin{tabular}{l}\\toprule \\textit{TODO: Kaggle çıktıları gelince "
            "otomatik dolacak} \\\\ \\bottomrule\\end{tabular}\\end{table}\n", encoding="utf-8")
        return
    b = pd.read_csv(p)
    ref18 = [f"{r}_k{k}_s{i:02d}" for r in ("R1", "R2", "R3") for k in (50, 75) for i in range(3)]
    b18 = b[b.split_id.isin(ref18)].groupby(["split_id"]).mean(numeric_only=True).reset_index()
    b18["pipeline"] = "berturk_ft"
    c18 = m[m.split_id.isin(ref18) & m.pipeline.isin(["char_lr", "e5_lr", "e5p_knn"])]
    both = pd.concat([c18, b18])
    cols = ["unknown_macro_recall", "known_acceptance", "closed_set_acc_known", "auroc", "oscr"]
    g = both.groupby("pipeline")[cols].mean()
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Önceden sabitlenmiş 18 bölmede (her hücreden 3) BERTurk nöral referansı ile en iyi klasik "
             r"hatların karşılaştırması (\%). BERTurk için 3 tohumun ortalaması.}", r"\label{tab:berturk}",
             r"\small", r"\setlength{\tabcolsep}{3pt}", r"\resizebox{\columnwidth}{!}{\begin{tabular}{llccccc}",
             r"\toprule",
             r"Temsil & Sınıf. & Duyarlılık$_U$ & BK & KD & AUROC & OSCR \\", r"\midrule"]
    for p_ in ["char_lr", "e5_lr", "e5p_knn", "berturk_ft"]:
        if p_ in g.index:
            rep, clf = NAMES[p_]
            lines.append(f"{rep} & {clf} & " + " & ".join(pct(g.loc[p_, c]) for c in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (TAB / "berturk.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def numbers(m: pd.DataFrame):
    g = m.groupby("pipeline")
    rec = g.unknown_macro_recall.mean()
    acc = g.closed_set_acc_known.mean()
    reg = m.groupby(["pipeline", "regime"]).unknown_macro_recall.mean()
    ka = m.known_acceptance
    macros = {
        "KnownAccMin": pct(ka.min()), "KnownAccMax": pct(ka.max()), "KnownAccMean": pct(ka.mean()),
        "CharLRRecall": pct(rec.get("char_lr", np.nan)), "CharLRAcc": pct(acc.get("char_lr", np.nan)),
        "WordLRRecall": pct(rec.get("word_lr", np.nan)),
        "LSAGMMRecall": pct(rec.get("lsa_gmm", np.nan)), "LSAKNNRecall": pct(rec.get("lsa_knn", np.nan)),
        "EFiveLRRecall": pct(rec.get("e5_lr", np.nan)), "EFiveLRAcc": pct(acc.get("e5_lr", np.nan)),
        "EFiveKNNRecall": pct(rec.get("e5_knn", np.nan)), "EFivePKNNRecall": pct(rec.get("e5p_knn", np.nan)),
        "CharLRRtwo": pct(reg.get(("char_lr", "R2"), np.nan)), "CharLRRthree": pct(reg.get(("char_lr", "R3"), np.nan)),
        "EFiveLRRtwo": pct(reg.get(("e5_lr", "R2"), np.nan)), "EFiveLRRthree": pct(reg.get(("e5_lr", "R3"), np.nan)),
        "NPipelines": str(m.pipeline.nunique()), "NRuns": str(len(m)),
    }
    lines = ["% generated by scripts/make_paper_assets.py -- do not edit by hand"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    (PAPER / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    m = load_main()
    table_main(m)
    table_overall(m)
    table_splits()
    table_paired()
    table_berturk(m)
    numbers(m)
    print("pipelines:", sorted(m.pipeline.unique()), "rows:", len(m))


if __name__ == "__main__":
    main()
