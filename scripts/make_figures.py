"""Paper figures from outputs/phase5 (run scripts/phase5_analyses.py first).

fig_difficulty.pdf : unknown rejection recall vs LaBSE distance to the nearest known intent (quintiles)
fig_validity.pdf   : realised known acceptance per split at conformal alpha = 0.05 (target 0.95)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
P5 = ROOT / "outputs" / "phase5"
FIG = ROOT / "paper" / "figures"

# categorical hues in fixed order (validated default palette), plus distinct markers for print
SERIES = [("char_lr", "TF-IDF (kar.) + LR", "#2a78d6", "o"),
          ("e5_lr", "E5 + LR", "#eb6834", "s"),
          ("lsa_knn", "LSA + k-NN", "#1baf7a", "^"),
          ("berturk_ft", "BERTurk", "#6250d6", "D")]
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c3c2b7")
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=7)
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def tr(x: float, nd: int = 2) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def difficulty():
    m = pd.read_csv(P5 / "difficulty_points.csv")
    edges = np.quantile(m.labse_dist, np.linspace(0, 1, 6))
    fig, ax = plt.subplots(figsize=(3.45, 2.3))
    for pipe, lab, col, mk in SERIES:
        g = m[m.pipeline == pipe].groupby("dist_bin").agg(x=("labse_dist", "median"), y=("recall", "mean"))
        ax.plot(g.x, 100 * g.y, color=col, marker=mk, markersize=4, linewidth=1.5, label=lab)
    ax.set_xlabel("En yakın bilinen niyete LaBSE uzaklığı (dilim medyanı)", fontsize=7, color=INK)
    ax.set_ylabel("Bilinmeyen ret oranı (%)", fontsize=7, color=INK)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: tr(v)))
    style(ax)
    ax.legend(fontsize=6.5, frameon=False, loc="upper left")
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "fig_difficulty.pdf")
    plt.close(fig)
    return edges


def validity():
    t = pd.read_csv(P5 / "thresholds.csv")
    t = t[t.rule == "conformal_0.05"]
    pipes = [p for p, *_ in SERIES]
    fig, ax = plt.subplots(figsize=(3.45, 2.0))
    rng = np.random.default_rng(0)
    for i, (pipe, lab, col, mk) in enumerate(SERIES):
        v = 100 * t[t.pipeline == pipe].known_acceptance.to_numpy()
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=9, color=col, marker=mk, alpha=0.75, linewidths=0)
        ax.hlines(v.mean(), i - 0.28, i + 0.28, color=INK, linewidth=1.2)
    ax.axhline(95, color=MUTED, linewidth=0.8, linestyle="--")
    ax.set_xlim(-0.75, len(pipes) - 0.5)
    ax.text(-0.72, 95.08, "hedef\n%95", fontsize=6, color=MUTED, ha="left", va="bottom", linespacing=0.9)
    ax.set_xticks(range(len(pipes)), [s[1] for s in SERIES], fontsize=6.5)
    ax.set_ylabel("Bilinen kabul oranı (%)", fontsize=7, color=INK)
    style(ax)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "fig_validity.pdf")
    plt.close(fig)


def pc(x: float) -> str:
    return f"{100 * x:.1f}".replace(".", "{,}")


def thresholds_table():
    t = pd.read_csv(P5 / "thresholds.csv")
    s = t.groupby(["pipeline", "rule"])[["alpha", "known_acceptance", "unknown_macro_recall", "open_macro_f1"]].mean()
    order = [("char_lr", "TF-IDF (kar.) + LR"), ("e5_lr", "E5 + LR"), ("lsa_svm", "LSA + DVM"),
             ("lsa_knn", "LSA + k-NN"), ("lsa_gmm", "LSA + GMM"), ("berturk_ft", "BERTurk")]
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Yalnızca bilinenlerle konformal eşik ($\alpha=0{,}05$) ile test kümesinde bilinmeyen "
             r"etiketleriyle seçilen kâhin eşiğin karşılaştırması (60 bölme ortalaması, \%). Kâhin eşik "
             r"uygulanabilir değildir; bilinmeyenleri hiç görmemenin bedelini ölçer.}",
             r"\label{tab:thresholds}", r"\small", r"\setlength{\tabcolsep}{2.5pt}",
             r"\resizebox{\columnwidth}{!}{\begin{tabular}{lccc|cccc}", r"\toprule",
             r" & \multicolumn{3}{c|}{Konformal $\alpha=0{,}05$} & \multicolumn{4}{c}{Kâhin eşik} \\",
             r"Hat & BK & Duy.$_U$ & F1$_{K+1}$ & $\alpha^\ast$ & BK & Duy.$_U$ & F1$_{K+1}$ \\", r"\midrule"]
    for p, lab in order:
        c, o = s.loc[(p, "conformal_0.05")], s.loc[(p, "oracle")]
        lines.append(f"{lab} & {pc(c.known_acceptance)} & {pc(c.unknown_macro_recall)} & {pc(c.open_macro_f1)} & "
                     f"{tr(o.alpha)} & {pc(o.known_acceptance)} & {pc(o.unknown_macro_recall)} & "
                     f"{pc(o.open_macro_f1)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (ROOT / "paper" / "tables" / "thresholds.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def difficulty_pgf():
    """Same data as fig_difficulty.pdf, as inline pgfplots (single-file Overleaf, no image upload)."""
    m = pd.read_csv(P5 / "difficulty_points.csv")
    plots = []
    for pipe, lab, col, mk in SERIES:
        g = m[m.pipeline == pipe].groupby("dist_bin").agg(x=("labse_dist", "median"), y=("recall", "mean"))
        coords = " ".join(f"({x:.3f},{100 * y:.1f})" for x, y in zip(g.x, g.y))
        pmark = {"o": "*", "s": "square*", "^": "triangle*", "D": "diamond*"}[mk]
        plots.append(f"\\addplot[color={{rgb,255:red,{int(col[1:3], 16)};green,{int(col[3:5], 16)};"
                     f"blue,{int(col[5:7], 16)}}},mark={pmark},mark size=1.6pt,line width=1pt] "
                     f"coordinates {{{coords}}};\n\\addlegendentry{{{lab}}}")
    body = "\n".join(plots)
    tex = (r"""\begin{figure}[t]
\centering
\begin{tikzpicture}
\begin{axis}[width=\columnwidth, height=0.62\columnwidth, font=\footnotesize,
  xlabel={En yakın bilinen niyete LaBSE uzaklığı (dilim medyanı)}, ylabel={Bilinmeyen ret oranı (\%)},
  ymajorgrids, grid style={black!12}, axis x line*=bottom, axis y line*=left,
  /pgf/number format/use comma, xticklabel style={/pgf/number format/fixed, /pgf/number format/precision=2},
  legend style={draw=none, fill=none, font=\scriptsize, at={(0.02,0.98)}, anchor=north west}, legend cell align=left]
""" + body + r"""
\end{axis}
\end{tikzpicture}
\caption{Zorluk eğrisi: bilinmeyen niyetler, en yakın bilinen niyete LaBSE merkez uzaklığına göre beş eşit
dilime ayrılmıştır ($\alpha=0{,}05$). LaBSE hiçbir sınıflandırıcıda kullanılmadığından uzaklık bağımsız bir
zorluk ölçüsüdür.}
\label{fig:difficulty}
\end{figure}
""")
    (ROOT / "paper" / "figures" / "fig_difficulty.tex").write_text(tex, encoding="utf-8")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    thresholds_table()
    difficulty_pgf()
    print("distance quintile edges", np.round(difficulty(), 3))
    validity()
    print("figures ->", FIG)
