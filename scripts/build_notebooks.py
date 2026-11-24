"""Build self-contained Kaggle notebooks from the repo code (so notebooks never drift from src/).

Each notebook writes the package files with %%writefile, downloads MASSIVE 1.1 (Kaggle: Settings ->
Internet ON), and runs the phase scripts. Output: notebooks/*.ipynb
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJ = "/kaggle/working/toi_project"
URL = "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def writefile(rel: str) -> dict:
    body = (ROOT / rel).read_text(encoding="utf-8")
    return code(f"%%writefile {PROJ}/{rel}\n{body}")


def notebook(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 5,
    }


SETUP = code(f"""
import os, pathlib
for d in ["src/toi", "scripts", "tests", "data/raw", "outputs"]:
    pathlib.Path("{PROJ}", d).mkdir(parents=True, exist_ok=True)
pathlib.Path("{PROJ}/src/toi/__init__.py").touch()
os.chdir("{PROJ}")
print(os.getcwd(), "CPUs:", os.cpu_count())
""")

DOWNLOAD = code(f"""
# Requires Kaggle notebook setting: Internet ON. ~40 MB, official Amazon S3 source.
import urllib.request, hashlib, pathlib
tar = pathlib.Path("data/raw/amazon-massive-dataset-1.1.tar.gz")
if not tar.exists():
    urllib.request.urlretrieve("{URL}", tar)
print(tar, tar.stat().st_size, "bytes")
""")


# Content hash of the split definitions (independent of OS line endings / JSON formatting).
CANON = 'hashlib.sha256(json.dumps([[x["split_id"], x["unknown_intents"]] for x in json.load(open("outputs/phase1/splits.json", encoding="utf-8"))]).encode()).hexdigest()'


def splits_sha() -> str:
    specs = json.loads((ROOT / "outputs" / "phase1" / "splits.json").read_text(encoding="utf-8"))
    return hashlib.sha256(json.dumps([[x["split_id"], x["unknown_intents"]] for x in specs]).encode()).hexdigest()


def build_01() -> dict:
    sha = splits_sha()
    return notebook([
        md("""
# 01 · Data audit and split manifests
**Türkçe Niyet Sınıflandırmasında Klasik Makine Öğrenmesi Yöntemleriyle Bilinmeyen Niyetlerin Tespiti**

This notebook downloads Amazon MASSIVE 1.1, keeps only `tr-TR`, audits it, and generates the 60 frozen
known/unknown splits (R1 random, R2 scenario-holdout, R3 sibling-holdout × 50%/75% known × 10).

Before running: **Settings → Internet → ON**. Runtime: about 1 minute on CPU.
"""),
        SETUP,
        md("## Package code"),
        writefile("src/toi/data.py"),
        writefile("src/toi/splits.py"),
        writefile("src/toi/audit.py"),
        writefile("scripts/phase1_build.py"),
        writefile("tests/test_splits.py"),
        md("## Download and unit tests"),
        DOWNLOAD,
        code("!python -m unittest tests/test_splits.py -v"),
        md("## Audit + split generation"),
        code("!python scripts/phase1_build.py --tarball data/raw/amazon-massive-dataset-1.1.tar.gz"),
        md(f"""
## Reproducibility check
The splits are deterministic. The content hash of the split definitions (split ids + unknown intents) should equal the local reference:
`{sha}`
"""),
        code(f"""
import hashlib, json
sha = {CANON}
print(sha)
print("MATCHES local reference" if sha == "{sha}" else "DIFFERENT from local reference - check versions")
"""),
    ])


def build_02() -> dict:
    sha = splits_sha()
    return notebook([
        md("""
# 02 · Four classical pipelines + known-only conformal calibration
Pipelines: char TF-IDF → TruncatedSVD(256) → L2, then **LR / SVM / k-NN / GMM**; plus LR directly on
char TF-IDF and on word TF-IDF.

Protocol per split: hyper-parameters by 3-fold CV on **known train only**, refit, conformal p-values
calibrated on **known dev only**, reject if p ≤ 0.05 (target 95% known acceptance), evaluate on official test.

Before running: **Settings → Internet → ON**. Runtime: all 60 splits took 77 minutes on 14 local cores,
so expect about **4–5 hours on Kaggle's 4 CPUs** (within the 12-hour session limit; no GPU needed).
Set `QUICK = True` first to try 3 splits (about 15–20 minutes).
"""),
        SETUP,
        md("## Package code"),
        writefile("src/toi/data.py"),
        writefile("src/toi/splits.py"),
        writefile("src/toi/audit.py"),
        writefile("src/toi/models.py"),
        writefile("src/toi/evaluate.py"),
        writefile("scripts/phase1_build.py"),
        writefile("scripts/phase2_run.py"),
        writefile("tests/test_splits.py"),
        writefile("tests/test_evaluate.py"),
        md("## Data, tests, and the frozen splits (regenerated deterministically)"),
        DOWNLOAD,
        code("!python -m unittest discover -s tests"),
        code("!python scripts/phase1_build.py --tarball data/raw/amazon-massive-dataset-1.1.tar.gz > outputs/phase1_log.txt"),
        code(f"""
import hashlib, json
sha = {CANON}
assert sha == "{sha}", "splits differ from the frozen reference"
print("splits match the frozen reference")
"""),
        md("## Run"),
        code("""
import os
QUICK = False   # True -> 3 splits only
only = "--only R1_k75_s00 R2_k50_s00 R3_k75_s00" if QUICK else ""
!python scripts/phase2_run.py {only} --n-jobs {os.cpu_count()} --pipelines lsa_lr lsa_svm lsa_knn lsa_gmm char_lr word_lr
"""),
        md("## Results"),
        code("""
import pandas as pd
m = pd.read_csv("outputs/phase2/metrics.csv")
cols = ["unknown_macro_recall", "known_acceptance", "known_macro_f1", "auroc", "oscr"]
m.groupby(["regime", "known_ratio", "pipeline"])[cols].agg(["mean", "std"]).round(3)
"""),
        code("""
# zip everything for download (Output tab)
!cd /kaggle/working && zip -qr toi_outputs.zip toi_project/outputs && ls -lh toi_outputs.zip
"""),
    ])


def build_04() -> dict:
    sha = splits_sha()
    return notebook([
        md("""
# 04 · Fine-tuned BERTurk — neural reference baseline (GPU)
`dbmdz/bert-base-turkish-cased`, fine-tuned on **known intents only** for each frozen split.
Fixed protocol (no tuning on test or unknowns): lr 3e-5, batch 32, max_len 64, 5 epochs, best epoch chosen
on a 10% holdout of known train, conformal calibration on known dev, score = 1 − max softmax.

**How to run on Kaggle**
1. Settings → **Accelerator: GPU T4 x2** (or P100) and **Internet: ON**.
2. Click **Save Version → Save & Run All (Commit)**. It runs in the background (you can close the tab).
3. When it finishes, open the version → **Output** → download `berturk_outputs.zip` and send it to us.

Default plan: all 60 splits with seed 0, then seeds 1 and 2 on the 18 pre-fixed reference splits
(s00–s02 of every cell) = 96 runs, about **5 hours** on a T4. The run is resumable: finished runs are skipped.
"""),
        SETUP,
        md("## Package code"),
        writefile("src/toi/data.py"),
        writefile("src/toi/splits.py"),
        writefile("src/toi/audit.py"),
        writefile("src/toi/evaluate.py"),
        writefile("src/toi/finetune.py"),
        writefile("scripts/phase1_build.py"),
        writefile("scripts/berturk_run.py"),
        md("## Data and frozen splits"),
        DOWNLOAD,
        code("!python scripts/phase1_build.py --tarball data/raw/amazon-massive-dataset-1.1.tar.gz > outputs/phase1_log.txt"),
        code(f"""
import hashlib, json, torch
sha = {CANON}
assert sha == "{sha}", "splits differ from the frozen reference"
print("splits match the frozen reference")
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE - enable the GPU accelerator!")
"""),
        md("## Run (set `QUICK = True` for a 1-epoch test on one split, about 2 minutes)"),
        code("""
QUICK = False
if QUICK:
    !python scripts/berturk_run.py --only R1_k75_s00 --seeds 0 --epochs 1 --out outputs/berturk_quick
else:
    !python scripts/berturk_run.py --set all60 --seeds 0
    !python scripts/berturk_run.py --set ref18 --seeds 1 2
"""),
        md("## Results"),
        code("""
import pandas as pd, os
p = "outputs/berturk/metrics.csv" if os.path.exists("outputs/berturk/metrics.csv") else "outputs/berturk_quick/metrics.csv"
m = pd.read_csv(p)
cols = ["unknown_macro_recall", "known_acceptance", "known_macro_f1", "auroc", "oscr", "closed_set_acc_known"]
print(len(m), "runs")
m[m.seed == 0].groupby(["regime", "known_ratio"])[cols].mean().round(3)
"""),
        code("""
!cd /kaggle/working && zip -qr berturk_outputs.zip toi_project/outputs/berturk* && ls -lh berturk_outputs.zip
"""),
    ])


def main():
    out = ROOT / "notebooks"
    out.mkdir(exist_ok=True)
    for name, nb in [("01_data_and_splits.ipynb", build_01()), ("02_pipelines_calibration.ipynb", build_02()),
                     ("04_berturk_reference.ipynb", build_04())]:
        (out / name).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
        print("wrote", out / name)


if __name__ == "__main__":
    main()
