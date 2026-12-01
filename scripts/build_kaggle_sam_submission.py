"""Package the shared final predictor as an offline Kaggle notebook."""
from __future__ import annotations

import json

import build_kaggle_uniqueness_notebook as base

FILES = tuple(name for name in base.FILES if not name.startswith("data/")) + (
    "src/geometry/sam_refine.py",
    "src/final_method/__init__.py",
    "src/final_method/pipeline.py",
    "src/final_method/score.py",
    "third_party/recodai_f1/__init__.py",
    "third_party/recodai_f1/official_metric.py",
)

SETUP = base.SETUP.split("from src.evaluation.recod_f1 import optimal_f1", 1)[0] + '''
import torch
from src.final_method.pipeline import main as run_pipeline

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def only(paths, description):
    paths = sorted(paths)
    if len(paths) != 1:
        raise RuntimeError(f"Esperava exatamente um {description}: {paths}")
    return paths[0]

SAM = only(INPUT.glob("**/sam_offline/config.json"), "checkpoint SAM").parent
'''

FROZEN_SETUP = '''
CONFIG = only(INPUT.glob("**/calibration.json"), "arquivo de calibração congelado")
ARGS = ["--sam-model-dir", str(SAM), "--config", str(CONFIG), "--device", DEVICE]
'''


def notebook(intro, cells, extra_files=(), *, requires_calibration=True):
    previous = base.FILES
    try:
        base.FILES = FILES + tuple(extra_files)
        setup = SETUP.replace("__PAYLOAD__", base.payload())
        if requires_calibration:
            setup += FROZEN_SETUP
    finally:
        base.FILES = previous
    notebook_cells = [base.markdown(intro), base.code(setup), *[base.code(cell) for cell in cells]]
    for index, cell in enumerate(notebook_cells):
        cell["id"] = f"t3-cell-{index}"
    return {
        "cells": notebook_cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4, "nbformat_minor": 5,
    }


def write(name, document):
    path = base.ROOT / "notebooks" / name
    path.write_text(json.dumps(document, indent=1, ensure_ascii=False) + "\n")
    print(path)


if __name__ == "__main__":
    write("kaggle_sam_submission.ipynb", notebook(
        "# T3 — Submissão final\n\nInternet Off. Anexe a competição, sam_offline e calibration.json. "
        "A predição verifica os hashes do SAM registrados na calibração.",
        ['''dataset = only({p.parent for p in INPUT.glob("**/test_images") if p.is_dir()}, "dataset de teste")
raw = WORK / "predictions.csv"
run_pipeline(["predict", "--image-dir", str(dataset / "test_images"), "--output", str(raw), *ARGS])
pred = pd.read_csv(raw, dtype=str, keep_default_na=False)
sample = pd.read_csv(dataset / "sample_submission.csv", dtype=str, keep_default_na=False)
if set(sample.case_id) != set(pred.case_id):
    raise ValueError("IDs divergentes do sample_submission.")
result = sample[["case_id"]].merge(pred, on="case_id", validate="one_to_one")
result.to_csv(WORK / "submission.csv", index=False)
'''],
    ))
