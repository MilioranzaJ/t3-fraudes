from __future__ import annotations

import base64
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {
    "unique": {"output": "notebooks/kaggle_unique_rootsift_submission.ipynb", "gate": 120,
               "displacement": 0.0, "periodic": "float(\"inf\")",
               "merge": False, "title": "RootSIFT com orientação livre (h1 ≥ 120)",
               "text": "Regra escolhida no treino com 0 falso positivo nas 1.663 autênticas: máscaras só com pelo menos 120 pares explicados pela transformação. Val: S 0,4992 (0 FP). Suplementares: oF1 0,1339."},
    "geometric": {"output": "notebooks/kaggle_geometric_rule_submission.ipynb", "gate": 40,
                  "displacement": 0.15, "periodic": "0.4",
                  "merge": False, "title": "RootSIFT com orientação livre + regra geométrica",
                  "text": "Regra escolhida no treino com 0 falso positivo nas 1.663 autênticas: pelo menos 40 pares explicados pela transformação, deslocamento da cópia de pelo menos 15% da diagonal e no máximo 40% de pares em deslocamentos periódicos. Treino: S 0,5053 (0 FP). Val: S 0,5056 (1 FP, 109/413)."},
    "unique_merged": {"output": "notebooks/kaggle_unique_merged_submission.ipynb", "gate": 120,
                      "displacement": 0.0, "periodic": "float(\"inf\")", "merge": True,
                      "title": "RootSIFT com orientação livre (h1 ≥ 120) e máscaras unidas",
                      "text": "Mesma regra da orientação livre (h1 ≥ 120, 0 falso positivo no treino e no val), mas a origem e a cópia são enviadas como uma única instância (união das duas máscaras). As imagens marcadas são as mesmas; só muda a máscara."},
}
FILES = (
    "src/baselines/__init__.py",
    "src/baselines/keypoint.py",
    "src/baselines/panel_rootsift.py",
    "src/evaluation/__init__.py",
    "src/evaluation/recod_f1.py",
    "src/geometry/__init__.py",
    "src/geometry/transform_uniqueness.py",
)


def payload() -> str:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for relative in FILES:
            info = zipfile.ZipInfo(relative, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, (ROOT / relative).read_bytes())
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def code(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": source.splitlines(keepends=True)}


def markdown(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


INTRO = """# T3 — Submissão: __TITLE__

Mesmo detector RootSIFT global da submissão conservadora, mas a transformação afim é estimada sem depender da orientação dos pares (A→B ou B→A). __TEXT__

Requisitos: **Internet desligada**, **Accelerator None**, input = competição.
"""

SETUP = """import base64, io, json, os, sys, time, zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

WORK = Path(os.environ.get("KAGGLE_WORKING_DIR", "/kaggle/working"))
INPUT = Path(os.environ.get("KAGGLE_INPUT_DIR", "/kaggle/input"))
WORK.mkdir(parents=True, exist_ok=True)
CODE = WORK / "t3_code"
PAYLOAD = "__PAYLOAD__"
with zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))) as archive:
    archive.extractall(CODE)
sys.path.insert(0, str(CODE))

from src.evaluation.recod_f1 import rle_encode
from src.geometry.transform_uniqueness import analyze

H1_GATE = __GATE__
MIN_DISPLACEMENT = __DISPLACEMENT__
MAX_PERIODIC = __PERIODIC__
MERGE = __MERGE__
"""

PREDICT = """roots = sorted({p.parent for p in INPUT.glob("**/test_images") if p.is_dir()})
if len(roots) != 1:
    raise RuntimeError(f"Esperava um dataset com test_images; encontrei: {roots}")
DATASET = roots[0]
suffixes = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
test_paths = sorted(p for p in (DATASET / "test_images").rglob("*") if p.suffix.lower() in suffixes)
print("dataset:", DATASET, "imagens:", len(test_paths))


def predict(path):
    cv2.setNumThreads(1)
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    result = analyze(image)
    features = result.features
    accepted = (bool(result.unique_masks) and features["h1"] >= H1_GATE
                and features["displacement_fraction"] >= MIN_DISPLACEMENT and features["periodic_ratio"] <= MAX_PERIODIC)
    masks = [np.logical_or.reduce(result.unique_masks)] if MERGE and result.unique_masks else result.unique_masks
    annotation = rle_encode(masks) if accepted else "authentic"
    if not annotation:
        accepted, annotation = False, "authentic"
    return {"case_id": path.stem, "annotation": annotation, "accepted": accepted,
            "h1": int(result.features["h1"]), "seconds": result.features["seconds"]}


start = time.perf_counter()
diagnostics = pd.DataFrame(Parallel(n_jobs=-1, verbose=10)(delayed(predict)(p) for p in test_paths))
elapsed = time.perf_counter() - start
"""

WRITE = """submission = diagnostics[["case_id", "annotation"]].copy()
sample_path = DATASET / "sample_submission.csv"
if sample_path.exists():
    sample = pd.read_csv(sample_path, dtype={"case_id": str})
    submission["case_id"] = submission["case_id"].astype(str)
    submission = sample[["case_id"]].merge(submission, on="case_id", how="left", validate="one_to_one")
    if submission["annotation"].isna().any():
        raise RuntimeError("Há IDs do sample_submission sem predição")
submission.to_csv(WORK / "submission.csv", index=False)
diagnostics.to_csv(WORK / "unique_rootsift_diagnostics.csv", index=False)
report = {"method": "unique_orientation_rootsift", "h1_gate": H1_GATE, "min_displacement": MIN_DISPLACEMENT,
          "max_periodic": MAX_PERIODIC, "merge": MERGE, "images": len(submission),
          "flagged": int(diagnostics["accepted"].sum()) if len(diagnostics) else 0,
          "total_seconds": round(elapsed, 1)}
(WORK / "unique_rootsift_report.json").write_text(json.dumps(report, indent=2) + "\\n")
print(json.dumps(report, indent=2))
submission.head()
"""


def build(variant: dict) -> dict:
    intro = INTRO.replace("__TITLE__", variant["title"]).replace("__TEXT__", variant["text"])
    setup = (SETUP.replace("__PAYLOAD__", payload()).replace("__GATE__", str(variant["gate"]))
             .replace("__DISPLACEMENT__", str(variant["displacement"])).replace("__PERIODIC__", variant["periodic"]).replace("__MERGE__", str(variant["merge"])))
    return {
        "cells": [markdown(intro), code(setup), code(PREDICT), code(WRITE)],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    for variant in VARIANTS.values():
        output = ROOT / variant["output"]
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(build(variant), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(output)


if __name__ == "__main__":
    main()
