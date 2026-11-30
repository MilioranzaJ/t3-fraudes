from __future__ import annotations

import base64
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks/kaggle_transform_uniqueness.ipynb"
FILES = (
    "src/baselines/__init__.py",
    "src/baselines/keypoint.py",
    "src/baselines/panel_rootsift.py",
    "src/evaluation/__init__.py",
    "src/evaluation/recod_f1.py",
    "src/geometry/__init__.py",
    "src/geometry/transform_uniqueness.py",
    "data/splits/train.csv",
    "data/splits/val.csv",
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


INTRO = """# T3 — Teste de unicidade da transformação

Em vez de só contar pares casados, mede a **geometria** das correspondências do RootSIFT:

- `h1`, `h2`: pares explicados pela melhor e pela segunda melhor transformação afim (sem depender da orientação do par);
- `ratio21 = h2 / h1`: fraude tem uma transformação dominante; textura repetida tem várias;
- `periodic_ratio`: pares cujo deslocamento é múltiplo inteiro do deslocamento principal (rede periódica);
- `hull_fraction`: área coberta pela região casada;
- `log_scale`: mudança de escala da transformação (ampliações legítimas, como *insets*, têm escala diferente de 1).

Os limiares são escolhidos **no treino** (0 falso positivo nas 1.663 autênticas) e conferidos no **val** e nas 44 suplementares. O teste não está no notebook. Roda em **CPU (Accelerator None)**, cerca de 1 a 1,5 h. Input = competição.
"""

SETUP = """import base64, io, itertools, json, os, sys, time, zipfile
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

from src.evaluation.recod_f1 import optimal_f1
from src.geometry.transform_uniqueness import analyze

EXCLUDED_SUPPLEMENTAL = {"20833", "24032", "31168", "32575"}
print("CPUs:", os.cpu_count())
"""

DATA = """roots = sorted({p.parent for p in INPUT.glob("**/train_images") if p.is_dir()})
if not roots:
    raise FileNotFoundError("train_images não encontrado: adicione a competição em Add Input")
DATA_ROOT = roots[0]
train = pd.read_csv(CODE / "data/splits/train.csv", dtype=str, keep_default_na=False)
val = pd.read_csv(CODE / "data/splits/val.csv", dtype=str, keep_default_na=False)
supplemental = []
for image_path in sorted((DATA_ROOT / "supplemental_images").glob("*.png")):
    mask_path = DATA_ROOT / "supplemental_masks" / f"{image_path.stem}.npy"
    if image_path.stem not in EXCLUDED_SUPPLEMENTAL and mask_path.is_file():
        supplemental.append({"case_id": image_path.stem, "image_path": str(image_path.relative_to(DATA_ROOT)),
                             "mask_path": str(mask_path.relative_to(DATA_ROOT)), "label": "forged",
                             "split": "supplemental"})
supplemental = pd.DataFrame(supplemental, columns=train.columns)
print("Dados:", DATA_ROOT)
print(pd.concat([train, val, supplemental]).groupby(["split", "label"]).size().to_string())


def load_targets(row):
    if row["label"] != "forged":
        return []
    masks = np.load(DATA_ROOT / row["mask_path"], allow_pickle=False)
    if masks.ndim == 2:
        masks = masks[None]
    return [mask.astype(bool, copy=False) for mask in masks]


def record(row):
    cv2.setNumThreads(1)
    image = cv2.imread(str(DATA_ROOT / row["image_path"]), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(row["image_path"])
    result = analyze(image)
    targets = load_targets(row)
    output = {"case_id": row["case_id"], "split": row["split"], "label": row["label"], **result.features,
              "orig_has": bool(result.original_masks), "unique_has": bool(result.unique_masks)}
    output["orig_score"] = optimal_f1(result.original_masks, targets) if result.original_masks and targets else 0.0
    output["unique_score"] = optimal_f1(result.unique_masks, targets) if result.unique_masks and targets else 0.0
    return output


def run(frame, name):
    path = WORK / f"uniqueness_{name}.csv"
    start = time.perf_counter()
    records = Parallel(n_jobs=-1, verbose=10)(delayed(record)(row) for row in frame.to_dict("records"))
    result = pd.DataFrame(records)
    result.to_csv(path, index=False)
    print(f"{name}: {len(result)} imagens em {(time.perf_counter() - start) / 60:.1f} min -> {path}", flush=True)
    return result
"""

EXTRACT_EVAL = """val_records = run(val, "val")
supp_records = run(supplemental, "supplemental") if len(supplemental) else pd.DataFrame(columns=val_records.columns)
"""

EXTRACT_TRAIN = """train_records = run(train, "train")
"""

SEARCH = """GATES = (15, 20, 30, 40, 60, 80, 120, 160)
RATIOS = (0.2, 0.35, 0.5, 0.75, np.inf)
PERIODIC = (0.05, 0.15, 0.3, np.inf)
HULLS = (0.02, 0.05, 0.1, np.inf)
SCALES = (0.1, 0.25, np.inf)
DETECTORS = {"original": ("orig_verified", "orig_has", "orig_score"),
             "unique": ("h1", "unique_has", "unique_score")}


def evaluate(frame, detector, gate, ratio=np.inf, periodic=np.inf, hull=np.inf, scale=np.inf):
    count, has, score = DETECTORS[detector]
    flag = ((frame[count] >= gate) & frame[has] & (frame["ratio21"] <= ratio) & (frame["periodic_ratio"] <= periodic)
            & (frame["hull_fraction"] <= hull) & (frame["log_scale"] <= scale)).to_numpy()
    forged = frame["label"].eq("forged").to_numpy()
    values = np.where(forged, np.where(flag, frame[score].to_numpy(), 0.0), np.where(flag, 0.0, 1.0))
    return {"S": float(values.mean()) if len(values) else float("nan"), "FP": int((flag & ~forged).sum()),
            "detectadas": int((flag & forged).sum()), "forjadas": int(forged.sum())}


def select(detector, filters=True):
    grid = itertools.product(GATES, RATIOS if filters else (np.inf,), PERIODIC if filters else (np.inf,),
                             HULLS if filters else (np.inf,), SCALES if filters else (np.inf,))
    best = None
    for params in grid:
        result = evaluate(train_records, detector, *params)
        if result["FP"] > 0:
            continue
        key = (round(result["S"], 9), params[0], *(p if np.isfinite(p) else 1e9 for p in params[1:]))
        if best is None or key > best[0]:
            best = (key, params)
    return best[1]


def row(name, detector, params):
    t = evaluate(train_records, detector, *params)
    v = evaluate(val_records, detector, *params)
    s = evaluate(supp_records, detector, *params)
    labels = ("gate", "ratio21", "periodic", "hull", "log_scale")
    return {"variante": name, **{k: (p if np.isfinite(p) else "-") for k, p in zip(labels, params)},
            "S_treino": round(t["S"], 4), "FP_treino": t["FP"], "S_val": round(v["S"], 4), "FP_val": v["FP"],
            "detectadas_val": f"{v['detectadas']}/{v['forjadas']}", "oF1_supl": round(s["S"], 4),
            "detectadas_supl": s["detectadas"]}


inf = np.inf
original_gate = select("original", filters=False)
original_filters = select("original")
unique_gate = select("unique", filters=False)
unique_filters = select("unique")
rows = [
    row("RootSIFT conservador (referência, 120 pares)", "original", (120, inf, inf, inf, inf)),
    row("Original, limiar escolhido no treino", "original", original_gate),
    row("Original + testes de unicidade", "original", original_filters),
    row("Orientação livre (h1), só limiar", "unique", unique_gate),
    row("PROPOSTO: orientação livre + unicidade", "unique", unique_filters),
]
names = ("ratio21", "periodic", "hull", "log_scale")
for position, name in enumerate(names, start=1):
    if np.isfinite(unique_filters[position]):
        params = list(unique_filters)
        params[position] = inf
        rows.append(row(f"  ablação: proposto sem {name}", "unique", tuple(params)))
table = pd.DataFrame(rows)
authentic_val = val_records["label"].eq("authentic").mean()
print(f"Tudo autêntico: S_val {authentic_val:.4f}")
print(table.to_string(index=False))
"""

SAVE = """table.to_csv(WORK / "uniqueness_results.csv", index=False)
summary = {"selected_on": "train (0 FP)", "original_gate": original_gate, "original_filters": original_filters,
           "unique_gate": unique_gate, "unique_filters": unique_filters, "test_split_accessed": False,
           "table": table.to_dict(orient="records")}
(WORK / "uniqueness_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
print("Arquivos salvos em", WORK)
"""


def build() -> dict:
    return {
        "cells": [
            markdown(INTRO),
            code(SETUP.replace("__PAYLOAD__", payload())),
            code(DATA),
            code(EXTRACT_EVAL),
            code(EXTRACT_TRAIN),
            code(SEARCH),
            code(SAVE),
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
