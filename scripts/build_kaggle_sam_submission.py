from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_kaggle_uniqueness_notebook as base

base.FILES = tuple(f for f in base.FILES if not f.startswith("data/")) + ("src/geometry/sam_refine.py",)
ROOT = base.ROOT
OUTPUT = ROOT / "notebooks/kaggle_sam_submission.ipynb"

INTRO = """# T3 — Submissão: orientação livre (h1 ≥ 120) + máscara unida refinada pelo SAM

Mesmas imagens marcadas do método de 0,2749. A máscara de cada lado (origem e cópia) passa a ser a do **SAM** (`facebook/sam-vit-base`, pré-treinado genérico, sem dados da competição) com a caixa dos pontos casados como prompt, recortada perto desses pontos; as duas vão como uma instância. Variante escolhida no treino (oF1 nas detectadas 0,832 → 0,859) e confirmada no val (0,819 → 0,839) e nas suplementares (0,572 → 0,593). Se o SAM devolver máscara vazia, usa a máscara anterior.

Requisitos: **Internet desligada**, **GPU T4** se possível (CPU funciona, mais lento), inputs = competição + **Output do notebook `kaggle_sam_refine`** (pasta `sam_offline`).
"""

SETUP = base.SETUP.replace("from src.geometry.transform_uniqueness import analyze\n",
                           "from src.evaluation.recod_f1 import rle_encode\n"
                           "from src.geometry.sam_refine import SamRefiner, base_detection, refined_variants\n")
SETUP = SETUP.replace('EXCLUDED_SUPPLEMENTAL = {"20833", "24032", "31168", "32575"}\n',
                      'H1_GATE = 120\nVARIANT = "sam_and_hull"\nTIME_BUDGET_HOURS = 7.0\n')

PREDICT = """import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(os.cpu_count())
local = sorted(p.parent for p in INPUT.glob("**/sam_offline/config.json"))
if not local:
    raise FileNotFoundError("Adicione como input o Output do notebook kaggle_sam_refine (pasta sam_offline)")
refiner = SamRefiner(str(local[0]), DEVICE)
print("SAM:", local[0], "| dispositivo:", DEVICE)

roots = sorted({p.parent for p in INPUT.glob("**/test_images") if p.is_dir()})
if len(roots) != 1:
    raise RuntimeError(f"Esperava um dataset com test_images; encontrei: {roots}")
DATASET = roots[0]
suffixes = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
test_paths = sorted(p for p in (DATASET / "test_images").rglob("*") if p.suffix.lower() in suffixes)
print("dataset:", DATASET, "imagens:", len(test_paths))


def detect(path):
    cv2.setNumThreads(1)
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    detection = base_detection(image)
    accepted = bool(detection["masks"]) and detection["h1"] >= H1_GATE
    return path, detection if accepted else None, detection["h1"]


start = time.perf_counter()
detections = Parallel(n_jobs=-1, verbose=5)(delayed(detect)(p) for p in test_paths)
records = []
for path, detection, h1 in detections:
    if detection is None:
        records.append({"case_id": path.stem, "annotation": "authentic", "source": "authentic", "h1": h1})
        continue
    hull = [np.logical_or.reduce(detection["masks"])]
    masks, source = hull, "hull"
    if (time.perf_counter() - start) / 3600 < TIME_BUDGET_HOURS:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        refined = refined_variants(image, detection, refiner).get(VARIANT, [])
        if refined and refined[0].any():
            masks, source = refined, "sam"
    records.append({"case_id": path.stem, "annotation": rle_encode(masks) or "authentic", "source": source, "h1": h1})
diagnostics = pd.DataFrame(records)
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
diagnostics.to_csv(WORK / "sam_submission_diagnostics.csv", index=False)
report = {"method": "unique_rootsift_merged_sam_and_hull", "h1_gate": H1_GATE, "variant": VARIANT, "device": DEVICE,
          "images": len(submission), "sources": diagnostics["source"].value_counts().to_dict() if len(diagnostics) else {},
          "total_seconds": round(elapsed, 1)}
(WORK / "sam_submission_report.json").write_text(json.dumps(report, indent=2) + "\\n")
print(json.dumps(report, indent=2))
submission.head()
"""


def build() -> dict:
    return {"cells": [base.markdown(INTRO), base.code(SETUP.replace("__PAYLOAD__", base.payload())),
                      base.code(PREDICT), base.code(WRITE)],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    OUTPUT.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(OUTPUT)
