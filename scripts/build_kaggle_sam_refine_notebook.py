from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_kaggle_uniqueness_notebook as base

base.FILES = tuple(f for f in base.FILES if not f.startswith("data/")) + (
    "src/geometry/sam_refine.py", "data/flagged_base120.csv",
    "src/final_method/__init__.py", "src/final_method/score.py",
    "third_party/recodai_f1/__init__.py", "third_party/recodai_f1/official_metric.py")
ROOT = base.ROOT
OUTPUT = ROOT / "notebooks/kaggle_sam_refine.ipynb"

INTRO = """# T3 — Refinar as máscaras com SAM (modelo pré-treinado genérico)

Lição das submissões: no Kaggle, o que funciona é **melhorar as máscaras**, não marcar mais imagens. Aqui o conjunto de imagens marcadas fica **exatamente** o mesmo do método atual (orientação livre, h1 ≥ 120 — Kaggle 0,2749); só muda o desenho da máscara.

O **SAM** (Segment Anything, Meta, pesos públicos `facebook/sam-vit-base`, treinados no SA-1B — sem nenhum dado da competição) recebe como prompt a caixa em volta dos pontos casados da origem e da cópia. Variantes:

- `hull`: máscara atual (fecho dos pontos), para referência;
- `sam`: máscara do SAM;
- `sam_and_hull`: SAM recortado perto da região dos pontos;
- `sam_or_hull`: união das duas;
- `sam_points`: SAM com caixa + 8 pontos positivos.

Roda só nas imagens que o método atual já marca (398 do treino, 86 do val, 26 suplementares). Este notebook registra o diagnóstico histórico e prepara o SAM. A seleção da nova versão é feita por `scripts/train.sh` na validação.

Requisitos: **Internet ligada** (baixa o SAM), **GPU T4** se possível (com CPU funciona, mas leva várias horas), input = competição. O modelo é salvo no Output (`sam_offline`) para a submissão rodar sem internet.
"""

SETUP = base.SETUP.replace("from src.geometry.transform_uniqueness import analyze\n",
                           "from src.geometry.sam_refine import VARIANTS, SamRefiner, base_detection, refined_variants\n")

SETUP = SETUP.replace("from src.evaluation.recod_f1 import optimal_f1",
                      "from src.final_method.score import mask_score as optimal_f1")

DATA = """import torch
roots = sorted({p.parent for p in INPUT.glob("**/train_images") if p.is_dir()})
if not roots:
    raise FileNotFoundError("train_images não encontrado: adicione a competição em Add Input")
DATA_ROOT = roots[0]
flagged = pd.read_csv(CODE / "data/flagged_base120.csv", dtype=str, keep_default_na=False)
flagged["image_path"] = np.where(flagged["split"].eq("supplemental"), "supplemental_images/" + flagged["case_id"] + ".png",
                                 "train_images/forged/" + flagged["case_id"] + ".png")
flagged["mask_path"] = np.where(flagged["split"].eq("supplemental"), "supplemental_masks/" + flagged["case_id"] + ".npy",
                                "train_masks/" + flagged["case_id"] + ".npy")
print(flagged.groupby("split").size().to_dict())

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(os.cpu_count())
SAM_DIR = WORK / "sam_offline"
local = sorted(p.parent for p in INPUT.glob("**/sam_offline/config.json"))
if local:
    SAM_DIR = local[0]
elif not (SAM_DIR / "config.json").exists():
    from transformers import SamModel, SamProcessor
    SamModel.from_pretrained("facebook/sam-vit-base").save_pretrained(SAM_DIR)
    SamProcessor.from_pretrained("facebook/sam-vit-base").save_pretrained(SAM_DIR)
refiner = SamRefiner(str(SAM_DIR), DEVICE)
print("SAM:", SAM_DIR, "| dispositivo:", DEVICE)


def load_targets(row):
    masks = np.load(DATA_ROOT / row["mask_path"], allow_pickle=False)
    if masks.ndim == 2:
        masks = masks[None]
    return [mask.astype(bool, copy=False) for mask in masks]
"""

LOOP = """records = []
start = time.perf_counter()
for number, row in enumerate(flagged.to_dict("records"), 1):
    image = cv2.imread(str(DATA_ROOT / row["image_path"]), cv2.IMREAD_COLOR)
    detection = base_detection(image)
    targets = load_targets(row)
    variants = refined_variants(image, detection, refiner) if detection["h1"] >= 120 and detection["masks"] else {}
    record = {"case_id": row["case_id"], "split": row["split"], "targets": len(targets), "h1": detection["h1"],
              "reference": float(row["mrg1_off"])}
    for name in VARIANTS:
        record[name] = optimal_f1(variants.get(name, []), targets) if variants.get(name) else 0.0
    records.append(record)
    if number % 25 == 0 or number == len(flagged):
        elapsed = (time.perf_counter() - start) / 60
        print(f"{number}/{len(flagged)} | {elapsed:.1f} min | faltam ~{elapsed / number * (len(flagged) - number):.0f} min",
              flush=True)
        pd.DataFrame(records).to_csv(WORK / "sam_records.csv", index=False)
records = pd.DataFrame(records)
records.to_csv(WORK / "sam_records.csv", index=False)
"""

TABLE = """TOTALS = {"train": 3588, "val": 770, "supplemental": 44}
BASE_S = {"train": 0.5558, "val": 0.5551, "supplemental": 0.3377}
print("Confere a máscara atual (hull deve bater com reference):",
      round(float((records["hull"] - records["reference"]).abs().max()), 4))
rows = []
for name in VARIANTS:
    line = {"variante": name}
    for split, frame in records.groupby("split"):
        line[f"oF1_detectadas_{split}"] = round(frame[name].mean(), 4)
        line[f"S_{split}"] = round(BASE_S[split] + (frame[name].mean() - frame["hull"].mean()) * len(frame) / TOTALS[split], 4)
    rows.append(line)
table = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(table.to_string(index=False))
best = table.sort_values("oF1_detectadas_train", ascending=False).iloc[0]["variante"]
print()
print("Variante escolhida no treino:", best)
print("Por número de instâncias verdadeiras (treino):")
print(records[records["split"].eq("train")].groupby("targets")[list(VARIANTS)].mean().round(3).to_string())
table.to_csv(WORK / "sam_results.csv", index=False)
"""


def build() -> dict:
    return {
        "cells": [
            base.markdown(INTRO),
            base.code(SETUP.replace("__PAYLOAD__", base.payload())),
            base.code(DATA),
            base.code(LOOP),
            base.code(TABLE),
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    OUTPUT.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
