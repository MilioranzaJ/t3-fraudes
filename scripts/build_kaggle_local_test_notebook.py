from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_kaggle_uniqueness_notebook as base

base.FILES = tuple(f for f in base.FILES if not f.startswith("data/splits/")) + ("src/geometry/sam_refine.py", "data/splits/test.csv")
ROOT = base.ROOT
OUTPUT = ROOT / "notebooks/kaggle_local_test.ipynb"

INTRO = """# T3 — Avaliação única no teste local (15%)

**Rode este notebook uma única vez**, depois de congelar o método. Nada aqui pode ser usado para mudar o método.

Método congelado (Kaggle privado 0,2754): RootSIFT global com estimativa da transformação afim independente da orientação dos pares, máscaras só com pelo menos 120 pares explicados pela transformação, máscara de cada lado refinada pelo SAM (caixa dos pontos como prompt, recortada perto dos pontos) e origem + cópia enviadas como **uma** instância. Escolhas feitas no treino/val.

Na mesma passada (ablação no teste): tudo autêntico, RootSIFT conservador (orientação original, duas máscaras) e orientação livre com máscara unida sem SAM (Kaggle 0,2749).

Saídas: `predicoes_teste.csv` (colunas `case_id`, `image_path`, `annotation`), `resultados_teste.json` e `metricas_teste.md`.

Requisitos: **Internet Off**, **GPU T4** se possível (CPU também funciona), inputs = competição + **Output do notebook `kaggle_sam_refine`** (pasta `sam_offline`). Cerca de 30 a 60 min.
"""

GUARD = """RODAR_TESTE = False
if not RODAR_TESTE:
    raise RuntimeError("Troque RODAR_TESTE para True somente quando o método estiver congelado. O teste é usado uma vez.")
"""

SETUP = base.SETUP.replace('EXCLUDED_SUPPLEMENTAL = {"20833", "24032", "31168", "32575"}\n', "H1_GATE = 120\n")

DATA = """import platform
roots = sorted({p.parent for p in INPUT.glob("**/train_images") if p.is_dir()})
if not roots:
    raise FileNotFoundError("train_images não encontrado: adicione a competição em Add Input")
DATA_ROOT = roots[0]
test = pd.read_csv(CODE / "data/splits/test.csv", dtype=str, keep_default_na=False)
assert test["split"].eq("test").all()
print("Teste:", len(test), "imagens |", test["label"].value_counts().to_dict())


def load_targets(row):
    if row["label"] != "forged":
        return []
    masks = np.load(DATA_ROOT / row["mask_path"], allow_pickle=False)
    if masks.ndim == 2:
        masks = masks[None]
    return [mask.astype(bool, copy=False) for mask in masks]
"""

PREDICT = """import torch
from src.evaluation.recod_f1 import rle_decode, rle_encode
from src.geometry.sam_refine import SamRefiner, base_detection, refined_variants

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
local = sorted(p.parent for p in INPUT.glob("**/sam_offline/config.json"))
if not local:
    raise FileNotFoundError("Adicione como input o Output do notebook kaggle_sam_refine (pasta sam_offline)")


def predict(row):
    cv2.setNumThreads(1)
    image = cv2.imread(str(DATA_ROOT / row["image_path"]), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(row["image_path"])
    result = analyze(image)
    features = result.features
    detection = base_detection(image)
    accepted = bool(detection["masks"]) and detection["h1"] >= H1_GATE
    hull = rle_encode([np.logical_or.reduce(detection["masks"])]) if accepted else "authentic"
    baseline_accepted = bool(result.original_masks) and features["orig_verified"] >= H1_GATE
    baseline = rle_encode(result.original_masks) if baseline_accepted else "authentic"
    return {"case_id": row["case_id"], "image_path": row["image_path"], "hull_annotation": hull or "authentic",
            "baseline_annotation": baseline or "authentic", "h1": int(detection["h1"]),
            "detection": detection if accepted else None,
            "orig_verified": int(features["orig_verified"]), "seconds": features["seconds"],
            "height": image.shape[0], "width": image.shape[1]}


start = time.perf_counter()
predictions = pd.DataFrame(Parallel(n_jobs=-1, verbose=5)(delayed(predict)(r) for r in test.to_dict("records")))
torch.set_num_threads(os.cpu_count())
refiner = SamRefiner(str(local[0]), DEVICE)
final = []
for row in predictions.to_dict("records"):
    annotation = row["hull_annotation"]
    if row["detection"] is not None:
        image = cv2.imread(str(DATA_ROOT / row["image_path"]), cv2.IMREAD_COLOR)
        refined = refined_variants(image, row["detection"], refiner).get("sam_and_hull", [])
        if refined and refined[0].any():
            annotation = rle_encode(refined) or annotation
    final.append(annotation)
predictions["annotation"] = final
predictions = predictions.drop(columns=["detection"])
TOTAL_SECONDS = time.perf_counter() - start
predictions[["case_id", "image_path", "annotation"]].to_csv(WORK / "predicoes_teste.csv", index=False)
print(f"{len(predictions)} imagens em {TOTAL_SECONDS / 60:.1f} min -> {WORK / 'predicoes_teste.csv'}")
"""

SCORE = """def score_csv(frame, column):
    scores, flagged = [], []
    for row, prediction in zip(test.to_dict("records"), frame[column]):
        masks = rle_decode(prediction, (int(frame.loc[frame["image_path"] == row["image_path"], "height"].iloc[0]),
                                        int(frame.loc[frame["image_path"] == row["image_path"], "width"].iloc[0])))
        scores.append(optimal_f1(masks, load_targets(row)))
        flagged.append(bool(masks))
    return np.array(scores), np.array(flagged)


predictions = predictions.set_index("image_path").loc[test["image_path"]].reset_index()
forged = test["label"].eq("forged").to_numpy()
method_scores, method_flag = score_csv(predictions, "annotation")
baseline_scores, baseline_flag = score_csv(predictions, "baseline_annotation")
hull_scores, hull_flag = score_csv(predictions, "hull_annotation")
authentic_scores = np.where(forged, 0.0, 1.0)


def detection(flag):
    tp, fp = int((flag & forged).sum()), int((flag & ~forged).sum())
    fn, tn = int((~flag & forged).sum()), int((~flag & ~forged).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"acuracia": (tp + tn) / len(flag), "precisao": precision, "revocacao": recall,
            "F1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "matriz_confusao": {"VP": tp, "FP": fp, "FN": fn, "VN": tn}}


def bootstrap(gain, groups, repetitions=5000, seed=2026):
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in unique}
    samples = []
    for _ in range(repetitions):
        chosen = rng.choice(unique, size=len(unique), replace=True)
        rows = np.concatenate([index[g] for g in chosen])
        samples.append(gain[rows].mean())
    samples = np.array(samples)
    return {"ganho": float(gain.mean()), "ic95": [float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))],
            "p_ganho_menor_igual_zero": float((samples <= 0).mean())}


groups = test["case_id"].to_numpy()
results = {
    "data_utc": pd.Timestamp.utcnow().isoformat(),
    "imagens": int(len(test)), "autenticas": int((~forged).sum()), "forjadas": int(forged.sum()),
    "S": {"metodo": float(method_scores.mean()), "sem_sam": float(hull_scores.mean()),
          "rootsift_conservador": float(baseline_scores.mean()), "tudo_autentico": float(authentic_scores.mean())},
    "deteccao": {"metodo": detection(method_flag), "sem_sam": detection(hull_flag),
                 "rootsift_conservador": detection(baseline_flag)},
    "oF1_medio_forjadas_detectadas": {
        "metodo": float(method_scores[method_flag & forged].mean()) if (method_flag & forged).any() else 0.0,
        "sem_sam": float(hull_scores[hull_flag & forged].mean()) if (hull_flag & forged).any() else 0.0,
        "rootsift_conservador": float(baseline_scores[baseline_flag & forged].mean()) if (baseline_flag & forged).any() else 0.0},
    "ganho_sobre_tudo_autentico": bootstrap(method_scores - authentic_scores, groups),
    "ganho_sobre_rootsift_conservador": bootstrap(method_scores - baseline_scores, groups),
    "ganho_do_sam": bootstrap(method_scores - hull_scores, groups),
    "tempo": {"segundos_por_imagem": TOTAL_SECONDS / len(test), "total_min": TOTAL_SECONDS / 60,
              "cpus": os.cpu_count(), "dispositivo_sam": DEVICE, "plataforma": platform.platform(),
              "processador": platform.processor()},
}
(WORK / "resultados_teste.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
lines = ["| Método | S | Acurácia | Precisão | Revocação | F1 | oF1 detectadas |", "|---|---|---|---|---|---|---|",
         f"| Tudo autêntico | {results['S']['tudo_autentico']:.4f} | {(~forged).mean():.4f} | — | 0 | — | — |"]
for key, name in (("rootsift_conservador", "RootSIFT conservador"), ("sem_sam", "Orientação livre + máscara unida"),
                  ("metodo", "**Método final (+ SAM)**")):
    d = results["deteccao"][key]
    lines.append(f"| {name} | {results['S'][key]:.4f} | {d['acuracia']:.4f} | {d['precisao']:.4f} | "
                 f"{d['revocacao']:.4f} | {d['F1']:.4f} | {results['oF1_medio_forjadas_detectadas'][key]:.4f} |")
(WORK / "metricas_teste.md").write_text("\\n".join(lines) + "\\n")
print("\\n".join(lines))
print()
print(json.dumps({k: results[k] for k in ("deteccao", "ganho_sobre_tudo_autentico", "ganho_sobre_rootsift_conservador",
                                         "ganho_do_sam", "tempo")},
                 indent=2, ensure_ascii=False))
"""


def build() -> dict:
    return {
        "cells": [
            base.markdown(INTRO),
            base.code(GUARD),
            base.code(SETUP.replace("__PAYLOAD__", base.payload())),
            base.code(DATA),
            base.code(PREDICT),
            base.code(SCORE),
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
