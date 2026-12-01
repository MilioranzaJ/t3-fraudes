from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from third_party.recodai_f1.official_metric import evaluate_single_image, oF1_score, rle_encode


def load_targets(row: dict, root: Path) -> list[np.ndarray]:
    if row["label"] != "forged":
        return []
    masks = np.load(root / row["mask_path"], allow_pickle=False)
    if masks.ndim == 2:
        masks = masks[None]
    return [mask.astype(bool, copy=False) for mask in masks]


def mask_score(masks, targets):
    if not masks or not targets:
        return float(not masks and not targets)
    return float(oF1_score(masks, targets))


def score(predictions: pd.DataFrame, split: pd.DataFrame, root: Path) -> dict:
    if len(predictions) != len(split) or set(predictions["image_path"]) != set(split["image_path"]):
        raise ValueError("As predições devem cobrir exatamente as imagens do split.")
    merged = split.merge(predictions[["image_path", "case_id", "annotation"]],
                         on=["image_path", "case_id"], validate="one_to_one")
    if len(merged) != len(split):
        raise ValueError("Há predições com case_id divergente para a imagem.")
    if not merged["annotation"].fillna("").str.strip().ne("").all():
        raise ValueError("Há imagens do split sem anotação.")
    scores, flagged = [], []
    for row in merged.to_dict("records"):
        predicted_forged = row["annotation"] != "authentic"
        forged = row["label"] == "forged"
        flagged.append(predicted_forged)
        if predicted_forged and forged:
            shape = cv2.imread(str(root / row["image_path"]), cv2.IMREAD_GRAYSCALE).shape
            targets = load_targets(row, root)
            scores.append(evaluate_single_image(rle_encode(targets), row["annotation"], json.dumps(shape)))
        else:
            scores.append(float(predicted_forged == forged))
    scores, flagged = np.array(scores), np.array(flagged)
    forged = merged["label"].eq("forged").to_numpy()
    tp, fp = int((flagged & forged).sum()), int((flagged & ~forged).sum())
    fn, tn = int((~flagged & forged).sum()), int((~flagged & ~forged).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"S": float(scores.mean()), "imagens": int(len(merged)),
            "acuracia": (tp + tn) / len(merged), "precisao": precision, "revocacao": recall,
            "F1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "matriz_confusao": {"VP": tp, "FP": fp, "FN": fn, "VN": tn},
            "oF1_medio_forjadas_detectadas": float(scores[flagged & forged].mean()) if tp else 0.0}


def read_predictions(path: Path) -> pd.DataFrame:
    predictions = pd.read_csv(path, dtype=str, keep_default_na=False)
    if {"case_id", "image_path", "annotation"}.issubset(predictions.columns):
        # Older exports already carry the per-image identifier.
        return predictions
    if list(predictions.columns) != ["case_id", "annotation"]:
        raise ValueError("Esperadas as colunas case_id,annotation.")
    manifest = pd.read_csv(path.with_suffix(".manifest.csv"), dtype=str, keep_default_na=False)
    if not predictions["case_id"].equals(manifest["case_id"]):
        raise ValueError("A ordem dos casos diverge do manifesto.")
    return predictions.assign(image_path=manifest["image_path"])


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Calcula S (oF1 oficial) e métricas complementares de um CSV de predições")
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--split-csv", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output", default="")
    parser.add_argument("--baseline-predictions")
    args = parser.parse_args(argv)
    split = pd.read_csv(args.split_csv, dtype=str, keep_default_na=False)
    root = Path(args.data_root)
    result = score(read_predictions(Path(args.predictions)), split, root)
    result["baseline_all_authentic_S"] = float(split["label"].eq("authentic").mean())
    if args.baseline_predictions:
        result["baseline_rootsift"] = score(read_predictions(Path(args.baseline_predictions)), split, root)
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
