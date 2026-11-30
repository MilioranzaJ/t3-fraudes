from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.evaluation.recod_f1 import optimal_f1, rle_decode


def load_targets(row: dict, root: Path) -> list[np.ndarray]:
    if row["label"] != "forged":
        return []
    masks = np.load(root / row["mask_path"], allow_pickle=False)
    if masks.ndim == 2:
        masks = masks[None]
    return [mask.astype(bool, copy=False) for mask in masks]


def score(predictions: pd.DataFrame, split: pd.DataFrame, root: Path) -> dict:
    merged = split.merge(predictions[["image_path", "annotation"]], on="image_path", how="left", validate="one_to_one")
    if merged["annotation"].isna().any():
        raise SystemExit(f"{int(merged['annotation'].isna().sum())} imagens do split sem predição")
    scores, flagged = [], []
    for row in merged.to_dict("records"):
        shape = cv2.imread(str(root / row["image_path"]), cv2.IMREAD_GRAYSCALE).shape
        masks = rle_decode(row["annotation"], shape)
        scores.append(optimal_f1(masks, load_targets(row, root)))
        flagged.append(bool(masks))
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


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Calcula S (oF1 oficial) e métricas complementares de um CSV de predições")
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--split-csv", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output", default="")
    args = parser.parse_args(argv)
    result = score(pd.read_csv(args.predictions, dtype=str, keep_default_na=False),
                   pd.read_csv(args.split_csv, dtype=str, keep_default_na=False), Path(args.data_root))
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
