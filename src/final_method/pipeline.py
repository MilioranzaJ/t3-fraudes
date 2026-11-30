from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.evaluation.recod_f1 import optimal_f1, rle_encode
from src.geometry.sam_refine import VARIANTS, SamRefiner, base_detection, refined_variants

GATES = (60, 80, 100, 120, 140, 160, 200)
SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


@dataclass(frozen=True)
class FinalConfig:
    h1_gate: int = 120
    sam_variant: str = "sam_and_hull"
    sam_model: str = "facebook/sam-vit-base"


def read_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return image


def load_targets(row: dict, root: Path) -> list[np.ndarray]:
    if row["label"] != "forged":
        return []
    masks = np.load(root / row["mask_path"], allow_pickle=False)
    if masks.ndim == 2:
        masks = masks[None]
    return [mask.astype(bool, copy=False) for mask in masks]


def detect(path: Path) -> tuple[Path, dict]:
    cv2.setNumThreads(1)
    return path, base_detection(read_image(path))


def hull_masks(detection: dict) -> list[np.ndarray]:
    return [np.logical_or.reduce(detection["masks"])] if detection["masks"] else []


def final_masks(path: Path, detection: dict, config: FinalConfig, refiner: SamRefiner | None) -> tuple[list, str]:
    if not detection["masks"] or detection["h1"] < config.h1_gate:
        return [], "authentic"
    hull = hull_masks(detection)
    if refiner is None:
        return hull, "hull"
    refined = refined_variants(read_image(path), detection, refiner).get(config.sam_variant, [])
    if refined and refined[0].any():
        return refined, "sam"
    return hull, "hull"


def check_split(split_csv: Path, allow_test: bool) -> pd.DataFrame:
    frame = pd.read_csv(split_csv, dtype=str, keep_default_na=False)
    if frame["split"].eq("test").any() and not allow_test:
        raise SystemExit("Split de teste: rode só uma vez, no fim, com --allow-test")
    return frame


def calibrate(args: argparse.Namespace) -> None:
    root = Path(args.data_root)
    train = check_split(Path(args.train_csv), allow_test=False)
    paths = [root / p for p in train["image_path"]]
    detections = dict(Parallel(n_jobs=args.jobs, verbose=5)(delayed(detect)(p) for p in paths))
    rows = []
    for row, path in zip(train.to_dict("records"), paths):
        detection = detections[path]
        targets = load_targets(row, root)
        rows.append({"case_id": row["case_id"], "label": row["label"], "h1": detection["h1"],
                     "has_masks": bool(detection["masks"]),
                     "hull_score": optimal_f1(hull_masks(detection), targets) if detection["masks"] and targets else 0.0})
    records = pd.DataFrame(rows)
    forged = records["label"].eq("forged").to_numpy()
    curve = []
    for gate in GATES:
        flag = ((records["h1"] >= gate) & records["has_masks"]).to_numpy()
        values = np.where(forged, np.where(flag, records["hull_score"], 0.0), np.where(flag, 0.0, 1.0))
        curve.append({"gate": gate, "S": float(values.mean()), "FP": int((flag & ~forged).sum()),
                      "detected": int((flag & forged).sum())})
    valid = [c for c in curve if c["FP"] == 0]
    chosen = max(valid, key=lambda c: (c["S"], c["gate"]))["gate"] if valid else max(GATES)
    summary = {"chosen_h1_gate": chosen, "criterion": "max S no treino com 0 falso positivo", "curve": curve}
    if args.sam_model_dir:
        refiner = SamRefiner(args.sam_model_dir, args.device)
        flagged = records.index[(records["h1"] >= chosen) & records["has_masks"] & records["label"].eq("forged")]
        scores = {name: [] for name in VARIANTS}
        for index in flagged:
            row = train.iloc[index].to_dict()
            path = root / row["image_path"]
            variants = refined_variants(read_image(path), detections[path], refiner)
            targets = load_targets(row, root)
            for name in VARIANTS:
                scores[name].append(optimal_f1(variants[name], targets) if variants[name] else 0.0)
        means = {name: float(np.mean(values)) if values else 0.0 for name, values in scores.items()}
        summary["sam_variants_oF1_detected"] = means
        summary["chosen_sam_variant"] = max(means, key=means.get)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    records.to_csv(output / "calibration_train_records.csv", index=False)
    (output / "calibration.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def predict(args: argparse.Namespace) -> None:
    config = FinalConfig(h1_gate=args.h1_gate, sam_variant=args.sam_variant)
    if args.split_csv:
        frame = check_split(Path(args.split_csv), args.allow_test)
        paths = [Path(args.data_root) / p for p in frame["image_path"]]
        ids, image_paths = frame["case_id"].tolist(), frame["image_path"].tolist()
    else:
        paths = sorted(p for p in Path(args.image_dir).rglob("*") if p.suffix.lower() in SUFFIXES)
        ids, image_paths = [p.stem for p in paths], [str(p) for p in paths]
    refiner = SamRefiner(args.sam_model_dir, args.device) if args.sam_model_dir else None
    started = perf_counter()
    detections = dict(Parallel(n_jobs=args.jobs, verbose=5)(delayed(detect)(p) for p in paths))
    rows = []
    for case_id, image_path, path in zip(ids, image_paths, paths):
        masks, source = final_masks(path, detections[path], config, refiner)
        rows.append({"case_id": case_id, "image_path": image_path,
                     "annotation": (rle_encode(masks) or "authentic") if masks else "authentic",
                     "source": source, "h1": detections[path]["h1"]})
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows)
    result[["case_id", "image_path", "annotation"]].to_csv(output, index=False)
    report = {"config": asdict(config), "sam": bool(refiner), "images": len(result),
              "sources": result["source"].value_counts().to_dict(), "seconds_per_image": (perf_counter() - started) / max(len(result), 1)}
    output.with_suffix(".json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Método final T3: RootSIFT com orientação livre + máscara unida + SAM")
    sub = parser.add_subparsers(dest="mode", required=True)
    cal = sub.add_parser("calibrate")
    cal.add_argument("--data-root", required=True)
    cal.add_argument("--train-csv", default="data/splits/train.csv")
    cal.add_argument("--output-dir", default="outputs/final")
    cal.add_argument("--sam-model-dir", default="")
    cal.add_argument("--device", default="cpu")
    cal.add_argument("--jobs", type=int, default=-1)
    pred = sub.add_parser("predict")
    pred.add_argument("--data-root", default="")
    source = pred.add_mutually_exclusive_group(required=True)
    source.add_argument("--split-csv")
    source.add_argument("--image-dir")
    pred.add_argument("--output", required=True)
    pred.add_argument("--sam-model-dir", default="")
    pred.add_argument("--h1-gate", type=int, default=FinalConfig.h1_gate)
    pred.add_argument("--sam-variant", default=FinalConfig.sam_variant, choices=VARIANTS)
    pred.add_argument("--device", default="cpu")
    pred.add_argument("--jobs", type=int, default=-1)
    pred.add_argument("--allow-test", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.mode == "calibrate":
        calibrate(args)
    else:
        predict(args)


if __name__ == "__main__":
    main()
