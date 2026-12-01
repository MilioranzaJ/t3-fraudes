from __future__ import annotations

import argparse
import json
import hashlib
import platform
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from third_party.recodai_f1.official_metric import rle_encode
from src.final_method.score import load_targets, mask_score
from src.geometry.sam_refine import VARIANTS, SamRefiner, base_detection, refined_variants
from src.geometry.transform_uniqueness import analyze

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


def checkpoint_hashes(model_dir: str) -> dict[str, str]:
    hashes = {}
    for path in sorted(Path(model_dir).iterdir()):
        if path.is_file() and path.suffix in {".json", ".bin", ".safetensors"}:
            with path.open("rb") as stream:
                digest = hashlib.sha256()
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            hashes[path.name] = digest.hexdigest()
    if not any(Path(name).suffix in {".bin", ".safetensors"} for name in hashes):
        raise ValueError("Nenhum arquivo de pesos SAM encontrado.")
    return hashes


def calibration_candidates(path: Path):
    image = read_image(path)
    detection = detect(path)[1]
    baseline = analyze(image)
    original = baseline.original_masks
    return detection, (baseline.features["orig_verified"] if original else 0, original)


def calibrate(args: argparse.Namespace) -> None:
    started = perf_counter()
    root = Path(args.data_root)
    validation = check_split(Path(args.val_csv), allow_test=False)
    if not validation["split"].eq("val").all():
        raise ValueError("A calibração aceita apenas o split de validação.")
    refiner = SamRefiner(args.sam_model_dir, args.device)
    records = []
    candidates = Parallel(n_jobs=args.jobs, return_as="generator")(
        delayed(calibration_candidates)(root / row["image_path"])
        for row in validation.to_dict("records")
    )
    for row, (detection, original) in zip(validation.to_dict("records"), candidates, strict=True):
        targets = load_targets(row, root)
        hull = hull_masks(detection)
        variants = {name: hull for name in VARIANTS}
        if hull and detection["h1"] >= min(GATES):
            refined = refined_variants(read_image(root / row["image_path"]), detection, refiner)
            variants.update({name: masks or hull for name, masks in refined.items()})
        records.append({
            "forged": bool(targets),
            "h1": detection["h1"] if hull else 0,
            "original_h1": original[0],
            "original": mask_score(original[1], targets),
            "separate": mask_score(detection["masks"], targets),
            **{name: mask_score(masks, targets) for name, masks in variants.items()},
        })
    frame = pd.DataFrame(records)
    authentic = (~frame["forged"]).astype(float)

    def metrics(gate, variant, *, counts="h1"):
        accepted = frame[counts] >= gate
        return {"S": float(frame[variant].where(accepted, authentic).mean()),
                "FP": int((accepted & ~frame["forged"]).sum())}

    curve = [
        {"h1_gate": gate, "sam_variant": variant, **metrics(gate, variant)}
        for gate in GATES for variant in VARIANTS
    ]
    best = max(curve, key=lambda item: (item["S"], -item["FP"], item["h1_gate"]))
    config = FinalConfig(h1_gate=best["h1_gate"], sam_variant=best["sam_variant"])
    gate = config.h1_gate
    report = {
        "split": "val",
        "criterion": "max S, then fewer false positives, then higher gate",
        "config": asdict(config),
        "sam_sha256": checkpoint_hashes(args.sam_model_dir),
        "curve": curve,
        "ablation": {
            "all_authentic": {"S": float(authentic.mean()), "FP": 0},
            "original_orientation_separate": metrics(gate, "original", counts="original_h1"),
            "free_orientation_separate": metrics(gate, "separate"),
            "free_orientation_union": metrics(gate, "hull"),
            "selected": metrics(gate, config.sam_variant),
            "with_sam_and_hull": metrics(gate, "sam_and_hull"),
            "previous_submission_sam_and_hull": metrics(120, "sam_and_hull"),
        },
        "calibration_seconds": perf_counter() - started,
        "device": args.device,
        "platform": platform.platform(),
    }
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "calibration.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def predict(args: argparse.Namespace) -> None:
    config = FinalConfig(h1_gate=args.h1_gate, sam_variant=args.sam_variant)
    hashes = checkpoint_hashes(args.sam_model_dir) if args.sam_model_dir else {}
    if args.config:
        calibrated = json.loads(Path(args.config).read_text())
        config = FinalConfig(**calibrated["config"])
        if hashes != calibrated["sam_sha256"]:
            raise ValueError("Checkpoint e configuração do SAM divergem da calibração.")

    if args.split_csv:
        frame = check_split(Path(args.split_csv), args.allow_test)
        if frame["split"].eq("test").any() and not args.config:
            raise ValueError("Use --config com a configuração congelada antes de rodar o teste.")
        paths = [Path(args.data_root) / p for p in frame["image_path"]]
        ids, image_paths = frame["case_id"].tolist(), frame["image_path"].tolist()
    else:
        paths = sorted(p for p in Path(args.image_dir).rglob("*") if p.suffix.lower() in SUFFIXES)
        ids, image_paths = [p.stem for p in paths], [str(p) for p in paths]
    refiner = SamRefiner(args.sam_model_dir, args.device) if args.sam_model_dir else None
    started = perf_counter()
    detections = Parallel(n_jobs=args.jobs, verbose=5, return_as="generator")(delayed(detect)(p) for p in paths)
    rows = []
    baseline_rows = []
    baseline_seconds = 0.0
    for case_id, image_path, (path, detection) in zip(ids, image_paths, detections, strict=True):
        masks, source = final_masks(path, detection, config, refiner)
        rows.append({"case_id": case_id, "image_path": image_path,
                     "annotation": (rle_encode(masks) or "authentic") if masks else "authentic",
                     "source": source, "h1": detection["h1"]})
        if args.baseline_output:
            baseline_started = perf_counter()
            original = analyze(read_image(path))
            original_masks = original.original_masks if original.features["orig_verified"] >= config.h1_gate else []
            baseline_rows.append((case_id, image_path, rle_encode(original_masks) or "authentic"))
            baseline_seconds += perf_counter() - baseline_started
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows)
    result[["case_id", "annotation"]].to_csv(output, index=False)
    result[["case_id", "image_path"]].to_csv(output.with_suffix(".manifest.csv"), index=False)
    if args.baseline_output:
        baseline_output = Path(args.baseline_output)
        baseline_output.parent.mkdir(parents=True, exist_ok=True)
        baseline = pd.DataFrame(baseline_rows, columns=["case_id", "image_path", "annotation"])
        baseline[["case_id", "annotation"]].to_csv(baseline_output, index=False)
        baseline[["case_id", "image_path"]].to_csv(baseline_output.with_suffix(".manifest.csv"), index=False)
    report = {"config": asdict(config), "sam": bool(refiner), "images": len(result),
              "sources": result["source"].value_counts().to_dict(), "seconds_per_image": (perf_counter() - started - baseline_seconds) / max(len(result), 1)}
    report.update(sam_sha256=hashes, device=args.device, platform=platform.platform())
    output.with_suffix(".json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Método final T3: RootSIFT com orientação livre + máscara unida + SAM")
    sub = parser.add_subparsers(dest="mode", required=True)
    cal = sub.add_parser("calibrate")
    cal.add_argument("--data-root", required=True)
    cal.add_argument("--val-csv", default="data/splits/val.csv")
    cal.add_argument("--output-dir", default="outputs/final")
    cal.add_argument("--sam-model-dir", required=True)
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
    pred.add_argument("--config")
    pred.add_argument("--baseline-output")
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
