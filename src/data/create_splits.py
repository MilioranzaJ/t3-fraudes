#!/usr/bin/env python3
"""Create leakage-free train/validation/test splits for the T3 dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def png_map(directory: Path) -> dict[str, Path]:
    return {path.stem: path for path in directory.glob("*.png")}


def relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def build_case_table(root: Path) -> tuple[pd.DataFrame, dict[str, Path], dict[str, Path], dict[str, Path]]:
    authentic = png_map(root / "train_images" / "authentic")
    forged = png_map(root / "train_images" / "forged")
    masks = {path.stem: path for path in (root / "train_masks").glob("*.npy")}

    if set(forged) != set(masks):
        raise ValueError(
            "Mismatch between forged images and masks: "
            f"{len(set(forged) - set(masks))} images without masks; "
            f"{len(set(masks) - set(forged))} masks without images."
        )
    if set(authentic) - set(forged):
        raise ValueError("Found authentic cases without a corresponding forged image.")

    rows = [
        {
            "case_id": case_id,
            "case_type": "paired" if case_id in authentic else "forged_only",
        }
        for case_id in sorted(forged, key=int)
    ]
    return pd.DataFrame(rows), authentic, forged, masks


def split_cases(cases: pd.DataFrame, seed: int) -> dict[str, pd.DataFrame]:
    train, remainder = train_test_split(
        cases,
        test_size=0.30,
        random_state=seed,
        stratify=cases["case_type"],
    )
    val, test = train_test_split(
        remainder,
        test_size=0.50,
        random_state=seed,
        stratify=remainder["case_type"],
    )
    return {"train": train, "val": val, "test": test}


def image_rows(
    selected_cases: pd.DataFrame,
    split: str,
    root: Path,
    authentic: dict[str, Path],
    forged: dict[str, Path],
    masks: dict[str, Path],
) -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    for case_id in sorted(selected_cases["case_id"], key=int):
        if case_id in authentic:
            rows.append(
                {
                    "case_id": case_id,
                    "image_path": relative(authentic[case_id], root),
                    "mask_path": "",
                    "label": "authentic",
                    "split": split,
                }
            )
        rows.append(
            {
                "case_id": case_id,
                "image_path": relative(forged[case_id], root),
                "mask_path": relative(masks[case_id], root),
                "label": "forged",
                "split": split,
            }
        )
    return pd.DataFrame(rows)


def validate(outputs: dict[str, pd.DataFrame], root: Path) -> None:
    case_sets = {name: set(frame["case_id"].astype(str)) for name, frame in outputs.items()}
    assert case_sets["train"].isdisjoint(case_sets["val"])
    assert case_sets["train"].isdisjoint(case_sets["test"])
    assert case_sets["val"].isdisjoint(case_sets["test"])

    for name, frame in outputs.items():
        assert frame["case_id"].notna().all(), name
        assert frame["image_path"].map(lambda p: (root / p).is_file()).all(), name
        forged = frame["label"].eq("forged")
        assert frame.loc[forged, "mask_path"].map(lambda p: (root / p).is_file()).all(), name
        assert frame.loc[~forged, "mask_path"].fillna("").eq("").all(), name


def main() -> None:
    args = parse_args()
    root = args.data_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    cases, authentic, forged, masks = build_case_table(root)
    case_splits = split_cases(cases, args.seed)
    outputs = {
        name: image_rows(frame, name, root, authentic, forged, masks)
        for name, frame in case_splits.items()
    }
    validate(outputs, root)

    summary: dict[str, object] = {
        "seed": args.seed,
        "data_root": str(root),
        "supplemental_included": False,
        "total_cases": int(len(cases)),
        "total_images": int(sum(len(frame) for frame in outputs.values())),
        "splits": {},
    }
    for name, frame in outputs.items():
        frame.to_csv(output_dir / f"{name}.csv", index=False)
        summary["splits"][name] = {
            "cases": int(frame["case_id"].nunique()),
            "images": int(len(frame)),
            "authentic": int(frame["label"].eq("authentic").sum()),
            "forged": int(frame["label"].eq("forged").sum()),
        }

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
