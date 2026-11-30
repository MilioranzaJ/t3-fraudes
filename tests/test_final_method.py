import cv2
import numpy as np
import pandas as pd
import pytest

from src.final_method import pipeline, score


def texture(rng, height, width):
    return cv2.GaussianBlur((rng.random((height, width)) * 255).astype(np.uint8), (5, 5), 1.5)


@pytest.fixture()
def dataset(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    for index in range(2):
        case = str(100 + index)
        base = texture(rng, 400, 600)
        (tmp_path / "train_images/authentic").mkdir(parents=True, exist_ok=True)
        (tmp_path / "train_images/forged").mkdir(parents=True, exist_ok=True)
        (tmp_path / "train_masks").mkdir(exist_ok=True)
        cv2.imwrite(str(tmp_path / f"train_images/authentic/{case}.png"), base)
        forged = base.copy()
        forged[250:370, 380:560] = base[30:150, 40:220]
        mask = np.zeros((1, 400, 600), np.uint8)
        mask[0, 30:150, 40:220] = 1
        mask[0, 250:370, 380:560] = 1
        cv2.imwrite(str(tmp_path / f"train_images/forged/{case}.png"), forged)
        np.save(tmp_path / f"train_masks/{case}.npy", mask)
        rows += [{"case_id": case, "image_path": f"train_images/authentic/{case}.png", "mask_path": "",
                  "label": "authentic", "split": "val"},
                 {"case_id": case, "image_path": f"train_images/forged/{case}.png", "mask_path": f"train_masks/{case}.npy",
                  "label": "forged", "split": "val"}]
    split = tmp_path / "val.csv"
    pd.DataFrame(rows).to_csv(split, index=False)
    return tmp_path, split


def test_predict_and_score_without_sam(dataset):
    root, split = dataset
    output = root / "pred.csv"
    pipeline.main(["predict", "--data-root", str(root), "--split-csv", str(split), "--output", str(output), "--jobs", "1"])
    predictions = pd.read_csv(output, dtype=str, keep_default_na=False)
    assert predictions.loc[predictions["image_path"].str.contains("authentic"), "annotation"].eq("authentic").all()
    assert predictions.loc[predictions["image_path"].str.contains("forged"), "annotation"].ne("authentic").all()
    result = score.score(predictions, pd.read_csv(split, dtype=str, keep_default_na=False), root)
    assert result["matriz_confusao"]["FP"] == 0
    assert result["S"] > 0.8


def test_test_split_requires_flag(dataset, tmp_path):
    root, split = dataset
    frame = pd.read_csv(split, dtype=str, keep_default_na=False)
    frame["split"] = "test"
    test_csv = tmp_path / "test.csv"
    frame.to_csv(test_csv, index=False)
    with pytest.raises(SystemExit):
        pipeline.main(["predict", "--data-root", str(root), "--split-csv", str(test_csv), "--output", str(tmp_path / "x.csv")])
