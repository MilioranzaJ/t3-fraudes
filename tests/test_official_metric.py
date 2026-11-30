import numpy as np
import pytest

from src.evaluation.recod_f1 import optimal_f1 as reference_optimal_f1
from third_party.recodai_f1.official_metric import oF1_score, rle_decode, rle_encode


def rectangle(shape=(8, 9), rows=slice(1, 4), columns=slice(2, 6)):
    mask = np.zeros(shape, dtype=np.uint8)
    mask[rows, columns] = 1
    return mask


def test_official_rle_round_trip_is_column_major():
    masks = [rectangle(), rectangle(rows=slice(5, 7), columns=slice(6, 8))]
    encoded = rle_encode(masks)
    decoded = [rle_decode(item, masks[0].shape) for item in encoded.split(";")]
    assert all(np.array_equal(left, right) for left, right in zip(masks, decoded))


def test_existing_reference_agrees_with_unmodified_official_metric():
    first = rectangle()
    second = rectangle(rows=slice(5, 7), columns=slice(6, 8))
    prediction = [first, second]
    target = [second, first]
    assert oF1_score(prediction, target) == pytest.approx(1.0)
    assert reference_optimal_f1(prediction, target) == pytest.approx(
        oF1_score(prediction, target)
    )
