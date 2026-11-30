"""Local implementation of the competition's instance-aware optimal F1.

The metric computes pixel F1 for every predicted/ground-truth instance pair,
uses Hungarian matching to maximize the assignment, and penalizes extra
predicted instances. Dataset score is the mean image score.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment


Mask = np.ndarray


def _binary(mask: Mask) -> Mask:
    mask = np.asarray(mask).squeeze()
    if mask.ndim != 2:
        raise ValueError(f"Expected a 2D mask, got shape {mask.shape}")
    return mask.astype(bool, copy=False)


def rle_encode(masks: Sequence[Mask]) -> str:
    """Encode instance masks in the official column-major JSON RLE format."""
    encoded: list[str] = []
    for mask in masks:
        pixels = _binary(mask).T.reshape(-1)
        foreground = np.flatnonzero(pixels)
        runs: list[int] = []
        previous = -2
        for index in foreground:
            value = int(index)
            if value > previous + 1:
                runs.extend((value + 1, 0))
            runs[-1] += 1
            previous = value
        if runs:
            encoded.append(json.dumps(runs))
    return ";".join(encoded) if encoded else "authentic"


def rle_decode(encoded: str, shape: tuple[int, int]) -> list[Mask]:
    """Decode an official annotation string into separate boolean masks."""
    if encoded in {"authentic", "-", ""}:
        return []

    masks: list[Mask] = []
    size = int(np.prod(shape))
    for instance in encoded.split(";"):
        values = json.loads(instance)
        if not isinstance(values, list) or len(values) % 2:
            raise ValueError("Each RLE must contain start/length pairs")
        starts = np.asarray(values[0::2], dtype=np.int64) - 1
        lengths = np.asarray(values[1::2], dtype=np.int64)
        if np.any(starts < 0) or np.any(lengths < 0):
            raise ValueError("RLE starts are 1-based and lengths are non-negative")
        ends = starts + lengths
        if np.any(ends > size):
            raise ValueError("RLE extends beyond the image")
        if len(starts) > 1 and np.any(ends[:-1] > starts[1:]):
            raise ValueError("RLE runs must be sorted and non-overlapping")
        flat = np.zeros(size, dtype=bool)
        for start, end in zip(starts, ends):
            flat[start:end] = True
        masks.append(flat.reshape(shape, order="F"))
    return masks


def pixel_f1(prediction: Mask, target: Mask) -> float:
    """Binary pixel F1, with two empty masks treated as a perfect match."""
    prediction = _binary(prediction)
    target = _binary(target)
    if prediction.shape != target.shape:
        raise ValueError(f"Mask shapes differ: {prediction.shape} != {target.shape}")
    true_positive = np.count_nonzero(prediction & target)
    predicted_positive = np.count_nonzero(prediction)
    target_positive = np.count_nonzero(target)
    denominator = predicted_positive + target_positive
    return 1.0 if denominator == 0 else 2.0 * true_positive / denominator


def optimal_f1(predictions: Sequence[Mask], targets: Sequence[Mask]) -> float:
    """Compute instance-aware optimal F1 for one forged image."""
    if not predictions or not targets:
        return float(not predictions and not targets)

    pairwise = np.zeros((len(predictions), len(targets)), dtype=np.float64)
    for row, prediction in enumerate(predictions):
        for column, target in enumerate(targets):
            pairwise[row, column] = pixel_f1(prediction, target)

    # Missing predictions must contribute zero to the assignment mean.
    if len(predictions) < len(targets):
        pairwise = np.vstack(
            [pairwise, np.zeros((len(targets) - len(predictions), len(targets)))]
        )
    rows, columns = linear_sum_assignment(-pairwise)
    excess_penalty = len(targets) / max(len(predictions), len(targets))
    return float(pairwise[rows, columns].mean() * excess_penalty)


def dataset_score(
    predictions: Iterable[Sequence[Mask]], targets: Iterable[Sequence[Mask]]
) -> float:
    """Mean official image score across a dataset."""
    prediction_list = list(predictions)
    target_list = list(targets)
    if len(prediction_list) != len(target_list):
        raise ValueError("Prediction and target collections must have equal length")
    if not target_list:
        raise ValueError("Cannot score an empty dataset")
    return float(
        np.mean(
            [
                optimal_f1(prediction, target)
                for prediction, target in zip(prediction_list, target_list)
            ]
        )
    )
