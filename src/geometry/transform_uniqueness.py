from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np

from src.baselines.panel_rootsift import (
    PanelRootSIFTConfig,
    _candidate_pairs,
    _mask_from_points,
    _panel_assignments,
    _resize,
    _rootsift,
    detect_panels,
)

GLOBAL_CONFIG = PanelRootSIFTConfig(min_panel_area_fraction=2.0, max_instances=4)
FEATURES = (
    "candidates",
    "orig_verified",
    "h1",
    "h2",
    "h3",
    "ratio21",
    "periodic_ratio",
    "displacement_clusters",
    "displacement_fraction",
    "hull_fraction",
    "inlier_fraction",
    "log_scale",
    "mirrored",
)


@dataclass
class UniquenessResult:
    features: dict
    original_masks: list[np.ndarray]
    unique_masks: list[np.ndarray]


def _keypoints(image: np.ndarray, config: PanelRootSIFTConfig):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    working, scale = _resize(gray, config.max_side)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(working)
    boxes = detect_panels(clahe, config) or [(0, 0, working.shape[1], working.shape[0])]
    detector = cv2.SIFT_create(nfeatures=config.max_features, contrastThreshold=config.contrast_threshold,
                               edgeThreshold=15)
    keypoints, descriptors = detector.detectAndCompute(clahe, None)
    if descriptors is None or len(keypoints) < 2:
        return gray, working, scale, np.empty((0, 2), np.float32), np.empty(0, np.float32), np.empty((0, 2), np.int32)
    points = np.asarray([k.pt for k in keypoints], dtype=np.float32)
    sizes = np.asarray([k.size for k in keypoints], dtype=np.float32)
    panel_ids = _panel_assignments(points, boxes)
    pairs = _candidate_pairs(points, _rootsift(descriptors), panel_ids, float(np.hypot(*working.shape)), config)
    return gray, working, scale, points, sizes, pairs


def _valid_masks(gray, points, sizes, sides, scale, config):
    area = gray.shape[0] * gray.shape[1]
    masks = [_mask_from_points(gray.shape, points, sizes, side, scale, config) for side in sides]
    valid = [m for m in masks if config.min_mask_area_fraction <= m.sum() / area <= config.max_mask_area_fraction]
    return valid if len(valid) == 2 else []


def _original(gray, points, sizes, pairs, scale, config):
    if len(pairs) < config.min_matches:
        return 0, []
    _, inliers = cv2.estimateAffine2D(points[pairs[:, 0]], points[pairs[:, 1]], method=cv2.RANSAC,
                                      ransacReprojThreshold=config.reprojection_threshold, maxIters=10000,
                                      confidence=0.999, refineIters=20)
    if inliers is None:
        return 0, []
    accepted = pairs[inliers.ravel().astype(bool)]
    if len(accepted) < config.min_matches or len(accepted) / len(pairs) < config.min_inlier_ratio:
        return 0, []
    masks = _valid_masks(gray, points, sizes, (accepted[:, 0], accepted[:, 1]), scale, config)
    return (len(accepted), masks) if masks else (0, [])


def _residual(matrix, source, target):
    return np.linalg.norm(source @ matrix[:, :2].T + matrix[:, 2] - target, axis=1)


def hypotheses(points: np.ndarray, pairs: np.ndarray, threshold: float, minimum: int, count: int = 3):
    remaining = np.arange(len(pairs))
    found = []
    for _ in range(count):
        if len(remaining) < minimum:
            break
        left, right = points[pairs[remaining, 0]], points[pairs[remaining, 1]]
        matrix, _ = cv2.estimateAffine2D(np.vstack([left, right]), np.vstack([right, left]), method=cv2.RANSAC,
                                         ransacReprojThreshold=threshold, maxIters=10000, confidence=0.999,
                                         refineIters=20)
        if matrix is None:
            break
        forward = _residual(matrix, left, right) < threshold
        backward = _residual(matrix, right, left) < threshold
        inlier = forward | backward
        if inlier.sum() < minimum:
            break
        oriented = pairs[remaining[inlier]].copy()
        swap = ~forward[inlier]
        oriented[swap] = oriented[swap][:, ::-1]
        found.append((matrix, oriented))
        remaining = remaining[~inlier]
    return found


def periodicity(points: np.ndarray, pairs: np.ndarray, oriented: np.ndarray, diagonal: float) -> tuple[float, int, float]:
    base = (points[oriented[:, 1]] - points[oriented[:, 0]]).mean(axis=0)
    norm = float(np.linalg.norm(base))
    displacement = points[pairs[:, 1]] - points[pairs[:, 0]]
    flip = (displacement[:, 0] < 0) | ((displacement[:, 0] == 0) & (displacement[:, 1] < 0))
    canonical = np.where(flip[:, None], -displacement, displacement)
    bins = np.floor(canonical / max(0.02 * diagonal, 1.0)).astype(np.int64)
    _, counts = np.unique(bins, axis=0, return_counts=True)
    clusters = int((counts >= 8).sum())
    if norm < 1e-6:
        return 0.0, clusters, 0.0
    t = displacement @ base / norm**2
    perpendicular = np.linalg.norm(displacement - t[:, None] * base, axis=1) / norm
    multiple = np.abs(t)
    near = np.round(multiple)
    integer = (near >= 2) & (near <= 5) & (np.abs(multiple - near) < 0.15)
    inverse = np.where(multiple > 1e-6, 1.0 / np.maximum(multiple, 1e-6), 0.0)
    fraction = (np.round(inverse) >= 2) & (np.round(inverse) <= 5) & (np.abs(inverse - np.round(inverse)) < 0.15)
    support = int(((integer | fraction) & (perpendicular < 0.15)).sum())
    return support / max(len(oriented), 1), clusters, norm / diagonal


def analyze(image: np.ndarray, config: PanelRootSIFTConfig = GLOBAL_CONFIG) -> UniquenessResult:
    started = perf_counter()
    cv2.setRNGSeed(0)
    gray, working, scale, points, sizes, pairs = _keypoints(image, config)
    diagonal = float(np.hypot(*working.shape))
    features = {name: 0.0 for name in FEATURES}
    features["candidates"] = int(len(pairs))
    original_verified, original_masks = _original(gray, points, sizes, pairs, scale, config) if len(pairs) else (0, [])
    features["orig_verified"] = int(original_verified)
    unique_masks: list[np.ndarray] = []
    if len(pairs) >= config.min_matches:
        found = hypotheses(points, pairs, config.reprojection_threshold, config.min_matches)
        counts = [len(oriented) for _, oriented in found] + [0, 0, 0]
        features["h1"], features["h2"], features["h3"] = counts[:3]
        if found:
            oriented = found[0][1]
            features["ratio21"] = counts[1] / counts[0]
            periodic, clusters, displacement = periodicity(points, pairs, oriented, diagonal)
            features["periodic_ratio"] = periodic
            features["displacement_clusters"] = clusters
            features["displacement_fraction"] = displacement
            source = points[oriented[:, 0]]
            if len(source) >= 3:
                features["hull_fraction"] = float(cv2.contourArea(cv2.convexHull(source)) / (working.shape[0] * working.shape[1]))
            features["inlier_fraction"] = counts[0] / len(pairs)
            determinant = float(np.linalg.det(found[0][0][:, :2]))
            features["log_scale"] = float(abs(np.log(max(np.sqrt(abs(determinant)), 1e-6))))
            features["mirrored"] = int(determinant < 0)
            unique_masks = _valid_masks(gray, points, sizes, (oriented[:, 0], oriented[:, 1]), scale, config)
    features["seconds"] = perf_counter() - started
    return UniquenessResult(features, original_masks, unique_masks)
