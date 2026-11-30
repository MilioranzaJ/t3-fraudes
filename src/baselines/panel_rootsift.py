"""Panel-aware RootSIFT detector for duplicated regions in scientific figures."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np

from src.baselines.keypoint import KeypointResult


@dataclass(frozen=True)
class PanelRootSIFTConfig:
    max_side: int = 1800
    max_features: int = 12000
    contrast_threshold: float = 0.001
    ratio_threshold: float = 0.72
    neighbors: int = 12
    min_panel_area_fraction: float = 0.0015
    max_panel_area_fraction: float = 0.75
    min_matches: int = 7
    min_inlier_ratio: float = 0.30
    reprojection_threshold: float = 5.0
    exclusion_radius_fraction: float = 0.035
    point_radius: int = 11
    max_instances: int = 10
    min_mask_area_fraction: float = 0.0002
    max_mask_area_fraction: float = 0.50


def _resize(gray: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    scale = min(1.0, max_side / max(gray.shape))
    if scale == 1.0:
        return gray, scale
    return (
        cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA),
        scale,
    )


def _merge_contained(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    """Drop near-duplicate boxes while preserving adjacent experimental panels."""
    kept: list[tuple[int, int, int, int]] = []
    for box in sorted(boxes, key=lambda value: value[2] * value[3], reverse=True):
        x, y, width, height = box
        area = width * height
        duplicate = False
        for ox, oy, ow, oh in kept:
            left, top = max(x, ox), max(y, oy)
            right, bottom = min(x + width, ox + ow), min(y + height, oy + oh)
            intersection = max(0, right - left) * max(0, bottom - top)
            if intersection / max(area, 1) >= 0.90:
                duplicate = True
                break
        if not duplicate:
            kept.append(box)
    return sorted(kept, key=lambda value: (value[1], value[0]))


def detect_panels(gray: np.ndarray, config: PanelRootSIFTConfig) -> list[tuple[int, int, int, int]]:
    """Find texture-bearing rectangular panels without requiring a learned detector."""
    height, width = gray.shape
    area = height * width
    float_gray = gray.astype(np.float32)
    mean = cv2.GaussianBlur(float_gray, (0, 0), 4.0)
    squared_mean = cv2.GaussianBlur(float_gray * float_gray, (0, 0), 4.0)
    local_std = np.sqrt(np.maximum(squared_mean - mean * mean, 0.0))
    detail = (local_std >= 6.0).astype(np.uint8) * 255
    edges = cv2.Canny(gray, 50, 140)
    active = cv2.bitwise_or(detail, edges)

    kernel_size = max(5, int(round(min(height, width) * 0.008)))
    kernel_size += 1 - kernel_size % 2
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    active = cv2.morphologyEx(active, cv2.MORPH_CLOSE, close_kernel)
    active = cv2.dilate(active, np.ones((3, 3), np.uint8), iterations=1)

    contours, _ = cv2.findContours(active, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours:
        x, y, box_width, box_height = cv2.boundingRect(contour)
        fraction = box_width * box_height / area
        if box_width < 32 or box_height < 32:
            continue
        if config.min_panel_area_fraction <= fraction <= config.max_panel_area_fraction:
            boxes.append((x, y, box_width, box_height))
    return _merge_contained(boxes)


def _panel_assignments(
    points: np.ndarray, boxes: list[tuple[int, int, int, int]]
) -> np.ndarray:
    assignments = np.full(len(points), -1, dtype=np.int32)
    # Prefer the smallest enclosing box when contours overlap.
    order = sorted(range(len(boxes)), key=lambda index: boxes[index][2] * boxes[index][3])
    for panel_index in order:
        x, y, width, height = boxes[panel_index]
        inside = (
            (points[:, 0] >= x)
            & (points[:, 0] < x + width)
            & (points[:, 1] >= y)
            & (points[:, 1] < y + height)
            & (assignments < 0)
        )
        assignments[inside] = panel_index
    return assignments


def _rootsift(descriptors: np.ndarray) -> np.ndarray:
    descriptors = descriptors.astype(np.float32, copy=False)
    descriptors /= np.maximum(descriptors.sum(axis=1, keepdims=True), 1e-12)
    return np.sqrt(descriptors)


def _candidate_pairs(
    points: np.ndarray,
    descriptors: np.ndarray,
    panel_ids: np.ndarray,
    diagonal: float,
    config: PanelRootSIFTConfig,
) -> np.ndarray:
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    matches = matcher.knnMatch(
        descriptors, descriptors, k=min(config.neighbors, len(descriptors))
    )
    exclusion = config.exclusion_radius_fraction * diagonal
    pairs: set[tuple[int, int]] = set()
    multiple_panels = len(set(panel_ids[panel_ids >= 0])) >= 2
    for source, neighbors in enumerate(matches):
        if panel_ids[source] < 0:
            continue
        valid = []
        for match in neighbors:
            target = match.trainIdx
            if target == source or panel_ids[target] < 0:
                continue
            cross_panel = panel_ids[source] != panel_ids[target]
            nonlocal_same_panel = np.linalg.norm(points[source] - points[target]) >= exclusion
            if (multiple_panels and cross_panel) or (not multiple_panels and nonlocal_same_panel):
                valid.append(match)
        if len(valid) >= 2 and valid[0].distance < config.ratio_threshold * max(
            valid[1].distance, 1e-12
        ):
            pairs.add(tuple(sorted((source, valid[0].trainIdx))))
    return np.asarray(sorted(pairs), dtype=np.int32).reshape(-1, 2)


def _mask_from_points(
    shape: tuple[int, int],
    points: np.ndarray,
    sizes: np.ndarray,
    indices: np.ndarray,
    scale: float,
    config: PanelRootSIFTConfig,
) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    selected = np.rint(points[indices] / scale).astype(np.int32)
    radii = np.maximum(
        config.point_radius,
        np.rint(sizes[indices] / scale * 0.65).astype(np.int32),
    )
    if len(selected) >= 3:
        hull = cv2.convexHull(selected)
        cv2.fillConvexPoly(mask, hull, 1)
        radius = int(np.median(radii))
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)
        )
        mask = cv2.dilate(mask, kernel)
    else:
        for point, radius in zip(selected, radii):
            cv2.circle(mask, tuple(point), int(radius), 1, -1)
    return mask.astype(bool)


def detect_panel_copy_move(
    image: np.ndarray, config: PanelRootSIFTConfig | None = None
) -> KeypointResult:
    """Detect copied regions by matching RootSIFT descriptors across panels."""
    config = config or PanelRootSIFTConfig()
    started = perf_counter()
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 2:
        gray = image
    else:
        raise ValueError(f"Unsupported image shape: {image.shape}")
    working, scale = _resize(gray, config.max_side)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(working)
    boxes = detect_panels(clahe, config)
    if not boxes:
        boxes = [(0, 0, working.shape[1], working.shape[0])]

    detector = cv2.SIFT_create(
        nfeatures=config.max_features,
        contrastThreshold=config.contrast_threshold,
        edgeThreshold=15,
    )
    keypoints, descriptors = detector.detectAndCompute(clahe, None)
    if descriptors is None or len(keypoints) < 2:
        return KeypointResult([], np.empty((0, 2)), np.empty((0, 2), int), np.empty((0, 2), int), {
            "method": "panel_rootsift", "panels": len(boxes), "keypoints": len(keypoints),
            "seconds": perf_counter() - started,
        })

    points = np.asarray([keypoint.pt for keypoint in keypoints], dtype=np.float32)
    sizes = np.asarray([keypoint.size for keypoint in keypoints], dtype=np.float32)
    panel_ids = _panel_assignments(points, boxes)
    candidates = _candidate_pairs(
        points,
        _rootsift(descriptors),
        panel_ids,
        float(np.hypot(*working.shape)),
        config,
    )

    grouped: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for left, right in candidates:
        left_panel, right_panel = int(panel_ids[left]), int(panel_ids[right])
        if left_panel > right_panel:
            left, right = right, left
            left_panel, right_panel = right_panel, left_panel
        grouped.setdefault((left_panel, right_panel), []).append((int(left), int(right)))

    masks: list[np.ndarray] = []
    verified_groups: list[np.ndarray] = []
    image_area = gray.shape[0] * gray.shape[1]
    for _, pairs in sorted(grouped.items(), key=lambda item: len(item[1]), reverse=True):
        group = np.asarray(pairs, dtype=np.int32)
        if len(group) < config.min_matches:
            continue
        _, inliers = cv2.estimateAffine2D(
            points[group[:, 0]],
            points[group[:, 1]],
            method=cv2.RANSAC,
            ransacReprojThreshold=config.reprojection_threshold,
            maxIters=10000,
            confidence=0.999,
            refineIters=20,
        )
        if inliers is None:
            continue
        accepted = group[inliers.ravel().astype(bool)]
        if len(accepted) < config.min_matches:
            continue
        if len(accepted) / len(group) < config.min_inlier_ratio:
            continue
        pair_masks = [
            _mask_from_points(gray.shape, points, sizes, accepted[:, side], scale, config)
            for side in (0, 1)
        ]
        valid = [
            mask
            for mask in pair_masks
            if config.min_mask_area_fraction
            <= mask.sum() / image_area
            <= config.max_mask_area_fraction
        ]
        if len(valid) == 2:
            masks.extend(valid)
            verified_groups.append(accepted)
        if len(masks) >= config.max_instances:
            break

    verified = np.vstack(verified_groups) if verified_groups else np.empty((0, 2), np.int32)
    masks = masks[: config.max_instances]
    return KeypointResult(
        masks=masks,
        keypoints=points / scale,
        candidate_pairs=candidates,
        verified_pairs=verified,
        diagnostics={
            "method": "panel_rootsift",
            "panels": len(boxes),
            "assigned_keypoints": int((panel_ids >= 0).sum()),
            "keypoints": len(points),
            "candidate_pairs": len(candidates),
            "verified_pairs": len(verified),
            "raw_instances": len(masks),
            "instances": len(masks),
            "covered_area_fraction": float(
                np.logical_or.reduce(masks).mean() if masks else 0.0
            ),
            "seconds": perf_counter() - started,
        },
    )
