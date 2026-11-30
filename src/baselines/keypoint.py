"""ORB/SIFT copy-move baseline with geometric verification."""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter

import cv2
import numpy as np
from sklearn.cluster import DBSCAN


@dataclass(frozen=True)
class KeypointConfig:
    method: str = "sift"
    max_side: int = 1400
    max_features: int = 5000
    knn: int = 8
    ratio_threshold: float = 0.78
    exclusion_radius_fraction: float = 0.04
    displacement_eps_fraction: float = 0.025
    min_cluster_matches: int = 6
    min_inlier_ratio: float = 0.35
    reprojection_threshold: float = 4.0
    max_instances: int = 6
    point_radius: int = 9
    support_radius_scale: float = 0.75
    mask_mode: str = "circles"
    min_mask_area_fraction: float = 0.0005
    max_mask_area_fraction: float = 0.35
    decision_min_verified_pairs: int = 0


@dataclass
class KeypointResult:
    masks: list[np.ndarray]
    keypoints: np.ndarray
    candidate_pairs: np.ndarray
    verified_pairs: np.ndarray
    diagnostics: dict[str, float | int | str] = field(default_factory=dict)


def _resize(gray: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    longest = max(gray.shape)
    if longest <= max_side:
        return gray, 1.0
    scale = max_side / longest
    resized = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return resized, scale


def _detector(config: KeypointConfig):
    method = config.method.lower()
    if method == "orb":
        return cv2.ORB_create(
            nfeatures=config.max_features,
            scaleFactor=1.2,
            nlevels=8,
            fastThreshold=10,
        ), cv2.NORM_HAMMING
    if method == "sift":
        return cv2.SIFT_create(
            nfeatures=config.max_features,
            contrastThreshold=0.02,
            edgeThreshold=15,
        ), cv2.NORM_L2
    raise ValueError(f"Unknown keypoint method: {config.method}")


def _nonlocal_pairs(
    points: np.ndarray,
    descriptors: np.ndarray,
    norm: int,
    config: KeypointConfig,
    diagonal: float,
) -> np.ndarray:
    matcher = cv2.BFMatcher(norm)
    neighbors = matcher.knnMatch(descriptors, descriptors, k=min(config.knn, len(points)))
    exclusion_radius = config.exclusion_radius_fraction * diagonal
    directed: dict[int, int] = {}
    for source, candidates in enumerate(neighbors):
        valid = [
            match
            for match in candidates
            if match.trainIdx != source
            and np.linalg.norm(points[source] - points[match.trainIdx]) >= exclusion_radius
        ]
        if len(valid) < 2:
            continue
        if valid[0].distance < config.ratio_threshold * max(valid[1].distance, 1e-12):
            directed[source] = valid[0].trainIdx

    # Mutual matches are preferred. If too few survive, keep deduplicated one-way
    # pairs so that the baseline still exposes difficult cases diagnostically.
    mutual = {
        tuple(sorted((source, target)))
        for source, target in directed.items()
        if directed.get(target) == source
    }
    pairs = mutual if len(mutual) >= config.min_cluster_matches else {
        tuple(sorted((source, target))) for source, target in directed.items()
    }
    if not pairs:
        return np.empty((0, 2), dtype=np.int32)
    return np.asarray(sorted(pairs), dtype=np.int32)


def _orient_pairs(points: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    oriented = pairs.copy()
    for index, (left, right) in enumerate(oriented):
        p_left, p_right = points[left], points[right]
        if (p_left[0], p_left[1]) > (p_right[0], p_right[1]):
            oriented[index] = (right, left)
    return oriented


def _support_mask(
    shape: tuple[int, int],
    points: np.ndarray,
    sizes: np.ndarray,
    indices: np.ndarray,
    scale: float,
    config: KeypointConfig,
) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    original_points = points[indices] / scale
    original_sizes = sizes[indices] / scale
    radii = np.maximum(
        config.point_radius,
        np.rint(original_sizes * config.support_radius_scale).astype(int),
    )
    if config.mask_mode == "endpoint_hull" and len(original_points) >= 3:
        hull = cv2.convexHull(np.rint(original_points).astype(np.int32))
        if cv2.contourArea(hull) > 0:
            cv2.fillConvexPoly(mask, hull, 1)
            radius = int(np.median(radii))
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)
            )
            mask = cv2.dilate(mask, kernel)
        else:
            for point, radius in zip(original_points, radii):
                cv2.circle(
                    mask, tuple(np.rint(point).astype(int)), int(radius), 1, -1
                )
    elif config.mask_mode == "circles" or len(original_points) < 3:
        for point, radius in zip(original_points, radii):
            cv2.circle(mask, tuple(np.rint(point).astype(int)), int(radius), 1, -1)
    else:
        raise ValueError(f"Unknown keypoint mask mode: {config.mask_mode}")
    kernel_size = max(3, 2 * config.point_radius + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask.astype(bool)


def detect_copy_move(image: np.ndarray, config: KeypointConfig) -> KeypointResult:
    """Detect duplicated regions in one RGB/BGR or grayscale image."""
    started = perf_counter()
    if config.mask_mode not in {"circles", "endpoint_hull"}:
        raise ValueError(f"Unknown keypoint mask mode: {config.mask_mode}")
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 2:
        gray = image
    else:
        raise ValueError(f"Unsupported image shape: {image.shape}")
    working, scale = _resize(gray, config.max_side)
    detector, norm = _detector(config)
    keypoints, descriptors = detector.detectAndCompute(working, None)
    if descriptors is None or len(keypoints) < 2:
        return KeypointResult([], np.empty((0, 2)), np.empty((0, 2), int), np.empty((0, 2), int), {
            "method": config.method, "keypoints": len(keypoints), "seconds": perf_counter() - started
        })

    points = np.asarray([keypoint.pt for keypoint in keypoints], dtype=np.float32)
    sizes = np.asarray([keypoint.size for keypoint in keypoints], dtype=np.float32)
    diagonal = float(np.hypot(*working.shape))
    candidates = _nonlocal_pairs(points, descriptors, norm, config, diagonal)
    oriented = _orient_pairs(points, candidates)
    if len(oriented) < config.min_cluster_matches:
        return KeypointResult([], points / scale, candidates, np.empty((0, 2), int), {
            "method": config.method, "keypoints": len(points), "candidate_pairs": len(candidates),
            "verified_pairs": 0, "instances": 0, "seconds": perf_counter() - started
        })

    displacements = (points[oriented[:, 1]] - points[oriented[:, 0]]) / diagonal
    labels = DBSCAN(
        eps=config.displacement_eps_fraction,
        min_samples=config.min_cluster_matches,
    ).fit_predict(displacements)

    masks: list[np.ndarray] = []
    verified_groups: list[np.ndarray] = []
    image_area = gray.shape[0] * gray.shape[1]
    for label in sorted(set(labels) - {-1}):
        group = oriented[labels == label]
        source = points[group[:, 0]]
        target = points[group[:, 1]]
        _, inliers = cv2.estimateAffinePartial2D(
            source,
            target,
            method=cv2.RANSAC,
            ransacReprojThreshold=config.reprojection_threshold,
            maxIters=5000,
            confidence=0.999,
        )
        if inliers is None:
            continue
        accepted = group[inliers.ravel().astype(bool)]
        if len(accepted) < config.min_cluster_matches:
            continue
        if len(accepted) / len(group) < config.min_inlier_ratio:
            continue
        pair_masks = [
            _support_mask(gray.shape, points, sizes, accepted[:, side], scale, config)
            for side in (0, 1)
        ]
        for mask in pair_masks:
            area_fraction = mask.sum() / image_area
            if (
                config.min_mask_area_fraction
                <= area_fraction
                <= config.max_mask_area_fraction
            ):
                masks.append(mask)
        verified_groups.append(accepted)
        if len(masks) >= config.max_instances:
            break

    verified = (
        np.vstack(verified_groups) if verified_groups else np.empty((0, 2), dtype=np.int32)
    )
    raw_masks = masks[: config.max_instances]
    accepted_masks = (
        raw_masks
        if len(verified) >= config.decision_min_verified_pairs
        else []
    )
    return KeypointResult(
        masks=accepted_masks,
        keypoints=points / scale,
        candidate_pairs=candidates,
        verified_pairs=verified,
        diagnostics={
            "method": config.method,
            "keypoints": len(points),
            "candidate_pairs": len(candidates),
            "verified_pairs": len(verified),
            "raw_instances": len(raw_masks),
            "instances": len(accepted_masks),
            "decision_min_verified_pairs": config.decision_min_verified_pairs,
            "mask_mode": config.mask_mode,
            "covered_area_fraction": float(
                np.logical_or.reduce(accepted_masks).mean()
                if accepted_masks
                else 0.0
            ),
            "seconds": perf_counter() - started,
        },
    )
