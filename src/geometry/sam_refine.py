from __future__ import annotations

import cv2
import numpy as np

from src.geometry.transform_uniqueness import GLOBAL_CONFIG, _keypoints, _valid_masks, hypotheses

VARIANTS = ("hull", "sam", "sam_and_hull", "sam_or_hull", "sam_points")


def base_detection(image: np.ndarray, config=GLOBAL_CONFIG) -> dict:
    cv2.setRNGSeed(0)
    gray, working, scale, points, sizes, pairs = _keypoints(image, config)
    output = {"h1": 0, "masks": [], "source": np.empty((0, 2)), "target": np.empty((0, 2))}
    if len(pairs) < config.min_matches:
        return output
    found = hypotheses(points, pairs, config.reprojection_threshold, config.min_matches)
    if not found:
        return output
    oriented = found[0][1]
    output["h1"] = len(oriented)
    output["masks"] = _valid_masks(gray, points, sizes, (oriented[:, 0], oriented[:, 1]), scale, config)
    output["source"] = points[oriented[:, 0]] / scale
    output["target"] = points[oriented[:, 1]] / scale
    return output


def box(points: np.ndarray, shape: tuple[int, int], margin: float = 0.05) -> list[float]:
    x0, y0 = points.min(axis=0)
    x1, y1 = points.max(axis=0)
    pad_x, pad_y = max((x1 - x0) * margin, 4), max((y1 - y0) * margin, 4)
    return [float(max(0, x0 - pad_x)), float(max(0, y0 - pad_y)),
            float(min(shape[1] - 1, x1 + pad_x)), float(min(shape[0] - 1, y1 + pad_y))]


class SamRefiner:
    def __init__(self, model_dir: str, device: str = "cpu") -> None:
        import torch
        from transformers import SamModel, SamProcessor

        self.torch = torch
        self.device = device
        self.processor = SamProcessor.from_pretrained(model_dir, local_files_only=True)
        self.model = SamModel.from_pretrained(model_dir, local_files_only=True).eval().to(device)

    def embed(self, rgb: np.ndarray):
        inputs = self.processor(images=rgb, return_tensors="pt")
        with self.torch.inference_mode():
            embeddings = self.model.get_image_embeddings(inputs["pixel_values"].to(self.device))
        return embeddings

    def segment(self, rgb: np.ndarray, boxes: list[list[float]], points: list[np.ndarray] | None = None,
                embeddings=None):
        kwargs = {"images": rgb, "input_boxes": [boxes], "return_tensors": "pt"}
        if points is not None:
            kwargs["input_points"] = [[p.tolist() for p in points]]
            kwargs["input_labels"] = [[[1] * len(p) for p in points]]
        inputs = self.processor(**kwargs)
        if embeddings is None:
            embeddings = self.embed(rgb)
        prompts = {k: v.to(self.device) for k, v in inputs.items()
                   if k in ("input_boxes", "input_points", "input_labels")}
        with self.torch.inference_mode():
            outputs = self.model(image_embeddings=embeddings, multimask_output=True, **prompts)
        masks = self.processor.image_processor.post_process_masks(
            outputs.pred_masks.cpu(), inputs["original_sizes"], inputs["reshaped_input_sizes"])[0]
        best = outputs.iou_scores[0].cpu().argmax(dim=-1)
        return [masks[i, int(best[i])].numpy().astype(bool) for i in range(len(boxes))]


def refined_variants(image: np.ndarray, detection: dict, refiner: SamRefiner, samples: int = 8) -> dict:
    hull = detection["masks"]
    if not hull:
        return {name: [] for name in VARIANTS}
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    shape = image.shape[:2]
    sides = (detection["source"], detection["target"])
    boxes = [box(side, shape) for side in sides]
    embeddings = refiner.embed(rgb)
    sam = refiner.segment(rgb, boxes, embeddings=embeddings)
    rng = np.random.default_rng(0)
    picks = [side[rng.choice(len(side), size=min(samples, len(side)), replace=False)] for side in sides]
    sam_points = refiner.segment(rgb, boxes, picks, embeddings=embeddings)
    diagonal = float(np.hypot(*shape))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(0.03 * diagonal) + 1,) * 2)
    grown = [cv2.dilate(mask.astype(np.uint8), kernel).astype(bool) for mask in hull]
    union = lambda masks: [np.logical_or.reduce(masks)] if any(m.any() for m in masks) else []
    return {
        "hull": union(hull),
        "sam": union(sam),
        "sam_and_hull": union([s & g for s, g in zip(sam, grown)]),
        "sam_or_hull": union([s | h for s, h in zip(sam, hull)]),
        "sam_points": union(sam_points),
    }
