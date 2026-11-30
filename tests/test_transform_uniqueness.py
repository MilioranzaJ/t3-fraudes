import cv2
import numpy as np

from src.geometry.transform_uniqueness import analyze


def texture(rng, height, width):
    return cv2.GaussianBlur((rng.random((height, width)) * 255).astype(np.uint8), (5, 5), 1.5)


def test_copy_move_has_single_unscaled_transformation():
    rng = np.random.default_rng(1)
    base = texture(rng, 500, 700)
    forged = base.copy()
    forged[300:450, 450:650] = base[40:190, 60:260]
    result = analyze(cv2.cvtColor(forged, cv2.COLOR_GRAY2BGR))
    assert result.features["h1"] >= result.features["orig_verified"] > 0
    assert result.features["ratio21"] < 0.2
    assert result.features["log_scale"] < 0.05
    assert len(result.unique_masks) == 2


def test_zoom_inset_has_scale_change():
    rng = np.random.default_rng(2)
    base = texture(rng, 600, 800)
    inset = base.copy()
    inset[250:550, 400:800] = cv2.resize(base[100:250, 100:300], None, fx=2, fy=2)
    result = analyze(cv2.cvtColor(inset, cv2.COLOR_GRAY2BGR))
    assert result.features["h1"] > 0
    assert result.features["log_scale"] > 0.5


def test_plain_texture_has_no_hypothesis():
    rng = np.random.default_rng(3)
    result = analyze(cv2.cvtColor(texture(rng, 400, 500), cv2.COLOR_GRAY2BGR))
    assert result.features["h1"] == 0
    assert result.unique_masks == []
