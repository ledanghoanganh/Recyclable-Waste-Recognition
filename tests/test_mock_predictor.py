"""Unit tests for app/mock_predictor.py."""

from __future__ import annotations

import numpy as np
from PIL import Image
import pytest

import mock_predictor


def test_schema_and_probabilities() -> None:
    rgb = np.full((300, 400, 3), 120, dtype=np.uint8)
    result = mock_predictor.predict_with_intermediates(rgb)

    assert set(result.keys()) == {
        "pred_label",
        "pred_index",
        "confidence",
        "probs",
        "intermediates",
        "latency_ms",
    }
    assert list(result["probs"].keys()) == list(mock_predictor.CLASS_NAMES)
    assert abs(sum(result["probs"].values()) - 1.0) < 1e-3
    assert result["pred_label"] == mock_predictor.CLASS_NAMES[result["pred_index"]]
    assert result["confidence"] == result["probs"][result["pred_label"]]
    assert result["latency_ms"] >= 0.0


def test_deterministic_output() -> None:
    rgb = np.full((256, 256, 3), 75, dtype=np.uint8)
    r1 = mock_predictor.predict_with_intermediates(rgb)
    r2 = mock_predictor.predict_with_intermediates(rgb)

    assert r1["pred_label"] == r2["pred_label"]
    assert r1["pred_index"] == r2["pred_index"]
    assert r1["probs"] == r2["probs"]


def test_intermediates_shapes_and_dtypes() -> None:
    rgb = np.full((384, 512, 3), 150, dtype=np.uint8)
    inter = mock_predictor.predict_with_intermediates(rgb)["intermediates"]

    assert inter["original"].shape == (384, 512, 3)
    assert inter["original"].dtype == np.uint8
    for key in ("resized", "denoised", "clahe"):
        assert inter[key].shape == (224, 224, 3)
        assert inter[key].dtype == np.uint8
    assert inter["canny"].shape == (224, 224)
    assert inter["canny"].dtype == np.uint8
    assert inter["gradcam"] is None


def test_supported_input_formats() -> None:
    pil_rgb = Image.new("RGB", (120, 90), (10, 20, 30))
    pil_rgba = Image.new("RGBA", (120, 90), (10, 20, 30, 255))
    gray = np.zeros((100, 100), dtype=np.uint8)
    float_rgb = np.full((100, 100, 3), 0.5, dtype=np.float32)

    for sample in (pil_rgb, pil_rgba, gray, float_rgb):
        result = mock_predictor.predict_with_intermediates(sample)
        assert result["pred_label"] in mock_predictor.CLASS_NAMES


def test_invalid_inputs_raise() -> None:
    with pytest.raises(TypeError):
        mock_predictor.predict_with_intermediates("not_an_image")  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        mock_predictor.predict_with_intermediates(np.zeros((100, 100, 5), dtype=np.uint8))
