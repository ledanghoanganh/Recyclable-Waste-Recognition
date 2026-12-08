"""Deterministic mock waste predictor for the Streamlit app skeleton."""

from __future__ import annotations

import hashlib
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image

CLASS_NAMES: tuple[str, ...] = ("paper", "plastic", "glass", "metal", "organic")
IMAGE_SIZE: tuple[int, int] = (224, 224)
CLAHE_CLIP_LIMIT: float = 2.0
CLAHE_TILE_GRID_SIZE: tuple[int, int] = (8, 8)


def _to_rgb_uint8(image: Image.Image | np.ndarray) -> np.ndarray:
    """Convert PIL image or NumPy array into a contiguous RGB uint8 array."""
    if isinstance(image, Image.Image):
        return np.ascontiguousarray(np.asarray(image.convert("RGB"), dtype=np.uint8))

    if isinstance(image, np.ndarray):
        arr = image
        if np.issubdtype(arr.dtype, np.floating):
            max_val = float(np.max(arr)) if arr.size > 0 else 0.0
            if max_val <= 1.0:
                arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)

        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        elif arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected 2D or 3/4-channel image array, got shape {image.shape}.")
        return np.ascontiguousarray(arr)

    raise TypeError(f"Unsupported image type: {type(image).__name__}")


def _build_intermediates(rgb_image: np.ndarray) -> dict[str, np.ndarray | None]:
    """Generate intermediate image-processing outputs for display."""
    resized = cv2.resize(rgb_image, IMAGE_SIZE, interpolation=cv2.INTER_LINEAR)
    denoised = cv2.GaussianBlur(resized, (3, 3), 0)

    lab = cv2.cvtColor(denoised, cv2.COLOR_RGB2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe_op = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID_SIZE)
    l_clahe = clahe_op.apply(l_chan)
    clahe = cv2.cvtColor(cv2.merge((l_clahe, a_chan, b_chan)), cv2.COLOR_LAB2RGB)

    gray = cv2.cvtColor(clahe, cv2.COLOR_RGB2GRAY)
    canny = cv2.Canny(gray, 100, 200)

    return {
        "original": rgb_image,
        "resized": resized,
        "denoised": denoised,
        "clahe": clahe,
        "canny": canny,
        "gradcam": None,
    }


def _mock_probabilities(rgb_image: np.ndarray) -> dict[str, float]:
    """Generate deterministic class probabilities from image content."""
    digest = hashlib.md5(rgb_image.tobytes()).digest()
    seed = int.from_bytes(digest[:8], "little")
    rng = np.random.default_rng(seed)

    dominant = int(rng.integers(0, len(CLASS_NAMES)))
    logits = rng.uniform(0.0, 1.0, size=len(CLASS_NAMES))
    logits[dominant] += float(rng.uniform(2.0, 4.0))

    exp_logits = np.exp(logits - np.max(logits))
    probs = exp_logits / np.sum(exp_logits)

    rounded = [round(float(p), 4) for p in probs]
    rounded[dominant] = round(rounded[dominant] + (1.0 - sum(rounded)), 4)

    return {name: prob for name, prob in zip(CLASS_NAMES, rounded)}


def predict_with_intermediates(image: Image.Image | np.ndarray) -> dict[str, Any]:
    """Run deterministic mock prediction and return intermediate images.

    Args:
        image: Input image as ``PIL.Image`` or RGB/grayscale ``np.ndarray``.

    Returns:
        Dictionary matching ``docs/interface-contract.md`` §4.2 with keys
        ``pred_label``, ``pred_index``, ``confidence``, ``probs``,
        ``intermediates``, and ``latency_ms``.
    """
    start = time.perf_counter()
    rgb_image = _to_rgb_uint8(image)
    intermediates = _build_intermediates(rgb_image)
    probs = _mock_probabilities(rgb_image)

    pred_index = max(range(len(CLASS_NAMES)), key=lambda idx: probs[CLASS_NAMES[idx]])
    pred_label = CLASS_NAMES[pred_index]
    confidence = probs[pred_label]
    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

    return {
        "pred_label": pred_label,
        "pred_index": pred_index,
        "confidence": confidence,
        "probs": probs,
        "intermediates": intermediates,
        "latency_ms": latency_ms,
    }


if __name__ == "__main__":
    sample = np.zeros((384, 512, 3), dtype=np.uint8)
    sample[:, :, 1] = 180
    result = predict_with_intermediates(sample)
    shapes = {
        key: (val.shape, str(val.dtype)) if val is not None else None
        for key, val in result["intermediates"].items()
    }
    print(
        {
            "pred_label": result["pred_label"],
            "pred_index": result["pred_index"],
            "confidence": result["confidence"],
            "probs": result["probs"],
            "intermediates": shapes,
            "latency_ms": result["latency_ms"],
        }
    )
