"""Image preprocessing: aspect-preserving resize, light sharpening, ImageNet normalization.

Denoising and CLAHE are intentionally excluded from this pipeline.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    AUGMENTATION_CONFIG,
    CANNY_THRESHOLDS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMAGE_SIZE,
    PAD_COLOR,
    SHARPEN_PARAMS,
)


def _to_rgb_uint8(image: Image.Image | np.ndarray) -> np.ndarray:
    """Convert a PIL image or RGB uint8 ndarray to RGB uint8 ndarray."""
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    array = np.asarray(image)
    if array.dtype != np.uint8:
        raise TypeError(f"Expected uint8 image, received {array.dtype}")
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"Expected RGB image with shape (H, W, 3), received {array.shape}")
    return np.ascontiguousarray(array)


def _resize_with_padding(rgb: np.ndarray) -> np.ndarray:
    """Resize to fit 224x224 with the notebook's LANCZOS method, without crop."""
    height, width = rgb.shape[:2]
    if height < 1 or width < 1:
        raise ValueError("Image dimensions must be non-zero")
    target_w, target_h = IMAGE_SIZE
    scale = min(target_w / width, target_h / height)
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    resized = np.asarray(
        Image.fromarray(rgb, mode="RGB").resize(new_size, Image.Resampling.LANCZOS),
        dtype=np.uint8,
    )
    canvas = np.full((target_h, target_w, 3), PAD_COLOR, dtype=np.uint8)
    x = (target_w - new_size[0]) // 2
    y = (target_h - new_size[1]) // 2
    canvas[y:y + new_size[1], x:x + new_size[0]] = resized
    return canvas


def _sharpen(rgb: np.ndarray) -> np.ndarray:
    image = Image.fromarray(rgb, mode="RGB")
    result = image.filter(ImageFilter.UnsharpMask(
        radius=SHARPEN_PARAMS[0], percent=SHARPEN_PARAMS[1], threshold=SHARPEN_PARAMS[2]
    ))
    return np.asarray(result, dtype=np.uint8)


def _normalize(rgb: np.ndarray) -> np.ndarray:
    unit = rgb.astype(np.float32) / 255.0
    return ((unit - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)


def _pipeline_stages(image: Image.Image | np.ndarray) -> dict[str, np.ndarray]:
    original = _to_rgb_uint8(image)
    resized = _resize_with_padding(original)
    sharpened = _sharpen(resized)
    normalized = _normalize(sharpened)
    gray = cv2.cvtColor(sharpened, cv2.COLOR_RGB2GRAY)
    canny = cv2.Canny(gray, threshold1=CANNY_THRESHOLDS[0], threshold2=CANNY_THRESHOLDS[1])
    return {
        "original": original,
        "resized": resized,
        "sharpened": sharpened,
        "normalized": normalized,
        "canny": canny,
    }


def preprocess_image(image: Image.Image | np.ndarray) -> np.ndarray:
    """RGB uint8 -> ImageNet-normalized float32 ndarray, shape (224, 224, 3)."""
    return _pipeline_stages(image)["normalized"]


def preprocess_for_display(image: Image.Image | np.ndarray) -> dict[str, np.ndarray]:
    """Return five intermediate results: original, resized, sharpened, normalized, canny."""
    return _pipeline_stages(image)


def get_train_augmentation():
    """Return train-only augmentation followed by ImageNet normalization.

    Apply to an RGB PIL image after resize and light sharpening. Do not use for
    validation or test data.
    """
    from torchvision import transforms

    jitter = AUGMENTATION_CONFIG["color_jitter"]
    return transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(AUGMENTATION_CONFIG["rotation_degrees"]),
        transforms.ColorJitter(**jitter),
        transforms.RandomResizedCrop(AUGMENTATION_CONFIG["random_resized_crop_size"]),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN.tolist(), std=IMAGENET_STD.tolist()),
    ])


def save_preprocessing_figure(
    image: Image.Image | np.ndarray | str | Path,
    output_path: str | Path,
) -> Path:
    """Save five before/after panels; Canny is a display-only diagnostic."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            stages = _pipeline_stages(opened)
    else:
        stages = _pipeline_stages(image)
    normalized_view = np.clip(
        (stages["normalized"] * IMAGENET_STD + IMAGENET_MEAN) * 255.0, 0, 255
    ).astype(np.uint8)
    panels = [
        ("Original", stages["original"]),
        ("Resize + padding", stages["resized"]),
        ("Light UnsharpMask", stages["sharpened"]),
        ("ImageNet Normalize (display)", normalized_view),
        ("Canny (display only)", stages["canny"]),
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(16, 3.7))
    for ax, (title, pixels) in zip(axes, panels):
        ax.imshow(pixels, cmap="gray" if pixels.ndim == 2 else None)
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return destination
