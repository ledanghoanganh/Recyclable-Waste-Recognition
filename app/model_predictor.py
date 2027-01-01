"""ResNet50 waste predictor with Grad-CAM for the Streamlit app."""

from __future__ import annotations

import pathlib
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision import models, transforms

CLASS_NAMES: tuple[str, ...] = ("paper", "plastic", "glass", "metal", "organic")
IMAGE_SIZE: tuple[int, int] = (224, 224)
CLAHE_CLIP_LIMIT: float = 2.0
CLAHE_TILE_GRID_SIZE: tuple[int, int] = (8, 8)

PROJECT_DIR = pathlib(__file__).parents[2]
MODEL_PATH = PROJECT_DIR / "outputs" / "models" / "resnet50" / "best_model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_MODEL_CACHE: nn.Module | None = None
_PREPROCESS = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])


def _get_model() -> nn.Module:
    global _MODEL_CACHE
    if _MODEL_CACHE is None:
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))

        state_dict = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
        if isinstance(state_dict, dict):
            for key in ("model_state_dict", "state_dict"):
                if key in state_dict and isinstance(state_dict[key], dict):
                    state_dict = state_dict[key]
                    break
        if any(k.startswith("module.") for k in state_dict):
            state_dict = {k.removeprefix("module."): v for k, v in state_dict.items()}

        model.load_state_dict(state_dict)
        model.to(DEVICE)
        model.eval()
        _MODEL_CACHE = model
    return _MODEL_CACHE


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


def _build_gradcam(
    rgb_resized: np.ndarray,
    target_index: int | None = None,
    input_tensor: torch.Tensor | None = None,
) -> np.ndarray:
    """Generate a Grad-CAM RGB uint8 overlay on the 224x224 resized image."""
    model = _get_model()
    tensor = (
        input_tensor.detach().clone()
        if input_tensor is not None
        else _PREPROCESS(rgb_resized).unsqueeze(0).to(DEVICE)
    )

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []
    target_layer = model.layer4[-1]

    fwd_handle = target_layer.register_forward_hook(
        lambda _module, _inputs, output: activations.append(output.detach())
    )
    bwd_handle = target_layer.register_full_backward_hook(
        lambda _module, _grad_in, grad_out: gradients.append(grad_out[0].detach())
    )

    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = model(tensor)
            class_idx = (
                int(torch.argmax(logits, dim=-1).item())
                if target_index is None
                else target_index
            )
            logits[0, class_idx].backward()
    finally:
        fwd_handle.remove()
        bwd_handle.remove()

    act = activations[0][0]
    grad = gradients[0][0]
    weights = grad.mean(dim=(1, 2), keepdim=True)
    cam = torch.relu((weights * act).sum(dim=0)).cpu().numpy()

    cam_max = float(cam.max())
    if cam_max > 0.0:
        cam = cam / cam_max
    cam_resized = cv2.resize(cam, IMAGE_SIZE, interpolation=cv2.INTER_LINEAR)

    heatmap_bgr = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(rgb_resized, 0.55, heatmap_rgb, 0.45, 0)
    return np.ascontiguousarray(overlay, dtype=np.uint8)


def _build_intermediates(
    rgb_image: np.ndarray,
    target_index: int | None = None,
    input_tensor: torch.Tensor | None = None,
) -> dict[str, np.ndarray | None]:
    """Generate intermediate image-processing outputs including Grad-CAM."""
    resized = cv2.resize(rgb_image, IMAGE_SIZE, interpolation=cv2.INTER_LINEAR)
    denoised = cv2.GaussianBlur(resized, (3, 3), 0)

    lab = cv2.cvtColor(denoised, cv2.COLOR_RGB2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe_op = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID_SIZE)
    l_clahe = clahe_op.apply(l_chan)
    clahe = cv2.cvtColor(cv2.merge((l_clahe, a_chan, b_chan)), cv2.COLOR_LAB2RGB)

    gray = cv2.cvtColor(clahe, cv2.COLOR_RGB2GRAY)
    canny = cv2.Canny(gray, 100, 200)
    gradcam = _build_gradcam(resized, target_index=target_index, input_tensor=input_tensor)

    return {
        "original": rgb_image,
        "resized": resized,
        "denoised": denoised,
        "clahe": clahe,
        "canny": canny,
        "gradcam": gradcam,
    }


def _model_probabilities(
    rgb_image: np.ndarray,
    input_tensor: torch.Tensor | None = None,
) -> dict[str, float]:
    """Generate class probabilities from an RGB uint8 image."""
    model = _get_model()
    tensor = (
        input_tensor
        if input_tensor is not None
        else _PREPROCESS(rgb_image).unsqueeze(0).to(DEVICE)
    )
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
    return {name: float(prob) for name, prob in zip(CLASS_NAMES, probs)}


def predict_with_intermediates(image: Image.Image | np.ndarray) -> dict[str, Any]:
    """Run ResNet50 prediction and return intermediate images with Grad-CAM.

    Args:
        image: Input image as ``PIL.Image`` or RGB/grayscale ``np.ndarray``.

    Returns:
        Dictionary matching ``docs/interface-contract.md`` §4.2 with keys
        ``pred_label``, ``pred_index``, ``confidence``, ``probs``,
        ``intermediates``, and ``latency_ms``.
    """
    start = time.perf_counter()
    rgb_image = _to_rgb_uint8(image)
    input_tensor = _PREPROCESS(rgb_image).unsqueeze(0).to(DEVICE)
    probs = _model_probabilities(rgb_image, input_tensor=input_tensor)

    pred_index = max(range(len(CLASS_NAMES)), key=lambda idx: probs[CLASS_NAMES[idx]])
    pred_label = CLASS_NAMES[pred_index]
    confidence = probs[pred_label]
    intermediates = _build_intermediates(
        rgb_image,
        target_index=pred_index,
        input_tensor=input_tensor,
    )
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
