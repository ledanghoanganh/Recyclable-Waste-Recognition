"""Shared Grad-CAM visualization helper."""

from __future__ import annotations

import cv2
import numpy as np
import torch
from torch import Tensor, nn

from src.config import IMAGE_SIZE


def compute_gradcam_overlay(
    model: nn.Module,
    tensor: Tensor,
    rgb_resized: np.ndarray,
    target_index: int,
    target_layer: nn.Module | None = None,
) -> np.ndarray:
    """Compute a Grad-CAM RGB uint8 overlay on the given target convolutional layer."""
    layer = model.layer4[-1] if target_layer is None else target_layer
    activations: list[Tensor] = []
    gradients: list[Tensor] = []

    fwd = layer.register_forward_hook(
        lambda _m, _i, out: activations.append(out.detach())
    )
    bwd = layer.register_full_backward_hook(
        lambda _m, _gi, gout: gradients.append(gout[0].detach())
    )
    try:
        model.zero_grad(set_to_none=True)
        cam_tensor = tensor.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            logits = model(cam_tensor)
            logits[0, target_index].backward()
    finally:
        fwd.remove()
        bwd.remove()

    weights = gradients[0][0].mean(dim=(1, 2), keepdim=True)
    cam = torch.relu((weights * activations[0][0]).sum(dim=0)).cpu().numpy()
    cam_max = float(cam.max())
    if cam_max > 0.0:
        cam = cam / cam_max
    cam_resized = cv2.resize(cam, IMAGE_SIZE, interpolation=cv2.INTER_LINEAR)

    heatmap_rgb = cv2.cvtColor(
        cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET),
        cv2.COLOR_BGR2RGB,
    )
    overlay = cv2.addWeighted(rgb_resized, 0.55, heatmap_rgb, 0.45, 0)
    return np.ascontiguousarray(overlay, dtype=np.uint8)
