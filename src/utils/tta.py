"""Test-Time Augmentation (TTA) helpers for inference and ablation."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.config import TTA_CONFIG


def slight_center_crop_and_resize(
    images: torch.Tensor,
    crop_ratio: float = TTA_CONFIG["crop_ratio"],
) -> torch.Tensor:
    """Center-crop outer border and resize back to original [B, C, H, W]."""
    _, _, h, w = images.shape
    new_h = int(h * crop_ratio)
    new_w = int(w * crop_ratio)
    top = (h - new_h) // 2
    left = (w - new_w) // 2
    cropped = images[:, :, top : top + new_h, left : left + new_w]
    return F.interpolate(cropped, size=(h, w), mode="bilinear", align_corners=False)


@torch.no_grad()
def predict_with_tta(
    model: torch.nn.Module,
    images: torch.Tensor,
    use_crop_flip: bool = TTA_CONFIG["use_crop_flip"],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run Test-Time Augmentation on a batch [B, 3, H, W] and return mean probs + preds."""
    views = [
        images,
        torch.flip(images, dims=[3]),
        slight_center_crop_and_resize(images, TTA_CONFIG["crop_ratio"]),
    ]
    if use_crop_flip:
        views.append(torch.flip(views[2], dims=[3]))

    probs_sum: torch.Tensor | None = None
    for view in views:
        probs = F.softmax(model(view), dim=1)
        probs_sum = probs if probs_sum is None else probs_sum + probs

    assert probs_sum is not None
    avg_probs = probs_sum / len(views)
    return avg_probs, avg_probs.argmax(dim=1)
