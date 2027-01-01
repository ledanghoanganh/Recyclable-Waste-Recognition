"""Run baseline vs Test-Time Augmentation (TTA) ablation on the test split."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import MANIFEST_PATH, MODELS_DIR, SEED, TTA_CONFIG  # noqa: E402
from src.train_models import load_model  # noqa: E402
from src.utils.data import WasteDataset  # noqa: E402
from src.utils.io import load_splits  # noqa: E402
from src.utils.reproducibility import seed_everything  # noqa: E402

RESNET_DIR = MODELS_DIR / "resnet50"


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
    cropped = images[:, :, top:top + new_h, left:left + new_w]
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


def evaluate_baseline_vs_tta(
    model: torch.nn.Module,
    test_loader: DataLoader,
    device: torch.device,
) -> None:
    """Evaluate baseline vs TTA on the same test_loader for ablation reporting."""
    model.eval()
    all_labels: list[int] = []
    preds_base: list[int] = []
    preds_tta: list[int] = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            all_labels.extend(labels.numpy())
            preds_base.extend(model(images).argmax(dim=1).cpu().numpy())
            _, batch_preds_tta = predict_with_tta(model, images)
            preds_tta.extend(batch_preds_tta.cpu().numpy())

    acc_base = accuracy_score(all_labels, preds_base) * 100
    f1_base = f1_score(all_labels, preds_base, average="macro") * 100
    acc_tta = accuracy_score(all_labels, preds_tta) * 100
    f1_tta = f1_score(all_labels, preds_tta, average="macro") * 100

    print(f"Baseline | Accuracy: {acc_base:.2f}% | Macro F1: {f1_base:.2f}%")
    print(f"With TTA | Accuracy: {acc_tta:.2f}% | Macro F1: {f1_tta:.2f}%")
    print(f"Gain     | Accuracy: {acc_tta - acc_base:+.2f}% | Macro F1: {f1_tta - f1_base:+.2f}%")


if __name__ == "__main__":
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(RESNET_DIR, device)
    test_rows = load_splits(MANIFEST_PATH, split="test")
    test_dataset = WasteDataset(test_rows)
    test_loader = DataLoader(
        test_dataset,
        batch_size=TTA_CONFIG["batch_size"],
        pin_memory=(device.type == "cuda"),
    )
    evaluate_baseline_vs_tta(model, test_loader, device)
