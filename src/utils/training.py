"""Shared PyTorch training, evaluation, checkpoint, and plotting helpers."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
from matplotlib.figure import Figure
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNetV2, ResNet

from src.config import CLASS_NAMES
from src.utils.metrics import compute_classification_metrics
from src.utils.tta import predict_with_tta


def resolve_device(device_arg: str = "auto") -> torch.device:
    """Resolve 'auto'/'cpu'/'cuda' into a torch.device, validating CUDA availability."""
    if device_arg == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        name = device_arg
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available in this Python environment. Install a CUDA build of PyTorch."
        )
    return torch.device(name)


def load_checkpoint_state(
    checkpoint_path: str | Path,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load a PyTorch state_dict, unwrapping common checkpoint wrapper keys."""
    weights = torch.load(Path(checkpoint_path), map_location=device, weights_only=True)
    if isinstance(weights, dict):
        for key in ("model_state_dict", "state_dict"):
            if key in weights and isinstance(weights[key], dict):
                return weights[key]
    return weights


def set_frozen_backbone_eval(model: nn.Module, *, unfreeze_layer4: bool = False) -> None:
    """Keep frozen backbone BatchNorm layers in eval mode while training unlocked heads."""
    if isinstance(model, MobileNetV2):
        model.features.eval()
    elif isinstance(model, ResNet):
        model.eval()
        if unfreeze_layer4:
            model.layer4.train()
        model.fc.train()


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.CrossEntropyLoss,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    *,
    mode_fn: Callable[[nn.Module], None] | None = None,
) -> tuple[float, float]:
    """Run one training or validation epoch and return (loss, accuracy)."""
    training = optimizer is not None
    model.train(training)
    if training and mode_fn is not None:
        mode_fn(model)

    total_loss = 0.0
    correct = 0
    samples = 0

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            correct += (logits.argmax(dim=1) == labels).sum().item()
            samples += batch_size

    return total_loss / samples, correct / samples


@torch.inference_mode()
def evaluate_model(
    model: nn.Module,
    dataset: Dataset[tuple[torch.Tensor, int]],
    device: torch.device,
    *,
    use_tta: bool = False,
) -> dict[str, Any]:
    """Evaluate a model per-image (optionally with TTA) and compute metrics + latency."""
    model.eval()
    truth: list[int] = []
    predictions: list[int] = []

    start = perf_counter()
    for index in range(len(dataset)):  # type: ignore[arg-type]
        image, label = dataset[index]
        batch = image.unsqueeze(0).to(device)
        if use_tta:
            _, preds = predict_with_tta(model, batch)
            pred = int(preds.item())
        else:
            pred = int(model(batch).argmax(dim=1).item())
        predictions.append(pred)
        truth.append(label)
    latency_ms = 1000.0 * (perf_counter() - start) / len(dataset)  # type: ignore[arg-type]

    return compute_classification_metrics(
        truth,
        predictions,
        class_names=CLASS_NAMES,
        latency_ms_per_image=latency_ms,
    )


def plot_learning_curves(
    history: dict[str, list[float]],
    output_path: Path,
    *,
    stage_split_epoch: int | None = None,
) -> None:
    """Plot train/val loss & accuracy curves, with an optional Stage 1 -> Stage 2 marker."""
    n_epochs = len(history["val_accuracy"])
    epochs = range(1, n_epochs + 1)
    figsize = (10, 3.8) if stage_split_epoch is not None else (9, 3.5)
    figure = Figure(figsize=figsize, layout="constrained")
    for axis, metric in zip(figure.subplots(1, 2), ("loss", "accuracy")):
        for split in ("train", "val"):
            axis.plot(epochs, history[f"{split}_{metric}"], marker="o", label=split)
        if stage_split_epoch is not None and 0 < stage_split_epoch < n_epochs:
            axis.axvline(
                stage_split_epoch + 0.5,
                color="#64748B",
                linestyle="--",
                linewidth=1.2,
                label="Stage 2 unfreeze",
            )
        axis.set(xlabel="Epoch", ylabel=metric.capitalize())
        axis.legend()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300)
