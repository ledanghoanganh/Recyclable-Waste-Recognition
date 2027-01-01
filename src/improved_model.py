"""Two-stage fine-tuning, Label Smoothing, TTA, and Grad-CAM for ResNet50 (Issue #17)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np
import torch
from matplotlib.figure import Figure
from PIL import Image
from torch import Tensor, nn
from torch.utils.data import DataLoader
from torchvision.models import ResNet50_Weights, resnet50

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ablation_test import predict_with_tta  # noqa: E402
from src.config import (  # noqa: E402
    AUGMENTATION_CONFIG,
    CLASS_NAMES,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMPROVED_CONFIG,
    MANIFEST_PATH,
    MODELS_DIR,
    SEED,
    TABLES_DIR,
)
from src.preprocessing import preprocess_for_display  # noqa: E402
from src.utils.data import WasteDataset, image_tensor  # noqa: E402
from src.utils.io import dataset_version, load_splits, write_json  # noqa: E402
from src.utils.metrics import compute_classification_metrics, save_metrics  # noqa: E402
from src.utils.reproducibility import seed_everything  # noqa: E402

_inference_model: nn.Module | None = None


def build_improved_resnet50(*, pretrained: bool = False) -> nn.Module:
    """Build ResNet50 with frozen backbone and a 5-class linear head."""
    weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model = resnet50(weights=weights)
    model.requires_grad_(False)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    return model


def unfreeze_stage2(model: nn.Module) -> None:
    """Unfreeze ResNet50's deepest residual stage (layer4) and classifier head."""
    for param in model.layer4.parameters():
        param.requires_grad = True
    for param in model.fc.parameters():
        param.requires_grad = True


def _set_stage_mode(model: nn.Module, *, training: bool, stage: int) -> None:
    """Keep frozen BatchNorm layers in eval mode during training."""
    model.eval()
    if not training:
        return
    if stage >= 2:
        model.layer4.train()
    model.fc.train()


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.CrossEntropyLoss,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    *,
    stage: int = 1,
) -> tuple[float, float]:
    """Run one training or validation epoch and return (loss, accuracy)."""
    training = optimizer is not None
    _set_stage_mode(model, training=training, stage=stage)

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
def evaluate_improved(
    model: nn.Module,
    dataset: WasteDataset,
    device: torch.device,
    *,
    use_tta: bool = True,
) -> dict[str, Any]:
    """Evaluate model per-image (optionally with TTA) and measure latency/FPS."""
    model.eval()
    truth: list[int] = []
    predictions: list[int] = []

    start = perf_counter()
    for index in range(len(dataset)):
        image, label = dataset[index]
        batch = image.unsqueeze(0).to(device)
        if use_tta:
            _, preds = predict_with_tta(model, batch)
            pred = int(preds.item())
        else:
            pred = int(model(batch).argmax(dim=1).item())
        predictions.append(pred)
        truth.append(label)
    latency_ms = 1000.0 * (perf_counter() - start) / len(dataset)

    return compute_classification_metrics(
        truth,
        predictions,
        class_names=CLASS_NAMES,
        latency_ms_per_image=latency_ms,
    )


def plot_two_stage_history(
    history: dict[str, list[float]],
    stage1_epochs: int,
    output_path: Path,
) -> None:
    """Plot train/val loss & accuracy curves with a Stage 1 -> Stage 2 marker."""
    figure = Figure(figsize=(10, 3.8), layout="constrained")
    epochs = range(1, len(history["val_accuracy"]) + 1)
    for axis, metric in zip(figure.subplots(1, 2), ("loss", "accuracy")):
        for split in ("train", "val"):
            axis.plot(epochs, history[f"{split}_{metric}"], marker="o", label=split)
        if 0 < stage1_epochs < len(history["val_accuracy"]):
            axis.axvline(
                stage1_epochs + 0.5,
                color="#64748B",
                linestyle="--",
                linewidth=1.2,
                label="Stage 2 unfreeze",
            )
        axis.set(xlabel="Epoch", ylabel=metric.capitalize())
        axis.legend()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300)


def _compute_gradcam(
    model: nn.Module,
    tensor: Tensor,
    rgb_resized: np.ndarray,
    target_index: int,
) -> np.ndarray:
    """Compute a Grad-CAM RGB uint8 overlay on ResNet50's layer4[-1]."""
    activations: list[Tensor] = []
    gradients: list[Tensor] = []
    target_layer = model.layer4[-1]

    fwd = target_layer.register_forward_hook(
        lambda _m, _i, out: activations.append(out.detach())
    )
    bwd = target_layer.register_full_backward_hook(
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


def load_model(run_dir: str | Path, device: str | torch.device = "cpu") -> nn.Module:
    """Load an improved ResNet50 checkpoint from run_dir for inference."""
    global _inference_model
    model = build_improved_resnet50(pretrained=False).to(device)
    weights = torch.load(Path(run_dir) / "best_model.pth", map_location=device, weights_only=True)
    if isinstance(weights, dict):
        for key in ("model_state_dict", "state_dict"):
            if key in weights and isinstance(weights[key], dict):
                weights = weights[key]
                break
    model.load_state_dict(weights)
    model.eval()
    _inference_model = model
    return model


def predict_with_intermediates(
    image: Image.Image | np.ndarray,
    *,
    use_tta: bool = IMPROVED_CONFIG["use_tta"],
) -> dict[str, Any]:
    """Predict a single image (with TTA + Grad-CAM) matching interface-contract.md §4.2."""
    model = _inference_model
    if model is None:
        raise RuntimeError("Call load_model() before predict_with_intermediates().")

    start = perf_counter()
    stages = preprocess_for_display(image)
    resized = stages["resized"]
    denoised = cv2.GaussianBlur(resized, (3, 3), 0)
    lab = cv2.cvtColor(denoised, cv2.COLOR_RGB2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    l_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_chan)
    clahe = cv2.cvtColor(cv2.merge((l_clahe, a_chan, b_chan)), cv2.COLOR_LAB2RGB)

    device = next(model.parameters()).device
    tensor = image_tensor(stages["normalized"]).unsqueeze(0).to(device)

    with torch.no_grad():
        if use_tta:
            probs_tensor, _ = predict_with_tta(model, tensor)
        else:
            probs_tensor = model(tensor).softmax(dim=1)
        probs_list = probs_tensor[0].cpu().tolist()

    pred_index = int(np.argmax(probs_list))
    pred_label = CLASS_NAMES[pred_index]
    gradcam = _compute_gradcam(model, tensor, resized, pred_index)

    return {
        "pred_label": pred_label,
        "pred_index": pred_index,
        "confidence": float(probs_list[pred_index]),
        "probs": dict(zip(CLASS_NAMES, probs_list)),
        "intermediates": {
            "original": stages["original"],
            "resized": resized,
            "denoised": denoised,
            "clahe": clahe,
            "canny": stages["canny"],
            "gradcam": gradcam,
        },
        "latency_ms": round((perf_counter() - start) * 1000.0, 2),
    }


def _train_stage(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.CrossEntropyLoss,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    epochs: int,
    checkpoint_path: Path,
    history: dict[str, list[float]],
    *,
    stage: int,
    best_accuracy: float,
    patience: int,
    min_delta: float,
) -> tuple[float, int, bool]:
    """Run one fine-tuning stage with checkpointing and optional early stopping."""
    best_epoch = 0
    patience_ref: float | None = None
    epochs_no_gain = 0
    stopped_early = False

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, device, optimizer, stage=stage
        )
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device, stage=stage)
        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_acc)

        if val_acc > best_accuracy:
            best_accuracy = val_acc
            best_epoch = len(history["val_accuracy"])
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), checkpoint_path)

        if scheduler is not None:
            scheduler.step()

        if patience_ref is None or val_acc >= patience_ref + min_delta:
            patience_ref = val_acc
            epochs_no_gain = 0
        else:
            epochs_no_gain += 1

        print(
            f"[Stage {stage}] Epoch {epoch}/{epochs} | "
            f"train loss {train_loss:.3f}, acc {train_acc:.3f} | "
            f"val loss {val_loss:.3f}, acc {val_acc:.4f}",
            flush=True,
        )
        if stage >= 2 and epochs_no_gain >= patience and epoch < epochs:
            print(f"Early stopping Stage {stage} at epoch {epoch}.", flush=True)
            stopped_early = True
            break

    return best_accuracy, best_epoch, stopped_early


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default=IMPROVED_CONFIG["run_name"])
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--stage1-epochs", type=int, default=IMPROVED_CONFIG["stage1_epochs"])
    parser.add_argument("--stage2-epochs", type=int, default=IMPROVED_CONFIG["stage2_epochs"])
    parser.add_argument("--batch-size", type=int, default=IMPROVED_CONFIG["batch_size"])
    parser.add_argument("--stage1-lr", type=float, default=IMPROVED_CONFIG["stage1_lr"])
    parser.add_argument("--backbone-lr", type=float, default=IMPROVED_CONFIG["backbone_lr"])
    parser.add_argument("--head-lr", type=float, default=IMPROVED_CONFIG["head_lr"])
    parser.add_argument("--label-smoothing", type=float, default=IMPROVED_CONFIG["label_smoothing"])
    parser.add_argument("--patience", type=int, default=IMPROVED_CONFIG["patience"])
    parser.add_argument("--min-delta", type=float, default=IMPROVED_CONFIG["min_delta"])
    parser.add_argument("--split", choices=("val", "test"), default="test")
    args = parser.parse_args()

    device_name = "cuda" if args.device == "auto" and torch.cuda.is_available() else (
        "cpu" if args.device == "auto" else args.device
    )
    if device_name == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available in this Python environment.")
    device = torch.device(device_name)

    seed_everything(SEED)
    rows = load_splits(MANIFEST_PATH)
    split_rows = {
        split: [row for row in rows if row["split"] == split]
        for split in ("train", "val", "test")
    }
    train_ds = WasteDataset(split_rows["train"], training=True)
    val_ds = WasteDataset(split_rows["val"])
    eval_ds = val_ds if args.split == "val" else WasteDataset(split_rows["test"])

    pinned = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, pin_memory=pinned)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, pin_memory=pinned)

    run_dir = MODELS_DIR / args.run_name
    checkpoint_path = run_dir / "best_model.pth"
    model = build_improved_resnet50(pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    version = dataset_version(MANIFEST_PATH)
    config: dict[str, Any] = {
        "backbone": "resnet50",
        "run_name": args.run_name,
        "weights": ResNet50_Weights.IMAGENET1K_V2.name,
        "improvements": ["two_stage_finetuning", "cosine_annealing_lr", "label_smoothing", "tta_4views"],
        "stage1_epochs": args.stage1_epochs,
        "stage2_epochs": args.stage2_epochs,
        "unfreeze_layer": IMPROVED_CONFIG["unfreeze_layer"],
        "batch_size": args.batch_size,
        "optimizer": "AdamW",
        "weight_decay": IMPROVED_CONFIG["weight_decay"],
        "stage1_lr": args.stage1_lr,
        "backbone_lr": args.backbone_lr,
        "head_lr": args.head_lr,
        "scheduler": {"name": "CosineAnnealingLR", "T_max": args.stage2_epochs, "eta_min": IMPROVED_CONFIG["eta_min"]},
        "label_smoothing": args.label_smoothing,
        "early_stopping": {"monitor": "val_accuracy", "patience": args.patience, "min_delta": args.min_delta},
        "augmentation": AUGMENTATION_CONFIG["names"],
        "input_size": IMAGE_SIZE,
        "normalization": {"mean": IMAGENET_MEAN.tolist(), "std": IMAGENET_STD.tolist()},
        "preprocessing": {"resize": "lanczos_padding", "sharpen": True},
        "seed": SEED,
        "device": device.type,
        "dataset_version": version,
    }
    write_json(run_dir / "config.json", config)
    write_json(run_dir / "class_names.json", CLASS_NAMES)

    history: dict[str, list[float]] = {
        "train_loss": [], "train_accuracy": [], "val_loss": [], "val_accuracy": [],
    }
    start = perf_counter()

    # Stage 1: Warm up classifier head with frozen backbone.
    opt_s1 = torch.optim.AdamW(
        model.fc.parameters(), lr=args.stage1_lr, weight_decay=IMPROVED_CONFIG["weight_decay"]
    )
    best_acc, best_epoch_s1, _ = _train_stage(
        model, train_loader, val_loader, criterion, device, opt_s1, None,
        args.stage1_epochs, checkpoint_path, history,
        stage=1, best_accuracy=-1.0, patience=args.patience, min_delta=args.min_delta,
    )

    # Stage 2: Load best Stage 1 weights, unfreeze layer4, fine-tune with CosineAnnealingLR.
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    unfreeze_stage2(model)
    opt_s2 = torch.optim.AdamW(
        [
            {"params": model.layer4.parameters(), "lr": args.backbone_lr},
            {"params": model.fc.parameters(), "lr": args.head_lr},
        ],
        weight_decay=IMPROVED_CONFIG["weight_decay"],
    )
    sched_s2 = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_s2, T_max=max(1, args.stage2_epochs), eta_min=IMPROVED_CONFIG["eta_min"]
    )
    best_acc, best_epoch_s2, stopped_early = _train_stage(
        model, train_loader, val_loader, criterion, device, opt_s2, sched_s2,
        args.stage2_epochs, checkpoint_path, history,
        stage=2, best_accuracy=best_acc, patience=args.patience, min_delta=args.min_delta,
    )

    config.update(
        training_seconds=perf_counter() - start,
        epochs_completed=len(history["val_accuracy"]),
        best_epoch=best_epoch_s2 or best_epoch_s1,
        best_val_accuracy=best_acc,
        stopped_early=stopped_early,
    )
    write_json(run_dir / "config.json", config)
    plot_two_stage_history(history, args.stage1_epochs, run_dir / "learning_curves.png")

    best_model = load_model(run_dir, device)
    metrics_no_tta = {
        "model_name": f"{args.run_name}_no_tta",
        "dataset_version": version,
        "split": args.split,
        **evaluate_improved(best_model, eval_ds, device, use_tta=False),
    }
    metrics_tta = {
        "model_name": args.run_name,
        "dataset_version": version,
        "split": args.split,
        **evaluate_improved(best_model, eval_ds, device, use_tta=True),
    }
    write_json(run_dir / "metrics.json", metrics_tta)
    save_metrics(metrics_no_tta, TABLES_DIR)
    save_metrics(metrics_tta, TABLES_DIR)


if __name__ == "__main__":
    main()
