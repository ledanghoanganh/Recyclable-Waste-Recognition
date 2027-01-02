"""Train and evaluate Custom CNN, MobileNetV2 or ResNet50 on splits.csv."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import Tensor, nn
from torch.utils.data import DataLoader
from torchvision.models import (
    MobileNet_V2_Weights,
    ResNet50_Weights,
    mobilenet_v2,
    resnet50,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    AUGMENTATION_CONFIG,
    CLASS_NAMES,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MANIFEST_PATH,
    MODELS_DIR,
    SEED,
    TABLES_DIR,
    TRAIN_CONFIG,
)
from src.preprocessing import preprocess_for_display  # noqa: E402
from src.utils.data import (  # noqa: E402
    WasteDataset,
    create_dataloader,
    image_tensor,
    load_split_datasets,
)
from src.utils.io import dataset_version, read_json, write_json  # noqa: E402
from src.utils.metrics import save_metrics  # noqa: E402
from src.utils.reproducibility import seed_everything  # noqa: E402
from src.utils.training import (  # noqa: E402
    evaluate_model,
    load_checkpoint_state,
    plot_learning_curves,
    resolve_device,
    run_epoch as _shared_run_epoch,
    set_frozen_backbone_eval,
)

MANIFEST = MANIFEST_PATH
MOBILE_WEIGHTS = MobileNet_V2_Weights.IMAGENET1K_V2
RESNET_WEIGHTS = ResNet50_Weights.IMAGENET1K_V2
TRANSFER_WEIGHTS = {"mobilenetv2": MOBILE_WEIGHTS, "resnet50": RESNET_WEIGHTS}


class CustomCNN(nn.Module):
    """Ba khối tích chập và một lớp dự đoán năm nhãn."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d(output_size=(4, 4)),
        )
        self.classifier = nn.Linear(in_features=64 * 4 * 4, out_features=len(CLASS_NAMES))

    def forward(self, images: Tensor) -> Tensor:
        return self.classifier(self.features(images).flatten(1))


def build_model(name: str, *, pretrained: bool = False) -> nn.Module:
    if name == "custom_cnn":
        return CustomCNN()
    if name == "mobilenetv2":
        model = mobilenet_v2(weights=MOBILE_WEIGHTS if pretrained else None)
        model.features.requires_grad_(False)
        model.classifier[1] = nn.Linear(model.last_channel, len(CLASS_NAMES))
        return model
    if name == "resnet50":
        model = resnet50(weights=RESNET_WEIGHTS if pretrained else None)
        # Đóng băng trước khi thay fc để chỉ lớp mới (2.048 → 5) được học.
        model.requires_grad_(False)
        model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
        return model
    raise ValueError(f"Unknown backbone: {name}")


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.CrossEntropyLoss,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    """Tính loss và accuracy trong một epoch, cập nhật model khi train."""
    return _shared_run_epoch(
        model,
        loader,
        criterion,
        device,
        optimizer,
        mode_fn=set_frozen_backbone_eval,
    )


def evaluate(model: nn.Module, dataset: WasteDataset, device: torch.device) -> dict[str, Any]:
    """Đánh giá từng ảnh và tính latency gồm đọc ảnh, tiền xử lý và dự đoán."""
    return evaluate_model(model, dataset, device, use_tta=False)


def plot_history(history: dict[str, list[float]], output_path: Path) -> None:
    plot_learning_curves(history, output_path)


_inference_model: nn.Module | None = None


def load_model(run_dir: str | Path, device: str | torch.device = "cpu") -> nn.Module:
    """Đọc checkpoint và nạp mô hình để dùng cho suy luận."""
    global _inference_model
    config_path = Path(run_dir) / "config.json"
    config = read_json(config_path) if config_path.exists() else {}
    model = build_model(config.get("backbone", "custom_cnn")).to(device)
    weights = load_checkpoint_state(Path(run_dir) / "best_model.pth", device)
    model.load_state_dict(weights)
    model.eval()
    _inference_model = model
    return model


@torch.inference_mode()
def predict_with_intermediates(image: Image.Image | np.ndarray) -> dict[str, Any]:
    """Dự đoán một ảnh và trả các bước tiền xử lý cho giao diện."""
    model = _inference_model
    if model is None:
        raise RuntimeError("Call load_model() before predict_with_intermediates().")
    start = perf_counter()
    stages = preprocess_for_display(image)
    device = next(model.parameters()).device
    tensor = image_tensor(stages["normalized"]).unsqueeze(0).to(device)
    probabilities = model(tensor).softmax(dim=1)[0].tolist()
    index = int(np.argmax(probabilities))
    return {
        "pred_label": CLASS_NAMES[index],
        "pred_index": index,
        "confidence": probabilities[index],
        "probs": dict(zip(CLASS_NAMES, probabilities)),
        "intermediates": {**stages, "gradcam": None},
        "latency_ms": (perf_counter() - start) * 1000,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("custom_cnn", *TRANSFER_WEIGHTS), default="custom_cnn")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--epochs", type=int, default=TRAIN_CONFIG["epochs"])
    parser.add_argument("--batch-size", type=int, default=TRAIN_CONFIG["batch_size"])
    parser.add_argument("--lr", type=float, default=TRAIN_CONFIG["lr"])
    parser.add_argument(
        "--patience", type=int, default=TRAIN_CONFIG["patience"],
        help="Epochs to wait for a significant validation gain",
    )
    parser.add_argument(
        "--min-delta", type=float, default=TRAIN_CONFIG["min_delta"],
        help="Minimum gain in validation accuracy on the 0-1 scale",
    )
    parser.add_argument("--split", choices=("val", "test"),
                        help="Evaluation split (MobileNetV2/ResNet50: val, Custom CNN: test)")
    args = parser.parse_args()
    if args.split is None:
        args.split = "val" if args.model in TRANSFER_WEIGHTS else "test"
    if args.epochs < 1 or args.batch_size < 1 or not np.isfinite(args.lr) or args.lr <= 0:
        parser.error("epochs, batch size and learning rate must be positive")
    if args.patience < 1 or not 0 < args.min_delta <= 1:
        parser.error("patience must be positive and min-delta must be in (0, 1]")
    try:
        device = resolve_device(args.device)
    except RuntimeError as exc:
        parser.error(str(exc))
    if device.type == "cuda":
        print(f"CUDA GPU: {torch.cuda.get_device_name(device)}", flush=True)
    else:
        print("Device: CPU", flush=True)

    seed_everything(SEED)
    try:
        datasets = load_split_datasets(MANIFEST, splits=("train", "val", args.split))
    except ValueError as exc:
        parser.error(str(exc))
    train_loader = create_dataloader(datasets["train"], args.batch_size, device, shuffle=True)
    val_loader = create_dataloader(datasets["val"], args.batch_size, device)

    run_dir = MODELS_DIR / args.model
    weights = TRANSFER_WEIGHTS.get(args.model)
    transfer = weights is not None
    model = build_model(args.model, pretrained=transfer).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer_cls = torch.optim.AdamW if transfer else torch.optim.Adam
    optimizer = optimizer_cls((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    sched_cfg = TRAIN_CONFIG["scheduler"]
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=sched_cfg["step_size"], gamma=sched_cfg["gamma"],
    )
    config = {
        "backbone": args.model,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "optimizer": optimizer_cls.__name__,
        "weight_decay": optimizer.defaults["weight_decay"],
        "weights": weights.name if weights is not None else None,
        "frozen_backbone": transfer,
        "learning_rate": args.lr,
        "scheduler": sched_cfg,
        "early_stopping": {
            "monitor": "val_accuracy", "patience": args.patience, "min_delta": args.min_delta,
        },
        "augmentation": AUGMENTATION_CONFIG["names"],
        "input_size": IMAGE_SIZE,
        "normalization": {"mean": IMAGENET_MEAN.tolist(), "std": IMAGENET_STD.tolist()},
        "preprocessing": {"resize": "lanczos_padding", "sharpen": True},
        "seed": SEED,
        "device": device.type,
        "dataset_version": dataset_version(MANIFEST),
    }
    write_json(run_dir / "config.json", config)
    write_json(run_dir / "class_names.json", CLASS_NAMES)
    print(json.dumps(config, indent=2), flush=True)

    history: dict[str, list[float]] = {
        "train_loss": [], "train_accuracy": [], "val_loss": [], "val_accuracy": [],
    }
    best_accuracy = -1.0
    best_epoch = 0
    patience_reference: float | None = None
    epochs_without_gain = 0
    start = perf_counter()
    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_accuracy = run_epoch(model, val_loader, criterion, device)
        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)
        # Lưu mọi mức cải thiện, kể cả khi chưa đủ để đặt lại bộ đếm chờ.
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_epoch = epoch
            torch.save(model.state_dict(), run_dir / "best_model.pth")
        # Chỉ đặt lại bộ đếm khi mức tăng đạt min_delta so với mốc gần nhất.
        if patience_reference is None or val_accuracy >= patience_reference + args.min_delta:
            patience_reference = val_accuracy
            epochs_without_gain = 0
        else:
            epochs_without_gain += 1
        scheduler.step()
        print(
            f"Epoch {epoch}/{args.epochs} | train loss {train_loss:.3f}, acc {train_accuracy:.3f} | "
            f"val loss {val_loss:.3f}, acc {val_accuracy:.4f} | "
            f"patience {epochs_without_gain}/{args.patience}",
            flush=True,
        )
        if epochs_without_gain >= args.patience and epoch < args.epochs:
            print(f"Early stopping at epoch {epoch}. Best checkpoint: epoch {best_epoch}.", flush=True)
            break

    epochs_completed = len(history["val_accuracy"])
    config.update(
        training_seconds=perf_counter() - start,
        epochs_completed=epochs_completed,
        best_epoch=best_epoch,
        best_val_accuracy=best_accuracy,
        stopped_early=epochs_completed < args.epochs,
    )
    write_json(run_dir / "config.json", config)

    print(f"Training time: {config['training_seconds']:.1f}s | best epoch: {best_epoch}", flush=True)
    best_model = load_model(run_dir, device)
    metrics = {
        "model_name": args.model,
        "dataset_version": config["dataset_version"],
        "split": args.split,
        **evaluate(best_model, datasets[args.split], device),
    }
    write_json(run_dir / "metrics.json", metrics)
    save_metrics(metrics, TABLES_DIR)
    plot_history(history, run_dir / "learning_curves.png")
    print(f"{args.split} accuracy {metrics['accuracy']:.3f} | macro F1 {metrics['f1_macro']:.3f}")


if __name__ == "__main__":
    main()
