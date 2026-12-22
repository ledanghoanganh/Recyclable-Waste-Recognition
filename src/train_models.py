"""Train and evaluate Custom CNN, MobileNetV2 or ResNet50 on splits.csv."""

from __future__ import annotations

import argparse
import csv
import json
import random
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from matplotlib.figure import Figure
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import (
    MobileNet_V2_Weights, MobileNetV2, ResNet, ResNet50_Weights, mobilenet_v2, resnet50,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing import (  # noqa: E402
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    get_train_augmentation,
    preprocess_for_display,
    preprocess_image,
)

MANIFEST = ROOT / "data" / "processed" / "splits.csv"
MODELS_DIR = ROOT / "outputs" / "models"
MOBILE_WEIGHTS = MobileNet_V2_Weights.IMAGENET1K_V2
RESNET_WEIGHTS = ResNet50_Weights.IMAGENET1K_V2
TRANSFER_WEIGHTS = {"mobilenetv2": MOBILE_WEIGHTS, "resnet50": RESNET_WEIGHTS}
TABLES_DIR = ROOT / "outputs" / "tables"
CLASS_NAMES = ("paper", "plastic", "glass", "metal", "organic")
SEED = 42


def image_tensor(normalized: np.ndarray) -> Tensor:
    """Đổi ảnh HWC đã chuẩn hóa thành tensor CHW cho PyTorch."""
    return torch.from_numpy(normalized).permute(2, 0, 1)


class WasteDataset(Dataset[tuple[Tensor, int]]):
    """Đọc ảnh và nhãn từ một tập đã chia trong splits.csv."""

    def __init__(self, rows: list[dict[str, str]], *, training: bool = False) -> None:
        self.samples = [(ROOT / row["filepath"], CLASS_NAMES.index(row["label"])) for row in rows]
        self.augment = get_train_augmentation() if training else None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        path, label = self.samples[index]
        with Image.open(path) as image:
            if self.augment is not None:
                sharpened = preprocess_for_display(image)["sharpened"]
                return self.augment(Image.fromarray(sharpened)), label
            return image_tensor(preprocess_image(image)), label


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
    training = optimizer is not None
    model.train(training)
    # Tắt cập nhật thống kê BatchNorm của backbone khi chỉ học lớp phân loại.
    if training and isinstance(model, MobileNetV2):
        model.features.eval()
    if training and isinstance(model, ResNet):
        model.eval()
        model.fc.train()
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


def dataset_version() -> str:
    """Dùng commit nếu splits.csv khớp Git, dùng SHA-256 cho gói ZIP trên Colab."""
    if not (ROOT / ".git").exists():
        return "sha256:" + sha256(MANIFEST.read_bytes()).hexdigest()
    try:
        path = MANIFEST.relative_to(ROOT).as_posix()
        commit = subprocess.check_output(
            ["git", "log", "-1", "--format=%H", "--", path], cwd=ROOT, text=True
        ).strip()
        if commit and subprocess.run(
            ["git", "diff", "--quiet", commit, "--", path], cwd=ROOT
        ).returncode == 0:
            return commit
    except (OSError, subprocess.CalledProcessError):
        pass
    return "sha256:" + sha256(MANIFEST.read_bytes()).hexdigest()


@torch.inference_mode()
def evaluate(model: nn.Module, dataset: WasteDataset, device: torch.device) -> dict[str, Any]:
    """Đánh giá từng ảnh và tính latency gồm đọc ảnh, tiền xử lý và dự đoán."""
    model.eval()
    truth: list[int] = []
    predictions: list[int] = []
    start = perf_counter()
    for index in range(len(dataset)):
        image, label = dataset[index]
        predictions.append(model(image.unsqueeze(0).to(device)).argmax(dim=1).item())
        truth.append(label)
    latency = 1000 * (perf_counter() - start) / len(dataset)

    labels = list(range(len(CLASS_NAMES)))
    report = classification_report(
        truth, predictions, labels=labels, target_names=CLASS_NAMES,
        output_dict=True, zero_division=0,
    )
    metrics: dict[str, Any] = {
        "n_samples": len(dataset),
        "accuracy": accuracy_score(truth, predictions),
        "per_class": {
            label: {
                "precision": report[label]["precision"],
                "recall": report[label]["recall"],
                "f1": report[label]["f1-score"],
                "support": int(report[label]["support"]),
            }
            for label in CLASS_NAMES
        },
        "confusion_matrix": confusion_matrix(truth, predictions, labels=labels).tolist(),
        "latency_ms_per_image": latency,
        "fps": 1000 / latency,
    }
    for average in ("macro", "weighted"):
        scores = report[f"{average} avg"]
        metrics[f"precision_{average}"] = scores["precision"]
        metrics[f"recall_{average}"] = scores["recall"]
        metrics[f"f1_{average}"] = scores["f1-score"]
    return metrics


def write_json(path: Path, data: dict[str, Any] | tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def plot_history(history: dict[str, list[float]], output_path: Path) -> None:
    figure = Figure(figsize=(9, 3.5), layout="constrained")
    for axis, metric in zip(figure.subplots(1, 2), ("loss", "accuracy")):
        for split in ("train", "val"):
            values = history[f"{split}_{metric}"]
            axis.plot(range(1, len(values) + 1), values, marker="o", label=split)
        axis.set(xlabel="Epoch", ylabel=metric.capitalize())
        axis.legend()
    figure.savefig(output_path, dpi=300)


_inference_model: nn.Module | None = None


def load_model(run_dir: str | Path, device: str | torch.device = "cpu") -> nn.Module:
    """Đọc checkpoint và nạp mô hình để dùng cho suy luận."""
    global _inference_model
    config_path = Path(run_dir) / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    model = build_model(config.get("backbone", "custom_cnn")).to(device)
    weights = torch.load(Path(run_dir) / "best_model.pth", map_location=device, weights_only=True)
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
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument(
        "--patience", type=int, default=5,
        help="Epochs to wait for a significant validation gain",
    )
    parser.add_argument(
        "--min-delta", type=float, default=0.005,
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
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available in this Python environment. Install a CUDA build of PyTorch.")
    device = torch.device(device_name)
    if device.type == "cuda":
        print(f"CUDA GPU: {torch.cuda.get_device_name(device)}", flush=True)
    else:
        print("Device: CPU", flush=True)

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    with MANIFEST.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    split_rows = {
        split: [row for row in rows if row["split"] == split]
        for split in {"train", "val", args.split}
    }
    if not all(split_rows.values()):
        parser.error("splits.csv is missing rows for training, validation or the selected evaluation split")
    train = WasteDataset(split_rows["train"], training=True)
    val = WasteDataset(split_rows["val"])
    pinned = device.type == "cuda"
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, pin_memory=pinned)
    val_loader = DataLoader(val, batch_size=args.batch_size, pin_memory=pinned)

    run_dir = MODELS_DIR / args.model
    weights = TRANSFER_WEIGHTS.get(args.model)
    transfer = weights is not None
    model = build_model(args.model, pretrained=transfer).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer_cls = torch.optim.AdamW if transfer else torch.optim.Adam
    optimizer = optimizer_cls((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    config = {
        "backbone": args.model,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "optimizer": optimizer_cls.__name__,
        "weight_decay": optimizer.defaults["weight_decay"],
        "weights": weights.name if weights is not None else None,
        "frozen_backbone": transfer,
        "learning_rate": args.lr,
        "scheduler": {"name": "StepLR", "step_size": 5, "gamma": 0.5},
        "early_stopping": {
            "monitor": "val_accuracy", "patience": args.patience, "min_delta": args.min_delta,
        },
        "augmentation": ["horizontal_flip", "rotation_20", "color_jitter", "random_resized_crop"],
        "input_size": IMAGE_SIZE,
        "normalization": {"mean": IMAGENET_MEAN.tolist(), "std": IMAGENET_STD.tolist()},
        "preprocessing": {"resize": "lanczos_padding", "sharpen": True},
        "seed": SEED,
        "device": device.type,
        "dataset_version": dataset_version(),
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
    evaluation = val if args.split == "val" else WasteDataset(split_rows["test"])
    metrics = {
        "model_name": args.model,
        "dataset_version": config["dataset_version"],
        "split": args.split,
        **evaluate(best_model, evaluation, device),
    }
    write_json(run_dir / "metrics.json", metrics)
    tables = TABLES_DIR / "val" if args.split == "val" else TABLES_DIR
    write_json(tables / f"{args.model}_metrics.json", metrics)
    plot_history(history, run_dir / "learning_curves.png")
    print(f"{args.split} accuracy {metrics['accuracy']:.3f} | macro F1 {metrics['f1_macro']:.3f}")


if __name__ == "__main__":
    main()
