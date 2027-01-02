"""Ablation experiments for TTA, Label Smoothing, Stage-2 LR, and CBAM."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import Tensor, nn
from torch.utils.data import DataLoader
from torchvision.models import ResNet50_Weights, resnet50

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    CLASS_NAMES,
    IMPROVED_CONFIG,
    MANIFEST_PATH,
    MODELS_DIR,
    SEED,
    TABLES_DIR,
    TTA_CONFIG,
)
from src.train_models import build_model, load_model  # noqa: E402
from src.utils.data import create_dataloader, load_split_datasets  # noqa: E402
from src.utils.io import dataset_version, write_json  # noqa: E402
from src.utils.metrics import save_metrics  # noqa: E402
from src.utils.reproducibility import seed_everything  # noqa: E402
from src.utils.training import (  # noqa: E402
    evaluate_model,
    load_checkpoint_state,
    plot_learning_curves,
    resolve_device,
    run_epoch,
    set_frozen_backbone_eval,
)
from src.utils.tta import predict_with_tta  # noqa: E402

RESNET_DIR = MODELS_DIR / "resnet50"


class ChannelAttention(nn.Module):
    """CBAM channel attention using shared MLP over avg and max pooled features."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(1, channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: Tensor) -> Tensor:
        attn = self.mlp(self.avg_pool(x)) + self.mlp(self.max_pool(x))
        return self.sigmoid(attn)


class SpatialAttention(nn.Module):
    """CBAM spatial attention over channel-wise average and max projections."""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: Tensor) -> Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat((avg_out, max_out), dim=1)))


class CBAM(nn.Module):
    """Convolutional Block Attention Module (channel -> spatial refinement)."""

    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7) -> None:
        super().__init__()
        self.ca = ChannelAttention(channels, reduction=reduction)
        self.sa = SpatialAttention(kernel_size=kernel_size)

    def forward(self, x: Tensor) -> Tensor:
        x = x * self.ca(x)
        return x * self.sa(x)


class ResNet50CBAM(nn.Module):
    """ResNet50 with a CBAM attention block attached after layer4."""

    def __init__(self, *, pretrained: bool = False) -> None:
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = resnet50(weights=weights)
        backbone.requires_grad_(False)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.cbam = CBAM(in_features)
        self.fc = nn.Linear(in_features, len(CLASS_NAMES))

    def forward(self, images: Tensor) -> Tensor:
        x = self.backbone.conv1(images)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)
        x = self.cbam(x)
        x = self.backbone.avgpool(x)
        return self.fc(torch.flatten(x, 1))


def _set_cbam_stage_mode(model: nn.Module, *, stage: int) -> None:
    """Keep frozen backbone BatchNorm layers in eval mode during CBAM fine-tuning."""
    assert isinstance(model, ResNet50CBAM)
    model.backbone.eval()
    if stage >= 2:
        model.backbone.layer4.train()
    model.cbam.train()
    model.fc.train()


def evaluate_baseline_vs_tta(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
) -> None:
    """Evaluate baseline vs TTA on the same DataLoader for ablation reporting."""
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


def run_label_smoothing_ablation(
    device: torch.device,
    smoothing_values: tuple[float, ...] = (0.0, 0.1),
    *,
    epochs: int = 5,
    batch_size: int = IMPROVED_CONFIG["batch_size"],
    lr: float = IMPROVED_CONFIG["stage1_lr"],
    split: str = "val",
) -> None:
    """Compare frozen-head ResNet50 training across label smoothing values."""
    datasets = load_split_datasets(MANIFEST_PATH, splits=("train", split))
    train_loader = create_dataloader(datasets["train"], batch_size, device, shuffle=True)
    eval_loader = create_dataloader(datasets[split], batch_size, device)

    for smoothing in smoothing_values:
        seed_everything(SEED)
        model = build_model("resnet50", pretrained=True).to(device)
        criterion = nn.CrossEntropyLoss(label_smoothing=smoothing)
        optimizer = torch.optim.AdamW(
            model.fc.parameters(), lr=lr, weight_decay=IMPROVED_CONFIG["weight_decay"]
        )
        best_acc = 0.0
        for _ in range(epochs):
            run_epoch(
                model, train_loader, criterion, device, optimizer,
                mode_fn=set_frozen_backbone_eval,
            )
            _, val_acc = run_epoch(model, eval_loader, criterion, device)
            best_acc = max(best_acc, val_acc)
        print(f"Label Smoothing={smoothing:.2f} | Best {split} acc: {best_acc * 100:.2f}%")


def run_lr_ablation(
    device: torch.device,
    backbone_lrs: tuple[float, ...] = (5e-5, 1e-4, 3e-4),
    *,
    stage1_epochs: int = 3,
    stage2_epochs: int = 5,
    batch_size: int = IMPROVED_CONFIG["batch_size"],
    split: str = "val",
) -> None:
    """Compare Stage-2 layer4 learning rates on a short two-stage fine-tuning schedule."""
    datasets = load_split_datasets(MANIFEST_PATH, splits=("train", split))
    train_loader = create_dataloader(datasets["train"], batch_size, device, shuffle=True)
    eval_loader = create_dataloader(datasets[split], batch_size, device)

    for backbone_lr in backbone_lrs:
        seed_everything(SEED)
        model = build_model("resnet50", pretrained=True).to(device)
        criterion = nn.CrossEntropyLoss(label_smoothing=IMPROVED_CONFIG["label_smoothing"])
        opt_s1 = torch.optim.AdamW(
            model.fc.parameters(),
            lr=IMPROVED_CONFIG["stage1_lr"],
            weight_decay=IMPROVED_CONFIG["weight_decay"],
        )
        for _ in range(stage1_epochs):
            run_epoch(
                model, train_loader, criterion, device, opt_s1,
                mode_fn=set_frozen_backbone_eval,
            )

        for param in model.layer4.parameters():
            param.requires_grad = True
        opt_s2 = torch.optim.AdamW(
            [
                {"params": model.layer4.parameters(), "lr": backbone_lr},
                {"params": model.fc.parameters(), "lr": IMPROVED_CONFIG["head_lr"]},
            ],
            weight_decay=IMPROVED_CONFIG["weight_decay"],
        )
        best_acc = 0.0
        for _ in range(stage2_epochs):
            run_epoch(
                model, train_loader, criterion, device, opt_s2,
                mode_fn=lambda m: set_frozen_backbone_eval(m, unfreeze_layer4=True),
            )
            _, val_acc = run_epoch(model, eval_loader, criterion, device)
            best_acc = max(best_acc, val_acc)
        print(f"Stage-2 backbone_lr={backbone_lr:.0e} | Best {split} acc: {best_acc * 100:.2f}%")


def run_cbam_ablation(
    device: torch.device,
    *,
    run_name: str = "resnet50_cbam",
    split: str = "test",
) -> None:
    """Train and evaluate ResNet50 + CBAM (after layer4) with Two-Stage + Label Smoothing."""
    seed_everything(SEED)
    datasets = load_split_datasets(MANIFEST_PATH, splits=("train", "val", split))
    batch_size = IMPROVED_CONFIG["batch_size"]
    train_loader = create_dataloader(datasets["train"], batch_size, device, shuffle=True)
    val_loader = create_dataloader(datasets["val"], batch_size, device)

    run_dir = MODELS_DIR / run_name
    checkpoint_path = run_dir / "best_model.pth"
    model = ResNet50CBAM(pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=IMPROVED_CONFIG["label_smoothing"])

    stage1_epochs = IMPROVED_CONFIG["stage1_epochs"]
    stage2_epochs = IMPROVED_CONFIG["stage2_epochs"]
    patience = IMPROVED_CONFIG["patience"]
    min_delta = IMPROVED_CONFIG["min_delta"]
    weight_decay = IMPROVED_CONFIG["weight_decay"]

    history: dict[str, list[float]] = {
        "train_loss": [], "train_accuracy": [], "val_loss": [], "val_accuracy": [],
    }
    best_acc = -1.0
    start = perf_counter()

    # Stage 1: Warm up CBAM + fc with frozen backbone.
    opt_s1 = torch.optim.AdamW(
        [*model.cbam.parameters(), *model.fc.parameters()],
        lr=IMPROVED_CONFIG["stage1_lr"],
        weight_decay=weight_decay,
    )
    for epoch in range(1, stage1_epochs + 1):
        tr_loss, tr_acc = run_epoch(
            model, train_loader, criterion, device, opt_s1,
            mode_fn=lambda m: _set_cbam_stage_mode(m, stage=1),
        )
        va_loss, va_acc = run_epoch(model, val_loader, criterion, device)
        history["train_loss"].append(tr_loss)
        history["train_accuracy"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_accuracy"].append(va_acc)
        if va_acc > best_acc:
            best_acc = va_acc
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), checkpoint_path)
        print(
            f"[CBAM Stage 1] Epoch {epoch}/{stage1_epochs} | "
            f"train loss {tr_loss:.3f}, acc {tr_acc:.3f} | val loss {va_loss:.3f}, acc {va_acc:.4f}",
            flush=True,
        )

    # Stage 2: Load best Stage 1 weights, unfreeze layer4, fine-tune with CosineAnnealingLR.
    model.load_state_dict(load_checkpoint_state(checkpoint_path, device))
    for param in model.backbone.layer4.parameters():
        param.requires_grad = True
    opt_s2 = torch.optim.AdamW(
        [
            {"params": model.backbone.layer4.parameters(), "lr": IMPROVED_CONFIG["backbone_lr"]},
            {"params": [*model.cbam.parameters(), *model.fc.parameters()], "lr": IMPROVED_CONFIG["head_lr"]},
        ],
        weight_decay=weight_decay,
    )
    sched_s2 = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_s2, T_max=max(1, stage2_epochs), eta_min=IMPROVED_CONFIG["eta_min"]
    )

    patience_ref: float | None = None
    epochs_no_gain = 0
    for epoch in range(1, stage2_epochs + 1):
        tr_loss, tr_acc = run_epoch(
            model, train_loader, criterion, device, opt_s2,
            mode_fn=lambda m: _set_cbam_stage_mode(m, stage=2),
        )
        va_loss, va_acc = run_epoch(model, val_loader, criterion, device)
        history["train_loss"].append(tr_loss)
        history["train_accuracy"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_accuracy"].append(va_acc)
        if va_acc > best_acc:
            best_acc = va_acc
            torch.save(model.state_dict(), checkpoint_path)
        sched_s2.step()
        if patience_ref is None or va_acc >= patience_ref + min_delta:
            patience_ref = va_acc
            epochs_no_gain = 0
        else:
            epochs_no_gain += 1
        print(
            f"[CBAM Stage 2] Epoch {epoch}/{stage2_epochs} | "
            f"train loss {tr_loss:.3f}, acc {tr_acc:.3f} | val loss {va_loss:.3f}, acc {va_acc:.4f}",
            flush=True,
        )
        if epochs_no_gain >= patience and epoch < stage2_epochs:
            print(f"Early stopping CBAM Stage 2 at epoch {epoch}.", flush=True)
            break

    version = dataset_version(MANIFEST_PATH)
    config: dict[str, Any] = {
        "backbone": "resnet50_cbam",
        "run_name": run_name,
        "weights": ResNet50_Weights.IMAGENET1K_V2.name,
        "improvements": [
            "cbam_after_layer4", "two_stage_finetuning", "cosine_annealing_lr", "label_smoothing", "tta_4views",
        ],
        "stage1_epochs": stage1_epochs,
        "stage2_epochs": stage2_epochs,
        "label_smoothing": IMPROVED_CONFIG["label_smoothing"],
        "best_val_accuracy": best_acc,
        "training_seconds": perf_counter() - start,
        "seed": SEED,
        "device": device.type,
        "dataset_version": version,
    }
    write_json(run_dir / "config.json", config)
    write_json(run_dir / "class_names.json", CLASS_NAMES)
    plot_learning_curves(history, run_dir / "learning_curves.png", stage_split_epoch=stage1_epochs)

    best_model = ResNet50CBAM(pretrained=False).to(device)
    best_model.load_state_dict(load_checkpoint_state(checkpoint_path, device))
    best_model.eval()
    eval_ds = datasets[split]

    metrics_no_tta = {
        "model_name": f"{run_name}_no_tta",
        "dataset_version": version,
        "split": split,
        **evaluate_model(best_model, eval_ds, device, use_tta=False),
    }
    metrics_tta = {
        "model_name": run_name,
        "dataset_version": version,
        "split": split,
        **evaluate_model(best_model, eval_ds, device, use_tta=True),
    }
    write_json(run_dir / "metrics.json", metrics_tta)
    save_metrics(metrics_no_tta, TABLES_DIR)
    save_metrics(metrics_tta, TABLES_DIR)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ablation",
        choices=("tta", "label_smoothing", "lr", "cbam"),
        default="tta",
        help="Which ablation experiment to run (default: tta).",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    args = parser.parse_args()

    seed_everything(SEED)
    device = resolve_device(args.device)

    if args.ablation == "tta":
        model = load_model(RESNET_DIR, device)
        datasets = load_split_datasets(MANIFEST_PATH, splits=(args.split,))
        loader = create_dataloader(datasets[args.split], TTA_CONFIG["batch_size"], device)
        evaluate_baseline_vs_tta(model, loader, device)
    elif args.ablation == "label_smoothing":
        run_label_smoothing_ablation(device, split=args.split)
    elif args.ablation == "lr":
        run_lr_ablation(device, split=args.split)
    else:
        run_cbam_ablation(device, split=args.split)


if __name__ == "__main__":
    main()
