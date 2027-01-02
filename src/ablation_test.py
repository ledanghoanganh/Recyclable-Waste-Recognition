"""Ablation experiments for TTA, Label Smoothing, and Stage-2 LR tuning."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import IMPROVED_CONFIG, MANIFEST_PATH, MODELS_DIR, SEED, TTA_CONFIG  # noqa: E402
from src.train_models import build_model, load_model  # noqa: E402
from src.utils.data import create_dataloader, load_split_datasets  # noqa: E402
from src.utils.reproducibility import seed_everything  # noqa: E402
from src.utils.training import resolve_device, run_epoch, set_frozen_backbone_eval  # noqa: E402
from src.utils.tta import predict_with_tta  # noqa: E402

RESNET_DIR = MODELS_DIR / "resnet50"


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ablation",
        choices=("tta", "label_smoothing", "lr"),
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
    else:
        run_lr_ablation(device, split=args.split)


if __name__ == "__main__":
    main()
