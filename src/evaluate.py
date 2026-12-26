"""Evaluate a trained checkpoint and recreate its learning curves from train.log."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from numbers import Integral
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


CLASS_NAMES = ("paper", "plastic", "glass", "metal", "organic")
NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
EPOCH_LINE = re.compile(
    rf"\bEpoch\s+(\d+)(?:/\d+)?\s*\|\s*train loss\s+({NUMBER}),\s*acc\s+({NUMBER}%?)"
    rf"\s*\|\s*val loss\s+({NUMBER}),\s*acc\s+({NUMBER}%?)",
    re.IGNORECASE,
)


def evaluate_predictions(y_true, y_pred, y_prob=None, inference_times_ms=None, class_names=None) -> dict:
    """Compute section 3.2 metrics from names or zero-based class IDs.

    Optional probabilities use one column per class in the supplied order. Timings
    can contain individual latencies or one precomputed mean, in milliseconds.
    Attach model name, dataset version and split at the call site.
    """
    names = tuple(CLASS_NAMES if class_names is None else class_names)
    if not names or len(set(names)) != len(names):
        raise ValueError("class_names must contain distinct class names")
    indices = {name: index for index, name in enumerate(names)}

    def encode(labels):
        encoded = []
        for label in labels:
            index = int(label) if isinstance(label, Integral) else indices.get(label, -1)
            if not 0 <= index < len(names):
                raise ValueError(f"Unknown class label: {label!r}")
            encoded.append(index)
        return encoded

    truth, predictions = encode(y_true), encode(y_pred)
    if not truth or len(truth) != len(predictions):
        raise ValueError("y_true and y_pred must have the same positive length")
    if y_prob is not None and np.shape(y_prob) != (len(truth), len(names)):
        raise ValueError("y_prob must have one row per sample and one column per class")

    latency = 0.0
    if inference_times_ms is not None:
        times = np.atleast_1d(np.asarray(inference_times_ms, dtype=float))
        if times.ndim != 1 or not np.isfinite(times).all() or (times < 0).any():
            raise ValueError("Inference times must be finite, non-negative milliseconds")
        if times.size:
            latency = float(times.mean())

    labels = list(range(len(names)))
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predictions, labels=labels, zero_division=0,
    )
    metrics = {
        "n_samples": len(truth),
        "accuracy": float(accuracy_score(truth, predictions)),
        "per_class": {
            name: {
                "precision": float(precision[i]), "recall": float(recall[i]),
                "f1": float(f1[i]), "support": int(support[i]),
            }
            for i, name in enumerate(names)
        },
        "confusion_matrix": confusion_matrix(truth, predictions, labels=labels).tolist(),
        "latency_ms_per_image": latency,
        "fps": 1000 / latency if latency else 0.0,
    }
    for name, scores in (("precision", precision), ("recall", recall), ("f1", f1)):
        metrics[f"{name}_macro"] = float(scores.mean())
        metrics[f"{name}_weighted"] = float(np.average(scores, weights=support))
    return metrics


def read_train_history(log_path: Path) -> tuple[list[int], dict[str, list[float]]]:
    """Extract epoch numbers, losses and accuracies from training stdout."""
    def accuracy(value: str) -> float:
        return float(value[:-1]) / 100 if value.endswith("%") else float(value)

    records = {}
    for match in EPOCH_LINE.finditer(log_path.read_text(encoding="utf-8-sig")):
        epoch, train_loss, train_acc, val_loss, val_acc = match.groups()
        records[int(epoch)] = (float(train_loss), accuracy(train_acc), float(val_loss), accuracy(val_acc))
    epochs = sorted(records)
    fields = ("train_loss", "train_accuracy", "val_loss", "val_accuracy")
    history = {name: [records[epoch][i] for epoch in epochs] for i, name in enumerate(fields)}
    return epochs, history


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Directory containing best_model.pth")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--train-log", type=Path, help="Training stdout log (default: <run-dir>/train.log)")
    args = parser.parse_args(argv)

    # Keep the shared metrics API usable by callers without PyTorch.
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import torch

    from src import train_models as train

    run_dir = args.run_dir.resolve()
    if not (run_dir / "best_model.pth").is_file():
        parser.error(f"Checkpoint not found: {run_dir / 'best_model.pth'}")
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available in this Python environment")
    device = torch.device(device_name)
    log_path = args.train_log or run_dir / "train.log"

    try:
        classes_path = run_dir / "class_names.json"
        if classes_path.is_file():
            classes = json.loads(classes_path.read_text(encoding="utf-8-sig"))
            if classes != list(CLASS_NAMES):
                raise ValueError(f"Class order in {classes_path} must be {list(CLASS_NAMES)}")
        with train.MANIFEST.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not {"filepath", "label", "split"}.issubset(reader.fieldnames or ()):
                raise ValueError("splits.csv must contain filepath, label and split")
            rows = [row for row in reader if row["split"] == args.split]
        if not rows:
            raise ValueError(f"No {args.split} images in {train.MANIFEST}")
        if any(row["label"] not in CLASS_NAMES for row in rows):
            raise ValueError(f"Unknown label in the {args.split} split of {train.MANIFEST}")

        epochs, history = ([], {})
        if args.train_log is not None or log_path.is_file():
            epochs, history = read_train_history(log_path)
            if not epochs:
                raise ValueError(f"No epoch loss/accuracy rows found in {log_path}")

        model = train.load_model(run_dir, device)
        metrics = {
            "model_name": run_dir.name,
            "dataset_version": train.dataset_version(),
            "split": args.split,
            **train.evaluate(model, train.WasteDataset(rows), device),
        }
        if epochs:
            plot_path = run_dir / "learning_curves.png"
            train.plot_history(history, plot_path, epochs=epochs)
            print(f"Learning curves: {plot_path}")
        else:
            print(f"Training log not found: {log_path}", file=sys.stderr)
        tables = train.TABLES_DIR / "val" if args.split == "val" else train.TABLES_DIR
        metrics_path = tables / f"{run_dir.name}_metrics.json"
        train.write_json(metrics_path, metrics)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))

    print(
        f"{run_dir.name} | {args.split} | {device} | {metrics['n_samples']} images"
        f" | Accuracy {metrics['accuracy']:.2%} | Macro F1 {metrics['f1_macro']:.2%}"
        f" | {metrics['latency_ms_per_image']:.2f} ms/image | {metrics['fps']:.2f} FPS"
    )
    print(f"Metrics: {metrics_path}")


if __name__ == "__main__":
    main()
