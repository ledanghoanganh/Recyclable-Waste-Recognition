"""Shared classification metrics and confusion matrix helpers."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from matplotlib.figure import Figure
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from src.config import CLASS_NAMES, ROOT, TABLES_DIR
from src.utils.io import write_json


def compute_classification_metrics(
    y_true: Sequence[str | int],
    y_pred: Sequence[str | int],
    *,
    class_names: Sequence[str] = CLASS_NAMES,
    latency_ms_per_image: float = 0.0,
) -> dict[str, Any]:
    """Compute standardized evaluation metrics matching interface-contract.md §3.2."""
    names = list(class_names)
    true_labels = [names[int(y)] if isinstance(y, (int, bool)) or hasattr(y, "__index__") and not isinstance(y, str) else str(y) for y in y_true]
    pred_labels = [names[int(y)] if isinstance(y, (int, bool)) or hasattr(y, "__index__") and not isinstance(y, str) else str(y) for y in y_pred]

    report = classification_report(
        true_labels, pred_labels, labels=names, output_dict=True, zero_division=0,
    )
    fps = 1000.0 / latency_ms_per_image if latency_ms_per_image > 0 else 0.0
    metrics: dict[str, Any] = {
        "n_samples": len(true_labels),
        "accuracy": accuracy_score(true_labels, pred_labels),
        "per_class": {
            label: {
                "precision": report[label]["precision"],
                "recall": report[label]["recall"],
                "f1": report[label]["f1-score"],
                "support": int(report[label]["support"]),
            }
            for label in names
        },
        "confusion_matrix": confusion_matrix(true_labels, pred_labels, labels=names).tolist(),
        "latency_ms_per_image": latency_ms_per_image,
        "fps": fps,
    }
    for average in ("macro", "weighted"):
        scores = report[f"{average} avg"]
        metrics[f"precision_{average}"] = scores["precision"]
        metrics[f"recall_{average}"] = scores["recall"]
        metrics[f"f1_{average}"] = scores["f1-score"]
    return metrics


def save_metrics(
    metrics: dict[str, Any],
    tables_dir: Path = TABLES_DIR,
    *,
    root: Path = ROOT,
) -> Path:
    """Save metrics JSON under outputs/tables/ (or outputs/tables/val/ for val split)."""
    name = metrics["model_name"]
    output_dir = tables_dir / "val" if metrics.get("split") == "val" else tables_dir
    output_path = output_dir / f"{name}_metrics.json"
    write_json(output_path, metrics)
    print(f"{name} | Accuracy {metrics['accuracy']:.3f} | Macro F1 {metrics['f1_macro']:.3f}")
    print(f"Saved {output_path.relative_to(root)}", flush=True)
    return output_path


def save_confusion_matrix(
    results: list[dict[str, Any]],
    figure_path: Path,
    table_path: Path,
    *,
    class_names: Sequence[str] = CLASS_NAMES,
    title: str = "Validation confusion matrix",
) -> list[list[int]]:
    """Save confusion matrix figure (300 DPI) and CSV counts."""
    if not results:
        raise ValueError("Cannot plot an empty prediction table.")
    names = list(class_names)
    for row in results:
        if row["true_label"] not in names or row["pred_label"] not in names:
            raise ValueError("Prediction table contains an unknown class.")

    matrix = confusion_matrix(
        [row["true_label"] for row in results],
        [row["pred_label"] for row in results],
        labels=names,
    )
    figure = Figure(figsize=(8, 7), layout="constrained")
    axes = figure.subplots()
    ConfusionMatrixDisplay(matrix, display_labels=names).plot(
        ax=axes, cmap="Blues", values_format="d", colorbar=False,
    )
    axes.set_title(title)
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(figure_path, dpi=300)

    table_path.parent.mkdir(parents=True, exist_ok=True)
    with table_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true_label / predicted_label", *names])
        for label, counts in zip(names, matrix.tolist()):
            writer.writerow([label, *counts])
    return matrix.tolist()
