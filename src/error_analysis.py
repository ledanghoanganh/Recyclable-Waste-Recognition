"""Export per-image validation predictions for error analysis (issue #16)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import torch
import numpy as np
from PIL import Image
from matplotlib.figure import Figure
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = ROOT / "outputs" / "models" / "resnet50"
DEFAULT_TABLES_DIR = ROOT / "outputs" / "tables" / "error_analysis"
DEFAULT_FIGURES_DIR = ROOT / "outputs" / "figures" / "error_analysis"
DEFAULT_PREDICTIONS_PATH = DEFAULT_TABLES_DIR / "val_predictions.csv"
DEFAULT_CONFUSION_MATRIX_PATH = DEFAULT_FIGURES_DIR / "val_confusion_matrix.png"
DEFAULT_GRADCAM_DIR = DEFAULT_FIGURES_DIR / "gradcam"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.train_models import (  # noqa: E402
    CLASS_NAMES,
    MANIFEST,
    load_model,
    predict_with_intermediates,
    image_tensor,
)
from src.preprocessing import preprocess_for_display  # noqa: E402


def select_examples(results: list[dict]) -> list[dict]:
    """Select five correct and seven incorrect examples deterministically."""
    ranked = sorted(results, key=lambda row: (-float(row["confidence"]), row["filepath"]))
    selected: list[dict] = []

    def take(candidates: list[dict], count: int, reason: str) -> None:
        used = {row["filepath"] for row in selected}
        for row in candidates:
            if count == 0:
                break
            if row["filepath"] not in used:
                selected.append({**row, "selection_reason": reason})
                used.add(row["filepath"])
                count -= 1

    for label in CLASS_NAMES:
        take([r for r in ranked if r["true_label"] == r["pred_label"] == label], 1,
             "Highest-confidence correct example of this class")
    wrong = [r for r in ranked if r["true_label"] != r["pred_label"]]
    for truth, predicted, count in [("glass", "plastic", 3), ("plastic", "glass", 1)]:
        take([r for r in wrong if r["true_label"] == truth and r["pred_label"] == predicted],
             count, "Priority glass/plastic confusion; ranked by confidence")
    for row in wrong:
        if len(selected) >= 12:
            break
        pair = (row["true_label"], row["pred_label"])
        if not any((r["true_label"], r["pred_label"]) == pair for r in selected):
            take([row], 1, "Highest-confidence example of another confusion pair")
    take(wrong, max(0, 12 - len(selected)), "Additional high-confidence error")
    if not 10 <= len(selected) <= 15:
        raise ValueError("Not enough representative examples to create a 10–15 image set.")
    return selected


def save_gradcam_examples(
    model: torch.nn.Module, results: list[dict], output_dir: Path,
    pair: list[str] | None = None,
) -> None:
    """Explain predicted-class logits on ResNet50's last residual block."""
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    if not hasattr(model, "layer4"):
        raise ValueError("This Grad-CAM implementation expects a ResNet backbone.")
    if pair is None:
        selected = select_examples(results)
        selection_description = "Deterministic, illustrative selection; not a random sample"
    else:
        if pair[0] == pair[1]:
            raise ValueError("Choose two different classes for confusion analysis.")
        selected = [
            {**row, "selection_reason": "All validation errors in this class pair"}
            for row in results
            if row["true_label"] != row["pred_label"]
            and {row["true_label"], row["pred_label"]} == set(pair)
        ]
        selected.sort(key=lambda row: (row["true_label"], -float(row["confidence"]), row["filepath"]))
        selection_description = f"All validation errors between {pair[0]} and {pair[1]}"
        if not selected:
            raise ValueError("No confusion errors for the selected pair.")
    output_dir.mkdir(parents=True, exist_ok=True)
    grid_rows = (len(selected) + 2) // 3
    overview = Figure(figsize=(14, 3.5 * grid_rows), layout="constrained")
    overview_axes = overview.subplots(grid_rows, 3, squeeze=False).flatten()
    for axis in overview_axes:
        axis.axis("off")
    metadata = []
    model.eval()
    with torch.enable_grad(), GradCAM(model=model, target_layers=[model.layer4[-1]]) as cam:
        for number, row in enumerate(selected, start=1):
            with Image.open(ROOT / row["filepath"]) as image:
                stages = preprocess_for_display(image)
            tensor = image_tensor(stages["normalized"]).unsqueeze(0).to(next(model.parameters()).device)
            # The trained backbone is frozen; enable input gradients for CAM hooks.
            tensor.requires_grad_(True)
            with torch.no_grad():
                probabilities = model(tensor).softmax(dim=1)[0]
            predicted_index = int(probabilities.argmax().item())
            confidence = float(probabilities[predicted_index].item())
            if CLASS_NAMES[predicted_index] != row["pred_label"] or abs(confidence - float(row["confidence"])) > 1e-4:
                raise ValueError(f"Stale predictions for {row['filepath']}; rerun inference.")
            heatmap = cam(input_tensor=tensor, targets=[ClassifierOutputTarget(predicted_index)])[0]
            if not np.isfinite(heatmap).all() or heatmap.max() <= heatmap.min():
                raise ValueError(f"Invalid or empty Grad-CAM for {row['filepath']}")
            overlay = show_cam_on_image(stages["sharpened"].astype(np.float32) / 255, heatmap, use_rgb=True)
            status = "CORRECT" if row["true_label"] == row["pred_label"] else "WRONG"
            title = f"{number:02d} {status} | true: {row['true_label']} | pred: {row['pred_label']} ({confidence:.1%})"
            figure = Figure(figsize=(11, 4), layout="constrained")
            axes = figure.subplots(1, 3)
            for axis, pixels, label in zip(axes, [stages["original"], stages["sharpened"], overlay],
                                           ["Original", "Model input (224 x 224)", f"Grad-CAM target: {row['pred_label']}"]):
                axis.imshow(pixels)
                axis.set_title(label)
                axis.axis("off")
            figure.suptitle(title)
            filename = f"{number:02d}_{row['true_label']}_to_{row['pred_label']}.png"
            figure.savefig(output_dir / filename, dpi=300)
            np.save(output_dir / filename.replace(".png", "_heatmap.npy"), heatmap)
            overview_axes[number - 1].imshow(overlay)
            overview_axes[number - 1].set_title(title.replace(" | ", "\n"), fontsize=10)
            overview_axes[number - 1].axis("off")
            metadata.append({**row, "confidence": confidence, "figure": filename,
                             "target_class": row["pred_label"], "target_layer": "layer4[-1]",
                             "heatmap_min": float(heatmap.min()), "heatmap_max": float(heatmap.max())})
            print(f"Grad-CAM {number}/{len(selected)}: {filename}", flush=True)
    overview.suptitle("ResNet50 validation: Grad-CAM for predicted class (individually normalized)")
    overview.savefig(output_dir / "overview.png", dpi=180)
    (output_dir / "examples.json").write_text(json.dumps({
        "split": "val", "selection": selection_description,
        "method": "Grad-CAM of predicted-class pre-softmax logit; layer4[-1]; overlay aligned to padded/sharpened input",
        "limitation": "Heatmaps are individually normalized; they do not establish causes or compare confidence across images.",
        "examples": metadata,
    }, indent=2) + "\n", encoding="utf-8")


def save_confusion_matrix(results: list[dict], figure_path: Path, table_path: Path) -> list[list[int]]:
    """Save counts with true labels on rows and predicted labels on columns."""
    if not results:
        raise ValueError("Cannot plot an empty prediction table.")
    for row in results:
        if row["true_label"] not in CLASS_NAMES or row["pred_label"] not in CLASS_NAMES:
            raise ValueError("Prediction table contains an unknown class.")
    matrix = confusion_matrix(
        [row["true_label"] for row in results],
        [row["pred_label"] for row in results],
        labels=list(CLASS_NAMES),
    )
    figure = Figure(figsize=(8, 7), layout="constrained")
    axes = figure.subplots()
    ConfusionMatrixDisplay(matrix, display_labels=CLASS_NAMES).plot(
        ax=axes, cmap="Blues", values_format="d", colorbar=False,
    )
    axes.set_title("Validation confusion matrix")
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(figure_path, dpi=300)
    table_path.parent.mkdir(parents=True, exist_ok=True)
    with table_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true_label / predicted_label", *CLASS_NAMES])
        for label, counts in zip(CLASS_NAMES, matrix.tolist()):
            writer.writerow([label, *counts])
    return matrix.tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_PREDICTIONS_PATH)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--figure", type=Path, default=DEFAULT_CONFUSION_MATRIX_PATH)
    parser.add_argument("--gradcam", action="store_true", help="Also generate 12 representative Grad-CAM examples")
    parser.add_argument("--gradcam-only", action="store_true", help="Generate Grad-CAM from existing prediction CSV")
    parser.add_argument("--gradcam-dir", type=Path, default=DEFAULT_GRADCAM_DIR)
    parser.add_argument("--gradcam-pair", nargs=2, choices=CLASS_NAMES,
                        help="Explain all validation errors between two classes; use with --gradcam or --gradcam-only")
    args = parser.parse_args()
    if args.gradcam_pair and not (args.gradcam or args.gradcam_only):
        parser.error("--gradcam-pair requires --gradcam or --gradcam-only")
    gradcam_dir = args.gradcam_dir
    if args.gradcam_pair:
        gradcam_dir = gradcam_dir / ("_".join(args.gradcam_pair))

    class_names = json.loads((args.model_dir / "class_names.json").read_text(encoding="utf-8"))
    if class_names != list(CLASS_NAMES):
        raise ValueError("Checkpoint class order does not match the prediction pipeline.")
    with MANIFEST.open(encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["split"] == "val"]
    if not rows:
        raise ValueError("No validation images found in splits.csv.")

    model = load_model(args.model_dir, device=args.device)
    if args.gradcam_only:
        with args.output.open(encoding="utf-8", newline="") as handle:
            results = list(csv.DictReader(handle))
        if {(r["filepath"], r["true_label"]) for r in results} != {(r["filepath"], r["label"]) for r in rows} or len(results) != len(rows):
            raise ValueError("Prediction CSV does not match the current validation manifest.")
        save_gradcam_examples(model, results, gradcam_dir, pair=args.gradcam_pair)
        return
    results = []
    with torch.inference_mode():
        for index, row in enumerate(rows, start=1):
            with Image.open(ROOT / row["filepath"]) as image:
                prediction = predict_with_intermediates(image)
            results.append({
                "filepath": row["filepath"],
                "true_label": row["label"],
                "pred_label": prediction["pred_label"],
                "confidence": prediction["confidence"],
            })
            if index % 50 == 0:
                print(f"Predicted {index}/{len(rows)} images", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["filepath", "true_label", "pred_label", "confidence"])
        writer.writeheader()
        writer.writerows(results)
    correct = sum(row["true_label"] == row["pred_label"] for row in results)
    print(f"Validation: {correct}/{len(results)} correct ({correct / len(results):.2%})")
    print(f"Saved predictions: {args.output}")
    save_confusion_matrix(results, args.figure, args.output.with_name(args.output.stem + "_confusion_matrix.csv"))
    print(f"Saved confusion matrix: {args.figure}")
    if args.gradcam:
        save_gradcam_examples(model, results, gradcam_dir, pair=args.gradcam_pair)


if __name__ == "__main__":
    main()
