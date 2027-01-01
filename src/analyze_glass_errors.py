"""Reproduce the glass validation checks in W2.4 with python -m src.analyze_glass_errors."""

import csv
import sys
from pathlib import Path

import torch
from matplotlib.figure import Figure
from PIL import Image, ImageEnhance

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import CLASS_NAMES, MANIFEST_PATH  # noqa: E402
from src.error_analysis import (  # noqa: E402
    DEFAULT_FIGURES_DIR,
    DEFAULT_MODEL_DIR,
    DEFAULT_PREDICTIONS_PATH,
    DEFAULT_TABLES_DIR,
)
from src.preprocessing import preprocess_image  # noqa: E402
from src.train_models import load_model  # noqa: E402
from src.utils.data import image_tensor  # noqa: E402
from src.utils.io import load_splits  # noqa: E402

OUTPUT = DEFAULT_TABLES_DIR / "glass_validation_checks.csv"
FIGURE = DEFAULT_FIGURES_DIR / "glass350_rotation.png"
# Rectangles on the original 512 x 384 images, manually checked to avoid the object.
# Only these seven images have annotated background. Coordinates are (left, top, right, bottom).
BACKGROUND = {
    "glass402": (0, 0, 110, 320),
    "glass350": (0, 0, 160, 384),
    "glass254": (0, 0, 512, 170),
    "glass65": (350, 0, 512, 120),
    "glass99": (0, 0, 100, 384),
    "glass110": (0, 0, 85, 384),
    "glass91": (0, 0, 190, 384),
}


def variants(image: Image.Image, name: str) -> dict[str, Image.Image]:
    brightness = ImageEnhance.Brightness(image)
    views = {
        "original": image,
        "brightness_80": brightness.enhance(0.8),
        "brightness_120": brightness.enhance(1.2),
        "rotate_180": image.transpose(Image.Transpose.ROTATE_180),
    }
    if name in BACKGROUND:
        if image.size != (512, 384):
            raise ValueError(f"Check the background coordinates for {name}")
        box = BACKGROUND[name]
        modified = image.copy()
        modified.paste(ImageEnhance.Brightness(image.crop(box)).enhance(0.8), box)
        views["background_80"] = modified
    return views


def plot_rotation(results: list[dict]) -> None:
    """Compare the same validation photo (#07) in two orientations."""
    rows = {r["variant"]: r for r in results if r["filepath"].endswith("_glass350.jpg")}
    with Image.open(ROOT / rows["original"]["filepath"]) as image:
        views = variants(image.convert("RGB"), "glass350")
    figure = Figure(figsize=(9, 6.1), layout="constrained")
    axes = figure.subplots(2, 2, gridspec_kw={"height_ratios": [2.2, 1]})
    figure.suptitle("Ảnh #07  ·  Nhãn thật là thủy tinh", fontsize=16, weight="bold")
    for col, (key, title) in enumerate([("original", "Ảnh gốc"), ("rotate_180", "Xoay 180°")]):
        axes[0, col].imshow(views[key])
        axes[0, col].axis("off")
        axes[0, col].set_title(title, fontsize=13)
        axis = axes[1, col]
        scores = [100 * rows[key][label] for label in ("glass", "plastic", "metal", "paper", "organic")]
        bars = axis.barh(["Thủy tinh", "Nhựa", "Kim loại", "Giấy", "Hữu cơ"], scores,
                         color=["#087964", "#b34b13", "#637389", "#637389", "#637389"])
        axis.bar_label(bars, labels=[f"{s:.2f}%".replace(".", ",") for s in scores], padding=4)
        axis.set_xlim(0, 100)
        axis.invert_yaxis()
        axis.set_xticks([])
        axis.tick_params(length=0)
        axis.spines[:].set_visible(False)
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE, dpi=300)


@torch.inference_mode()
def main() -> None:
    paths = [
        r["filepath"] for r in load_splits(MANIFEST_PATH, split="val")
        if r["label"] == "glass"
    ]
    with DEFAULT_PREDICTIONS_PATH.open(encoding="utf-8-sig", newline="") as handle:
        reference = {r["filepath"]: r for r in csv.DictReader(handle) if r["true_label"] == "glass"}
    if not paths or set(paths) != set(reference):
        raise ValueError("Validation manifest and glass predictions differ")

    model = load_model(DEFAULT_MODEL_DIR)
    results = []
    for path in paths:
        name = Path(path).stem.split("_")[-1]
        with Image.open(ROOT / path) as image:
            views = variants(image.convert("RGB"), name)
        batch = torch.stack([image_tensor(preprocess_image(view)) for view in views.values()])
        for variant, scores in zip(views, model(batch).softmax(dim=1)):
            prediction = CLASS_NAMES[scores.argmax().item()]
            if variant == "original":
                saved = reference[path]
                if prediction != saved["pred_label"] or abs(scores.max().item() - float(saved["confidence"])) > 1e-4:
                    raise ValueError(f"Original prediction differs from CSV for {path}")
            results.append({"filepath": path, "variant": variant, "prediction": prediction,
                            **dict(zip(CLASS_NAMES, scores.tolist()))})

    with OUTPUT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    plot_rotation(results)
    print(f"Checked {len(paths)} original predictions. Saved {len(results)} rows to {OUTPUT}")


if __name__ == "__main__":
    main()
