"""Train and evaluate classical ML baselines (SVM and Random Forest)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    CANNY_THRESHOLDS,
    CLASSICAL_CONFIG,
    CLASS_NAMES,
    IMAGE_SIZE,
    MANIFEST_PATH,
    SEED,
)
from src.utils.io import dataset_version, load_splits  # noqa: E402
from src.utils.metrics import compute_classification_metrics, save_metrics  # noqa: E402


def extract_features(path: str | Path) -> np.ndarray:
    """Đọc một ảnh và trả về vector đặc trưng HSV, HOG, LBP và Canny."""
    image = cv2.imread(str(ROOT / path))
    if image is None:
        raise ValueError(f"Không đọc được ảnh {path}")

    image = cv2.resize(image, IMAGE_SIZE, interpolation=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    color = cv2.calcHist(
        [hsv], [0, 1, 2], None, CLASSICAL_CONFIG["hsv_bins"], [0, 180, 0, 256, 0, 256]
    ).ravel()
    shape = hog(
        gray,
        pixels_per_cell=CLASSICAL_CONFIG["hog_pixels_per_cell"],
        cells_per_block=CLASSICAL_CONFIG["hog_cells_per_block"],
    )
    lbp_points = CLASSICAL_CONFIG["lbp_points"]
    lbp = local_binary_pattern(gray, lbp_points, CLASSICAL_CONFIG["lbp_radius"], method="uniform")
    texture = np.histogram(lbp, bins=CLASSICAL_CONFIG["lbp_bins"], range=(0, CLASSICAL_CONFIG["lbp_bins"]))[0]

    grid = CLASSICAL_CONFIG["edge_grid_size"]
    cell_h, cell_w = IMAGE_SIZE[1] // grid, IMAGE_SIZE[0] // grid
    edges = cv2.Canny(gray, *CANNY_THRESHOLDS) > 0
    edge_density = edges.reshape(grid, cell_h, grid, cell_w).mean(axis=(1, 3)).ravel()

    return np.concatenate(
        [color / color.sum(), shape, texture / texture.sum(), edge_density],
        dtype=np.float32,
    )


def fit_and_predict(
    model: Pipeline | RandomForestClassifier,
    x_train: np.ndarray,
    y_train: list[str],
    evaluation: list[dict[str, str]],
) -> tuple[list[str], float, float]:
    """Huấn luyện một mô hình và trả về dự đoán cùng thời gian train và inference."""
    start = perf_counter()
    model.fit(x_train, y_train)
    train_seconds = perf_counter() - start

    start = perf_counter()
    predictions = [
        model.predict([extract_features(row["filepath"])])[0]
        for row in evaluation
    ]
    ms_per_image = (perf_counter() - start) * 1000 / len(evaluation)
    return predictions, train_seconds, ms_per_image


def main() -> None:
    """Đọc dữ liệu, huấn luyện và đánh giá hai mô hình, rồi lưu kết quả."""
    parser = argparse.ArgumentParser(description="Train and evaluate classical baselines")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    args = parser.parse_args()

    train = load_splits(MANIFEST_PATH, split="train")
    evaluation = load_splits(MANIFEST_PATH, split=args.split)
    if not train or not evaluation:
        parser.error(f"The manifest must contain train and {args.split} rows")

    version = dataset_version(MANIFEST_PATH)
    print(f"Extracting features for {len(train)} training images...", flush=True)
    x_train = np.stack([extract_features(row["filepath"]) for row in train])
    y_train = [row["label"] for row in train]
    y_true = [row["label"] for row in evaluation]

    models = {
        "svm": make_pipeline(StandardScaler(), SVC()),
        "random_forest": RandomForestClassifier(random_state=SEED),
    }

    for name, model in models.items():
        print(f"Training {name}...", flush=True)
        predictions, train_seconds, ms_per_image = fit_and_predict(
            model, x_train, y_train, evaluation
        )
        metrics = {
            "model_name": name,
            "dataset_version": version,
            "split": args.split,
            **compute_classification_metrics(
                y_true, predictions, class_names=CLASS_NAMES, latency_ms_per_image=ms_per_image
            ),
            "train_seconds": train_seconds,
        }
        save_metrics(metrics)
        print(f"Train {train_seconds:.2f}s | Inference {ms_per_image:.2f} ms/image", flush=True)


if __name__ == "__main__":
    main()
