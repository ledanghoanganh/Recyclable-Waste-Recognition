from __future__ import annotations

import argparse
import csv
import json
import subprocess
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path("data/processed/splits.csv")
OUTPUT_TABLES_DIR = ROOT / "outputs/tables"


def extract_features(path: str | Path) -> np.ndarray:
    """Đọc một ảnh và trả về vector đặc trưng HSV, HOG, LBP và Canny."""
    image = cv2.imread(str(ROOT / path))
    if image is None:
        raise ValueError(f"Không đọc được ảnh {path}")

    image = cv2.resize(image, (224, 224), interpolation=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Histogram HSV gom màu vào 8 khoảng cho mỗi kênh H, S và V.
    color = cv2.calcHist(
        [hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256]
    ).ravel()
    # HOG mô tả hướng cạnh, còn histogram LBP mô tả kết cấu cục bộ.
    shape = hog(gray, pixels_per_cell=(16, 16), cells_per_block=(2, 2))
    lbp = local_binary_pattern(gray, 8, 1, method="uniform")
    texture = np.histogram(lbp, bins=10, range=(0, 10))[0]
    # Chia ảnh cạnh Canny thành 16 ô và lấy tỷ lệ pixel cạnh trong từng ô.
    edges = cv2.Canny(gray, 100, 200) > 0
    edge_density = edges.reshape(4, 56, 4, 56).mean(axis=(1, 3)).ravel()

    return np.concatenate(
        [color / color.sum(), shape, texture / texture.sum(), edge_density],
        dtype=np.float32,
    )


def dataset_version() -> str:
    """Trả về mã nhận diện phiên bản splits.csv dùng trong lần chạy."""
    try:
        commit = subprocess.check_output(
            ["git", "log", "-1", "--format=%H", "--", str(MANIFEST)],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if commit and subprocess.run(
            ["git", "diff", "--quiet", commit, "--", str(MANIFEST)], cwd=ROOT
        ).returncode == 0:
            return commit
    except (OSError, subprocess.CalledProcessError):
        pass
    return "sha256:" + sha256((ROOT / MANIFEST).read_bytes()).hexdigest()


def build_metrics(
    y_true: list[str],
    predictions: list[str],
    class_names: list[str],
    ms_per_image: float,
) -> dict[str, Any]:
    """So sánh nhãn thật với dự đoán và trả về metrics theo schema của nhóm."""
    # Dùng cùng thứ tự lớp cho báo cáo và ma trận nhầm lẫn.
    report = classification_report(
        y_true, predictions, labels=class_names, output_dict=True, zero_division=0
    )
    metrics = {
        "n_samples": len(y_true),
        "accuracy": accuracy_score(y_true, predictions),
        "per_class": {
            label: {
                "precision": report[label]["precision"],
                "recall": report[label]["recall"],
                "f1": report[label]["f1-score"],
                "support": int(report[label]["support"]),
            }
            for label in class_names
        },
        "confusion_matrix": confusion_matrix(y_true, predictions, labels=class_names).tolist(),
        "latency_ms_per_image": ms_per_image,
        "fps": 1000 / ms_per_image,
    }
    for average in ("macro", "weighted"):
        scores = report[f"{average} avg"]
        metrics[f"precision_{average}"] = scores["precision"]
        metrics[f"recall_{average}"] = scores["recall"]
        metrics[f"f1_{average}"] = scores["f1-score"]
    return metrics


def fit_and_predict(
    model: Pipeline | RandomForestClassifier,
    x_train: np.ndarray,
    y_train: list[str],
    evaluation: list[dict[str, str]],
) -> tuple[list[str], float, float]:
    """Huấn luyện một mô hình và trả về dự đoán cùng thời gian train và inference."""
    # Thời gian train chỉ đo bước fit trên đặc trưng đã trích trước đó.
    start = perf_counter()
    model.fit(x_train, y_train)
    train_seconds = perf_counter() - start

    # Thời gian inference gồm đọc ảnh, trích đặc trưng và dự đoán từng ảnh.
    start = perf_counter()
    predictions = []
    for row in evaluation:
        features = extract_features(row["filepath"])
        predictions.append(model.predict([features])[0])
    ms_per_image = (perf_counter() - start) * 1000 / len(evaluation)
    return predictions, train_seconds, ms_per_image


def save_results(metrics: dict[str, Any]) -> None:
    """Lưu metrics của một mô hình vào JSON và in tóm tắt ra terminal."""
    name = metrics["model_name"]
    output_dir = OUTPUT_TABLES_DIR
    # Giữ kết quả test ở đường dẫn quy định trong interface contract.
    if metrics["split"] == "val":
        output_dir /= "val"
    output_path = output_dir / f"{name}_metrics.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    print(f"{name} | Accuracy {metrics['accuracy']:.3f} | Macro F1 {metrics['f1_macro']:.3f}")
    print(
        f"Train {metrics['train_seconds']:.2f}s | "
        f"Inference {metrics['latency_ms_per_image']:.2f} ms/image"
    )
    print(f"Saved {output_path.relative_to(ROOT)}", flush=True)


def main() -> None:
    """Đọc dữ liệu, huấn luyện và đánh giá hai mô hình, rồi lưu kết quả."""
    parser = argparse.ArgumentParser(description="Train and evaluate classical baselines")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    args = parser.parse_args()

    with (ROOT / MANIFEST).open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))

    train = [row for row in rows if row["split"] == "train"]
    evaluation = [row for row in rows if row["split"] == args.split]
    if not train or not evaluation:
        parser.error(f"The manifest must contain train and {args.split} rows")

    version = dataset_version()
    print(f"Extracting features for {len(train)} training images...", flush=True)
    x_train = np.stack([extract_features(row["filepath"]) for row in train])
    y_train = [row["label"] for row in train]
    y_true = [row["label"] for row in evaluation]
    class_names = ["paper", "plastic", "glass", "metal", "organic"]

    # Pipeline học tham số chuẩn hóa của SVM từ tập train.
    models = {
        "svm": make_pipeline(StandardScaler(), SVC()),
        "random_forest": RandomForestClassifier(random_state=42),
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
            **build_metrics(y_true, predictions, class_names, ms_per_image),
            "train_seconds": train_seconds,
        }

        save_results(metrics)


if __name__ == "__main__":
    main()
