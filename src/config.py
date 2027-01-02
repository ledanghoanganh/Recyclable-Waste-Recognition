"""Centralized constants and default configurations for the src/ pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

# --- Repository & directory paths ---
ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
TRASHNET_DIR = RAW_DIR / "Garbage classification" / "Garbage classification"
PROCESSED_DIR = DATA_DIR / "processed"
BALANCED_DATASET_DIR = PROCESSED_DIR / "balanced_dataset"
PREPROCESSED_DIR = PROCESSED_DIR / "preprocessed"
REAL_WORLD_DIR = DATA_DIR / "real_world_test"
MANIFEST_PATH = PROCESSED_DIR / "splits.csv"

OUTPUTS_DIR = ROOT / "outputs"
MODELS_DIR = OUTPUTS_DIR / "models"
TABLES_DIR = OUTPUTS_DIR / "tables"
FIGURES_DIR = OUTPUTS_DIR / "figures"
PREPROCESSING_FIGURES_DIR = FIGURES_DIR / "preprocessing"
ERROR_ANALYSIS_TABLES_DIR = TABLES_DIR / "error_analysis"
ERROR_ANALYSIS_FIGURES_DIR = FIGURES_DIR / "error_analysis"

# --- Dataset & class definitions ---
CLASS_NAMES: tuple[str, ...] = ("paper", "plastic", "glass", "metal", "organic")
# Prefer the class with no source surplus when identical files have conflicting labels.
DEDUP_PRIORITY_CLASSES: tuple[str, ...] = ("metal", "paper", "plastic", "glass", "organic")
IMAGE_EXTENSIONS: frozenset[str] = frozenset({
    ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff",
})
SAMPLES_PER_CLASS = 410
SPLIT_RATIOS: tuple[float, float, float] = (0.70, 0.15, 0.15)
SEED = 42

# --- Image preprocessing & ImageNet normalization ---
IMAGE_SIZE: tuple[int, int] = (224, 224)  # width, height
PAD_COLOR: tuple[int, int, int] = (0, 0, 0)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SHARPEN_PARAMS: tuple[int, int, int] = (1, 50, 3)  # radius, percent, threshold
CANNY_THRESHOLDS: tuple[int, int] = (100, 200)

AUGMENTATION_CONFIG: dict[str, Any] = {
    "rotation_degrees": 20,
    "color_jitter": {"brightness": 0.2, "contrast": 0.2, "saturation": 0.2, "hue": 0.05},
    "random_resized_crop_size": 224,
    "names": ["horizontal_flip", "rotation_20", "color_jitter", "random_resized_crop"],
}

# --- Training, baseline, and TTA configurations ---
TRAIN_CONFIG: dict[str, Any] = {
    "epochs": 10,
    "batch_size": 32,
    "lr": 0.001,
    "patience": 5,
    "min_delta": 0.005,
    "scheduler": {"name": "StepLR", "step_size": 5, "gamma": 0.5},
}

CLASSICAL_CONFIG: dict[str, Any] = {
    "hsv_bins": [8, 8, 8],
    "hog_pixels_per_cell": (16, 16),
    "hog_cells_per_block": (2, 2),
    "lbp_points": 8,
    "lbp_radius": 1,
    "lbp_bins": 10,
    "edge_grid_size": 4,
}

TTA_CONFIG: dict[str, Any] = {
    "crop_ratio": 0.9,
    "use_crop_flip": True,
    "batch_size": 30,
}

IMPROVED_CONFIG: dict[str, Any] = {
    "run_name": "resnet50_improved",
    "stage1_epochs": 5,
    "stage2_epochs": 15,
    "batch_size": 32,
    "stage1_lr": 1e-3,
    "backbone_lr": 1e-4,
    "head_lr": 3e-4,
    "weight_decay": 1e-2,
    "eta_min": 1e-6,
    "label_smoothing": 0.1,
    "patience": 5,
    "min_delta": 0.005,
    "unfreeze_layer": "layer4",
    "use_tta": True,
}
