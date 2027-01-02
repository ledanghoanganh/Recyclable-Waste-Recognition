"""Shared PyTorch Dataset, DataLoader, and tensor conversion helpers."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from src.config import CLASS_NAMES, MANIFEST_PATH, ROOT
from src.preprocessing import (
    get_train_augmentation,
    preprocess_for_display,
    preprocess_image,
)
from src.utils.io import load_splits


def image_tensor(normalized: np.ndarray) -> Tensor:
    """Convert a normalized HWC ndarray to a CHW PyTorch tensor."""
    return torch.from_numpy(normalized).permute(2, 0, 1)


class WasteDataset(Dataset[tuple[Tensor, int]]):
    """Read images and class IDs from rows parsed from splits.csv."""

    def __init__(self, rows: list[dict[str, str]], *, training: bool = False) -> None:
        self.samples = [
            (ROOT / row["filepath"], CLASS_NAMES.index(row["label"]))
            for row in rows
        ]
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


def load_split_datasets(
    manifest_path: Path = MANIFEST_PATH,
    *,
    splits: Iterable[str] = ("train", "val", "test"),
    train_split: str = "train",
) -> dict[str, WasteDataset]:
    """Load splits.csv and return a WasteDataset for each requested split."""
    rows = load_splits(manifest_path)
    requested = list(dict.fromkeys(splits))
    grouped = {
        split: [row for row in rows if row["split"] == split]
        for split in requested
    }
    missing = [split for split, items in grouped.items() if not items]
    if missing:
        raise ValueError(f"splits.csv is missing rows for: {', '.join(missing)}")
    return {
        split: WasteDataset(items, training=(split == train_split))
        for split, items in grouped.items()
    }


def create_dataloader(
    dataset: Dataset[Any],
    batch_size: int,
    device: torch.device,
    *,
    shuffle: bool = False,
) -> DataLoader:
    """Create a DataLoader with CUDA pin_memory configured automatically."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        pin_memory=(device.type == "cuda"),
    )
