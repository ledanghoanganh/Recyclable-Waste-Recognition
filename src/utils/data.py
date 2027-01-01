"""Shared PyTorch Dataset and tensor conversion helpers."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from src.config import CLASS_NAMES, ROOT
from src.preprocessing import (
    get_train_augmentation,
    preprocess_for_display,
    preprocess_image,
)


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
