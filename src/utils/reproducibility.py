"""Reproducibility helpers for seeding Python, NumPy, and PyTorch."""

from __future__ import annotations

import random

import numpy as np

from src.config import SEED


def seed_everything(seed: int = SEED, *, deterministic: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch (when installed) for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
