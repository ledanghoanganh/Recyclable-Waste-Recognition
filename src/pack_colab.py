"""Package training scripts, config, utils, and train/val split for Colab."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import BALANCED_DATASET_DIR, MANIFEST_PATH  # noqa: E402
from src.utils.io import load_splits  # noqa: E402

CODE_FILES: tuple[Path, ...] = (
    Path("src/__init__.py"),
    Path("src/config.py"),
    Path("src/preprocessing.py"),
    Path("src/train_models.py"),
)


def pack_dataset(filename: str) -> None:
    """Create a ZIP archive containing source modules, splits.csv, and train/val images."""
    rows = load_splits(MANIFEST_PATH)
    images = [Path(row["filepath"]) for row in rows if row["split"] in ("train", "val")]
    dataset_root = BALANCED_DATASET_DIR.resolve()
    utils_files = sorted(Path("src/utils").glob("*.py"))

    with ZipFile(filename, "w") as archive:
        for path in (MANIFEST_PATH.relative_to(ROOT), *CODE_FILES, *utils_files):
            archive.write(ROOT / path, arcname=path.as_posix())
        for image in images:
            resolved = (ROOT / image).resolve()
            if not resolved.is_relative_to(dataset_root) or ".." in image.parts:
                raise ValueError(image)
            archive.write(resolved, arcname=image.as_posix())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=("mobilenetv2", "resnet50"),
        default="resnet50",
        help="Model archive name to generate (<model>.zip).",
    )
    args = parser.parse_args()
    pack_dataset(f"{args.model}.zip")


if __name__ == "__main__":
    main()
