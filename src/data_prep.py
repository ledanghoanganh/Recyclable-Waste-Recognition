"""Build the notebook's balanced five-class dataset and its split manifest.

The notebook profile keeps 410 unique images per class (2,050 total): paper,
plastic, glass, metal, and organic. MD5 duplicates are resolved before
sampling. Images are validated, split 70/15/15 with seed 42, and written under
data/processed/balanced_dataset/.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import random
import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    BALANCED_DATASET_DIR,
    CLASS_NAMES,
    DEDUP_PRIORITY_CLASSES,
    FIGURES_DIR,
    IMAGE_EXTENSIONS,
    MANIFEST_PATH,
    RAW_DIR,
    SAMPLES_PER_CLASS,
    SEED,
    TRASHNET_DIR,
)

try:
    from PIL import Image, UnidentifiedImageError
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Missing Pillow. Install it with: pip install pillow") from exc

RAW_ROOT = RAW_DIR
TRASHNET_ROOT = TRASHNET_DIR
OUTPUT_ROOT = BALANCED_DATASET_DIR
MANIFEST = MANIFEST_PATH
FIGURE = FIGURES_DIR / "class_dist.png"
CLASSES = DEDUP_PRIORITY_CLASSES
EXTENSIONS = IMAGE_EXTENSIONS


def extract_trashnet_branch(archive: Path, destination: Path) -> int:
    """Extract images from one canonical TrashNet branch in a possibly duplicated ZIP."""
    branches: dict[str, list[zipfile.ZipInfo]] = {}
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            parts = PurePosixPath(info.filename.replace("\\", "/")).parts
            for i in range(len(parts) - 1):
                if tuple(part.lower() for part in parts[i:i + 2]) == (
                    "garbage classification", "garbage classification"
                ):
                    key = "/".join(part.lower() for part in parts[:i + 2])
                    branches.setdefault(key, []).append(info)
                    break
        if not branches:
            raise ValueError(f"No TrashNet branch found in {archive}")
        chosen = sorted(branches)[0]
        prefix_len = len(chosen.split("/"))
        count = 0
        for info in branches[chosen]:
            parts = PurePosixPath(info.filename.replace("\\", "/")).parts
            suffix = parts[prefix_len:]
            if len(suffix) < 2 or Path(suffix[-1]).suffix.lower() not in EXTENSIONS:
                continue
            target = destination.joinpath(*suffix)
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)
            count += 1
    return count


def md5_and_validate(path: Path) -> str:
    with Image.open(path) as image:
        image.verify()
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_unique_sources() -> tuple[dict[str, list[tuple[Path, str]]], int, int]:
    """Validate and deduplicate globally, giving stable priority to class order."""
    seen: set[str] = set()
    by_class: dict[str, list[tuple[Path, str]]] = {}
    corrupt = duplicates = 0
    for label in CLASSES:
        folder = RAW_ROOT / "O" if label == "organic" else TRASHNET_ROOT / label
        if not folder.is_dir():
            raise SystemExit(f"Source folder missing for {label}: {folder}")
        candidates = sorted(
            path for path in folder.rglob("*")
            if path.is_file() and path.suffix.lower() in EXTENSIONS
        )
        unique: list[tuple[Path, str]] = []
        for path in candidates:
            try:
                digest = md5_and_validate(path)
            except (OSError, UnidentifiedImageError, SyntaxError, ValueError):
                corrupt += 1
                continue
            if digest in seen:
                duplicates += 1
                continue
            seen.add(digest)
            unique.append((path, digest))
        by_class[label] = unique
    return by_class, corrupt, duplicates


def build_distribution(records: list[dict[str, str]]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("Missing matplotlib. Install it with: pip install matplotlib") from exc
    labels = list(CLASS_NAMES)
    splits = ["train", "val", "test"]
    counts = Counter((row["split"], row["label"]) for row in records)
    fig, ax = plt.subplots(figsize=(9, 5))
    x = list(range(len(labels)))
    bottoms = [0] * len(labels)
    for split, color in zip(splits, ("#3977b8", "#e39a36", "#5a9e63")):
        values = [counts[split, label] for label in labels]
        bars = ax.bar(x, values, bottom=bottoms, width=0.62,
                      label=split.capitalize(), color=color)
        ax.bar_label(bars, labels=[str(value) for value in values],
                     label_type="center", fontsize=9, color="white", fontweight="bold")
        bottoms = [bottom + value for bottom, value in zip(bottoms, values)]
    for pos, total in zip(x, bottoms):
        ax.annotate(str(total), (pos, total), xytext=(0, 4),
                    textcoords="offset points", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Number of images")
    ax.set_title("Balanced class distribution by split (2,050 unique images)")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=180)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Optional TrashNet ZIP to extract one branch from")
    args = parser.parse_args()
    if args.archive:
        archive = args.archive if args.archive.is_absolute() else ROOT / args.archive
        if not archive.is_file():
            parser.error(f"Archive not found: {archive}")
        extracted = extract_trashnet_branch(archive, TRASHNET_ROOT)
        print(f"Extracted {extracted} images from one TrashNet branch.")

    sources, corrupt, duplicates = load_unique_sources()
    short = {label: len(sources[label]) for label in CLASSES if len(sources[label]) < SAMPLES_PER_CLASS}
    if short:
        raise SystemExit(f"Need at least {SAMPLES_PER_CLASS} unique readable images per class; insufficient: {short}")

    rng = random.Random(SEED)
    records: list[dict[str, str]] = []
    # Build on disk as a notebook rerun would; raw sources are left untouched.
    if OUTPUT_ROOT.exists():
        shutil.rmtree(OUTPUT_ROOT)
    for label in CLASSES:
        chosen = rng.sample(sources[label], SAMPLES_PER_CLASS)
        rng.shuffle(chosen)
        partitions = (("train", chosen[:287]), ("val", chosen[287:348]), ("test", chosen[348:]))
        for split, images in partitions:
            for source, digest in images:
                name = f"{digest[:10]}_{source.name}"
                relative = Path(split) / label / name
                destination = OUTPUT_ROOT / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
                records.append({
                    "filepath": (Path("data/processed/balanced_dataset") / relative).as_posix(),
                    "label": label,
                    "split": split,
                    "source_filepath": source.relative_to(ROOT).as_posix(),
                })

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT_ROOT / "labels.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("filepath", "label", "split", "source_filepath"))
        writer.writeheader()
        writer.writerows({**row, "filepath": Path(row["filepath"]).relative_to(
            "data/processed/balanced_dataset").as_posix()} for row in records)
    with (OUTPUT_ROOT / "class_counts.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("split", "label", "image_count"))
        counts = Counter((row["split"], row["label"]) for row in records)
        writer.writerows((split, label, counts[split, label])
                         for split in ("train", "val", "test") for label in CLASSES)
    (OUTPUT_ROOT / "README.txt").write_text(
        "Balanced five-class waste image dataset\n"
        "Classes: paper, plastic, glass, metal, organic\n"
        f"Random seed: {SEED}\nImages per class: 410\nTotal unique images: 2050\n"
        "Splits: train 70%, val 15%, test 15% (287/61/62 per class).\n"
        "MD5 duplicates and unreadable images are excluded before sampling.\n",
        encoding="utf-8",
    )
    with MANIFEST.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("filepath", "label", "split"))
        writer.writeheader()
        writer.writerows({key: row[key] for key in ("filepath", "label", "split")} for row in records)

    build_distribution(records)
    print(f"Unique images written: {len(records)}; classes: 5 x 410; corrupt: {corrupt}; MD5 duplicates: {duplicates}")
    print(f"Manifest: {MANIFEST.relative_to(ROOT).as_posix()} ({len(records)} rows)")
    print(f"Dataset: {OUTPUT_ROOT.relative_to(ROOT).as_posix()}")
    print(f"Chart: {FIGURE.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
