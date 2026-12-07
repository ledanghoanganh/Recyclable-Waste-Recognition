"""Prepare a clean, reproducible train/validation/test manifest.

By default this uses the six TrashNet classes (PA2). Pass ``--include-organic``
to add the local Waste Classification ``O`` images (PA1). Images stay in
``data/raw``; ``data/processed/splits.csv`` contains paths relative to the repo.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import random
import sys
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

try:
    from PIL import Image, UnidentifiedImageError
except ImportError as exc:  # pragma: no cover - environment-specific message
    raise SystemExit("Missing Pillow. Install it with: pip install pillow") from exc


ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = ROOT / "data" / "raw"
TRASHNET_ROOT = RAW_ROOT / "Garbage classification" / "Garbage classification"
CLASSES = ("paper", "glass", "plastic", "metal", "cardboard", "trash")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SPLITS = (("train", 0.70), ("val", 0.15), ("test", 0.15))


def extract_trashnet_branch(archive: Path, destination: Path) -> int:
    """Extract image files from one canonical TrashNet branch only."""
    wanted = "garbage classification/garbage classification/"
    extracted = 0
    with zipfile.ZipFile(archive) as zf:
        # Identify the branch from path components, then take image descendants
        # from its first copy.
        branches: dict[str, list[zipfile.ZipInfo]] = {}
        for info in zf.infolist():
            if info.is_dir():
                continue
            parts = PurePosixPath(info.filename.replace("\\", "/")).parts
            for i in range(len(parts) - 1):
                if (parts[i].lower(), parts[i + 1].lower()) == (
                    "garbage classification", "garbage classification"
                ):
                    key = "/".join(p.lower() for p in parts[: i + 2])
                    branches.setdefault(key, []).append(info)
                    break
        if not branches:
            raise ValueError(f"No 'Garbage classification/Garbage classification' branch in {archive}")
        # Several case-only duplicate roots are possible. Choose one branch,
        # then write its contents into the canonical directory exactly once.
        chosen = sorted(branches)[0]
        branch_parts = chosen.split("/")
        chosen_infos = branches[chosen]
        for info in chosen_infos:
            raw_parts = PurePosixPath(info.filename.replace("\\", "/")).parts
            suffix = raw_parts[len(branch_parts):]
            if len(suffix) < 2 or Path(suffix[-1]).suffix.lower() not in EXTENSIONS:
                continue
            target = destination.joinpath(*suffix)
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as source, target.open("wb") as output:
                output.write(source.read())
            extracted += 1
    return extracted


def image_digest(path: Path) -> str:
    """Return the MD5 of a readable image; raise for damaged/unsupported data."""
    with Image.open(path) as image:
        image.verify()
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stratified_assignments(items: list[tuple[str, Path]], seed: int) -> list[tuple[str, str, Path]]:
    """Split within each class, with deterministic integer rounding."""
    grouped: dict[str, list[Path]] = {}
    for label, path in items:
        grouped.setdefault(label, []).append(path)
    rng = random.Random(seed)
    records: list[tuple[str, str, Path]] = []
    for label in sorted(grouped):
        paths = sorted(grouped[label])
        rng.shuffle(paths)
        n_train = round(len(paths) * SPLITS[0][1])
        n_val = round(len(paths) * SPLITS[1][1])
        boundaries = (n_train, n_train + n_val)
        records.extend(("train", label, path) for path in paths[: boundaries[0]])
        records.extend(("val", label, path) for path in paths[boundaries[0]: boundaries[1]])
        records.extend(("test", label, path) for path in paths[boundaries[1]:])
    rng.shuffle(records)
    return records


def save_distribution(records: list[tuple[str, str, Path]], output: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("Missing matplotlib. Install it with: pip install matplotlib") from exc

    labels = sorted({label for _, label, _ in records})
    counts = {split: Counter(label for row_split, label, _ in records if row_split == split)
              for split, _ in SPLITS}
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.25), 5))
    x = list(range(len(labels)))
    width = 0.24
    palette = ("#3977b8", "#e39a36", "#5a9e63")
    for index, ((split, _), color) in enumerate(zip(SPLITS, palette)):
        values = [counts[split][label] for label in labels]
        bars = ax.bar([pos + (index - 1) * width for pos in x], values,
                      width=width, label=split.capitalize(), color=color)
        ax.bar_label(bars, padding=2, fontsize=8)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Number of images")
    ax.set_title("Class distribution by split")
    ax.legend(frameon=False, ncol=3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Optional TrashNet zip to extract one canonical branch from")
    parser.add_argument("--include-organic", action="store_true", help="Add images in data/raw/O (PA1)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.archive:
        archive = args.archive if args.archive.is_absolute() else ROOT / args.archive
        if not archive.is_file():
            parser.error(f"Archive not found: {archive}")
        count = extract_trashnet_branch(archive, TRASHNET_ROOT)
        print(f"Extracted {count} images from one TrashNet branch.")

    source_classes = list(CLASSES)
    if args.include_organic:
        source_classes.append("organic")
    sources: dict[str, list[Path]] = {}
    for label in source_classes:
        folder = RAW_ROOT / "O" if label == "organic" else TRASHNET_ROOT / label
        if not folder.is_dir():
            raise SystemExit(f"Source folder missing for {label}: {folder}")
        sources[label] = sorted(
            path for path in folder.rglob("*")
            if path.is_file() and path.suffix.lower() in EXTENSIONS
        )
        if not sources[label]:
            raise SystemExit(f"No supported images found for {label}: {folder}")

    seen: dict[str, Path] = {}
    usable: list[tuple[str, Path]] = []
    corrupt = duplicates = 0
    for label in source_classes:
        for path in sources[label]:
            try:
                digest = image_digest(path)
            except (OSError, UnidentifiedImageError, SyntaxError, ValueError):
                corrupt += 1
                continue
            if digest in seen:
                duplicates += 1
                continue
            seen[digest] = path
            usable.append((label, path))

    counts = Counter(label for label, _ in usable)
    records = stratified_assignments(usable, args.seed)
    processed = ROOT / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    manifest = processed / "splits.csv"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("filepath", "label", "split"))
        for split, label, path in records:
            writer.writerow((path.relative_to(ROOT).as_posix(), label, split))

    figure = ROOT / "outputs" / "figures" / "class_dist.png"
    save_distribution(records, figure)

    print(f"Dataset mode: {'PA1 (TrashNet + organic)' if args.include_organic else 'PA2 (TrashNet)'}")
    print(f"Total usable unique images: {len(records)}; corrupt: {corrupt}; duplicate MD5: {duplicates}")
    print("Class counts:", ", ".join(f"{name}={counts[name]}" for name in source_classes))
    print(f"Manifest: {manifest.relative_to(ROOT).as_posix()} ({len(records)} rows)")
    print(f"Distribution chart: {figure.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
