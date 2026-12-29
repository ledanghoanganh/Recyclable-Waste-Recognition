"""Preprocess every image listed in data/processed/splits.csv.

Run from the repository root:
    python src/preprocess_dataset.py

Normalized float32 arrays are saved as .npy files under
data/processed/preprocessed/, preserving split and class folders. The script
also writes one five-stage example figure per class.
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing import preprocess_image, save_preprocessing_figure  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/processed/splits.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/processed/preprocessed")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = args.manifest if args.manifest.is_absolute() else ROOT / args.manifest
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    if not manifest.is_file():
        parser.error(f"Manifest not found: {manifest}")

    with manifest.open("r", newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    required = {"filepath", "label", "split"}
    if not rows or not required.issubset(rows[0]):
        parser.error("Manifest must contain filepath,label,split and at least one row")

    figure_dir = ROOT / "outputs" / "figures" / "preprocessing"
    rng = random.Random(args.seed)
    output_manifest = output_dir / "splits.csv"
    output_manifest.parent.mkdir(parents=True, exist_ok=True)

    processed_rows = []
    failures = []
    for index, row in enumerate(rows, start=1):
        source = Path(row["filepath"])
        source = source if source.is_absolute() else ROOT / source
        destination = output_dir / row["split"] / row["label"] / f"{source.stem}.npy"
        try:
            with Image.open(source) as opened:
                image = opened.convert("RGB")
                model_input = preprocess_image(image)
            destination.parent.mkdir(parents=True, exist_ok=True)
            np.save(destination, model_input.astype(np.float32, copy=False), allow_pickle=False)
            processed_rows.append({
                **row,
                "preprocessed_filepath": destination.relative_to(ROOT).as_posix(),
            })
        except (OSError, ValueError, TypeError) as exc:
            failures.append((source, str(exc)))
        if index % 100 == 0 or index == len(rows):
            print(f"Processed {index}/{len(rows)} images")

    if processed_rows:
        with output_manifest.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=[*rows[0].keys(), "preprocessed_filepath"])
            writer.writeheader()
            writer.writerows(processed_rows)

    for label, candidates in _group_images_by_label(rows).items():
        candidates = [p for p in candidates if p.is_file()]
        if not candidates:
            continue
        sample = rng.choice(candidates)
        figure_path = figure_dir / f"{label}_pipeline.png"
        save_preprocessing_figure(sample, figure_path)
        print(f"Figure: {figure_path.relative_to(ROOT).as_posix()}")

    print(f"Saved {len(processed_rows)} normalized arrays under {output_dir}")
    print(f"Output manifest: {output_manifest}")
    if failures:
        print(f"Failed to process {len(failures)} image(s):")
        for path, reason in failures[:20]:
            print(f"  {path}: {reason}")
        if len(failures) > 20:
            print(f"  ... and {len(failures) - 20} more")
        return 1
    return 0


def _group_images_by_label(rows: list[dict[str, str]]) -> dict[str, list[Path]]:
    groups: dict[str, list[Path]] = {}
    for row in rows:
        path = Path(row["filepath"])
        path = path if path.is_absolute() else ROOT / path
        groups.setdefault(row["label"], []).append(path)
    return groups


if __name__ == "__main__":
    raise SystemExit(main())
