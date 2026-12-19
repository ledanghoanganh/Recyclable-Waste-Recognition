"""Package the MobileNetV2 Colab inputs from the repository root."""

import csv
from pathlib import Path
from zipfile import ZipFile


def main() -> None:
    manifest = Path("data/processed/splits.csv")
    with manifest.open(encoding="utf-8-sig", newline="") as file:
        images = [Path(row["filepath"]) for row in csv.DictReader(file)
                  if row["split"] in ("train", "val")]
    dataset = Path("data/processed/balanced_dataset").resolve()
    with ZipFile("mobilenetv2.zip", "w") as archive:
        for path in (manifest, Path("src/train_models.py"), Path("src/preprocessing.py")):
            archive.write(path)
        for image in images:
            if not image.resolve().is_relative_to(dataset) or ".." in image.parts:
                raise ValueError(image)
            archive.write(image)


if __name__ == "__main__":
    main()
