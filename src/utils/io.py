"""I/O helpers for dataset manifests, versioning, and JSON files."""

from __future__ import annotations

import csv
import json
import subprocess
from hashlib import sha256
from pathlib import Path
from typing import Any

from src.config import MANIFEST_PATH, ROOT


def load_splits(
    manifest_path: Path = MANIFEST_PATH,
    *,
    split: str | None = None,
) -> list[dict[str, str]]:
    """Read splits.csv and optionally filter rows by split name."""
    path = manifest_path if manifest_path.is_absolute() else ROOT / manifest_path
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"filepath", "label", "split"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Manifest {path} must contain filepath, label, split columns.")
    if split is None:
        return rows
    return [row for row in rows if row["split"] == split]


def dataset_version(manifest_path: Path = MANIFEST_PATH) -> str:
    """Return the Git commit hash of splits.csv, or SHA-256 fallback on Colab."""
    path = manifest_path if manifest_path.is_absolute() else ROOT / manifest_path
    if (ROOT / ".git").exists():
        try:
            rel = path.relative_to(ROOT).as_posix()
            commit = subprocess.check_output(
                ["git", "log", "-1", "--format=%H", "--", rel],
                cwd=ROOT,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            if commit and subprocess.run(
                ["git", "diff", "--quiet", commit, "--", rel],
                cwd=ROOT,
            ).returncode == 0:
                return commit
        except (OSError, ValueError, subprocess.CalledProcessError):
            pass
    return "sha256:" + sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> Any:
    """Read and parse a UTF-8 JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    """Write formatted UTF-8 JSON, creating parent directories if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
