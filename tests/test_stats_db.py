"""Unit tests for app/stats_db.py using isolated temporary SQLite databases."""

from __future__ import annotations

import csv
import io
from pathlib import Path

import stats_db


def test_empty_db_stats(tmp_path: Path) -> None:
    db = tmp_path / "empty.sqlite"
    stats = stats_db.get_stats(db)

    assert stats["total"] == 0
    assert stats["avg_confidence"] == 0.0
    assert stats["top_label"] is None
    assert stats["recent"] == []
    assert list(stats["counts"].keys()) == list(stats_db.CLASS_NAMES)
    assert all(count == 0 for count in stats["counts"].values())
    assert all(pct == 0.0 for pct in stats["percentages"].values())


def test_log_prediction_and_get_stats(tmp_path: Path) -> None:
    db = tmp_path / "stats.sqlite"
    stats_db.log_prediction("plastic", 0.9, "upload", "bottle.jpg", 12.5, db_path=db)
    stats_db.log_prediction("plastic", 0.8, "camera", "cap.jpg", 10.0, db_path=db)
    stats_db.log_prediction("paper", 0.7, "upload", "box.jpg", 15.0, db_path=db)

    stats = stats_db.get_stats(db, recent_limit=2)
    assert stats["total"] == 3
    assert stats["counts"]["plastic"] == 2
    assert stats["counts"]["paper"] == 1
    assert stats["percentages"]["plastic"] == 66.67
    assert stats["percentages"]["paper"] == 33.33
    assert stats["avg_confidence"] == 0.8
    assert stats["top_label"] == "plastic"
    assert len(stats["recent"]) == 2
    assert stats["recent"][0]["filename"] == "box.jpg"
    assert stats["recent"][1]["filename"] == "cap.jpg"


def test_export_csv_utf8_sig(tmp_path: Path) -> None:
    db = tmp_path / "export.sqlite"
    stats_db.log_prediction("plastic", 0.95, "upload", "chai_nhựa.jpg", 11.2, db_path=db)
    stats_db.log_prediction("organic", 0.85, "camera", "la_cay.jpg", 9.8, db_path=db)

    raw_bytes = stats_db.export_csv(db)
    rows = list(csv.reader(io.StringIO(raw_bytes.decode("utf-8-sig"))))

    assert rows[0] == list(stats_db.CSV_COLUMNS)
    assert len(rows) == 3
    assert rows[1][5] == "chai_nhựa.jpg"
    assert rows[2][2] == "organic"


def test_reset_stats_clears_all_rows(tmp_path: Path) -> None:
    db = tmp_path / "reset.sqlite"
    stats_db.log_prediction("metal", 0.88, db_path=db)
    stats_db.log_prediction("glass", 0.76, db_path=db)

    deleted = stats_db.reset_stats(db)
    assert deleted == 2
    assert stats_db.get_stats(db)["total"] == 0
