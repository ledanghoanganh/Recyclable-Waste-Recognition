"""SQLite persistence and statistics helpers for the Streamlit waste app."""

from __future__ import annotations

from contextlib import closing
import csv
import io
from pathlib import Path
import sqlite3
from typing import Any

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "history.sqlite"
CLASS_NAMES: tuple[str, ...] = ("paper", "plastic", "glass", "metal", "organic")
CSV_COLUMNS: tuple[str, ...] = (
    "id",
    "created_at",
    "label",
    "confidence",
    "source",
    "filename",
    "latency_ms",
)


def _resolve_db_path(db_path: Path | str | None) -> Path:
    """Resolve an explicit DB path or fall back to current DEFAULT_DB_PATH."""
    return Path(DEFAULT_DB_PATH if db_path is None else db_path)


def init_db(db_path: Path | str | None = None) -> None:
    """Create the predictions table if it does not already exist.

    Args:
        db_path: Path to the SQLite database file.
    """
    path = _resolve_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                label TEXT NOT NULL,
                confidence REAL NOT NULL,
                source TEXT NOT NULL,
                filename TEXT NOT NULL,
                latency_ms REAL NOT NULL
            )
            """
        )


def log_prediction(
    label: str,
    confidence: float,
    source: str = "upload",
    filename: str = "",
    latency_ms: float = 0.0,
    db_path: Path | str | None = None,
) -> int:
    """Insert a single prediction record into SQLite.

    Args:
        label: Predicted waste class label.
        confidence: Prediction confidence score in [0, 1].
        source: Input source, e.g. ``"upload"`` or ``"camera"``.
        filename: Original image filename if available.
        latency_ms: Inference latency in milliseconds.
        db_path: Path to the SQLite database file.

    Returns:
        Row ID of the newly inserted prediction.
    """
    path = _resolve_db_path(db_path)
    init_db(path)
    with closing(sqlite3.connect(path)) as conn, conn:
        cursor = conn.execute(
            """
            INSERT INTO predictions (label, confidence, source, filename, latency_ms)
            VALUES (?, ?, ?, ?, ?)
            """,
            (label, float(confidence), source, filename, float(latency_ms)),
        )
        return int(cursor.lastrowid or 0)


def get_stats(
    db_path: Path | str | None = None,
    recent_limit: int = 20,
) -> dict[str, Any]:
    """Compute summary statistics and recent prediction history.

    Args:
        db_path: Path to the SQLite database file.
        recent_limit: Maximum number of recent records to return.

    Returns:
        Dictionary with ``total``, ``counts``, ``percentages``,
        ``avg_confidence``, ``top_label``, and ``recent``.
    """
    path = _resolve_db_path(db_path)
    init_db(path)
    with closing(sqlite3.connect(path)) as conn:
        total_row = conn.execute("SELECT COUNT(*), AVG(confidence) FROM predictions").fetchone()
        total = int(total_row[0]) if total_row else 0
        avg_conf = total_row[1] if total_row else None

        grouped = conn.execute("SELECT label, COUNT(*) FROM predictions GROUP BY label").fetchall()

        recent_rows = conn.execute(
            """
            SELECT id, created_at, label, confidence, source, filename, latency_ms
            FROM predictions
            ORDER BY id DESC
            LIMIT ?
            """,
            (recent_limit,),
        ).fetchall()

    counts: dict[str, int] = {name: 0 for name in CLASS_NAMES}
    for label, count in grouped:
        counts[str(label)] = int(count)

    percentages: dict[str, float] = {
        label: round((count / total) * 100, 2) if total > 0 else 0.0
        for label, count in counts.items()
    }

    top_label: str | None = (max(counts, key=lambda name: counts[name]) if total > 0 else None)

    recent: list[dict[str, Any]] = [dict(zip(CSV_COLUMNS, row)) for row in recent_rows]

    return {
        "total": total,
        "counts": counts,
        "percentages": percentages,
        "avg_confidence": round(float(avg_conf), 4) if avg_conf is not None else 0.0,
        "top_label": top_label,
        "recent": recent,
    }


def reset_stats(db_path: Path | str | None = None) -> int:
    """Delete all stored prediction records.

    Args:
        db_path: Path to the SQLite database file.

    Returns:
        Number of deleted rows.
    """
    path = _resolve_db_path(db_path)
    init_db(path)
    with closing(sqlite3.connect(path)) as conn, conn:
        cursor = conn.execute("DELETE FROM predictions")
        return int(cursor.rowcount)


def export_csv(db_path: Path | str | None = None) -> bytes:
    """Export all prediction records as UTF-8-SIG encoded CSV bytes.

    Args:
        db_path: Path to the SQLite database file.

    Returns:
        CSV payload suitable for ``st.download_button``.
    """
    path = _resolve_db_path(db_path)
    init_db(path)
    with closing(sqlite3.connect(path)) as conn:
        rows = conn.execute(
            """
            SELECT id, created_at, label, confidence, source, filename, latency_ms
            FROM predictions
            ORDER BY id ASC
            """
        ).fetchall()

    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(CSV_COLUMNS)
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8-sig")

if __name__ == "__main__":
    print(DEFAULT_DB_PATH)