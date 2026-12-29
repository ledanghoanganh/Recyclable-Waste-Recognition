"""End-to-end AppTest suite for the 3-page Streamlit application."""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image
import pytest
from streamlit.testing.v1 import AppTest

import stats_db

APP_ENTRYPOINT = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def _make_jpeg_bytes(color: tuple[int, int, int] = (40, 120, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (320, 240), color).save(buf, format="JPEG")
    return buf.getvalue()


def test_empty_states_across_all_three_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(stats_db, "DEFAULT_DB_PATH", tmp_path / "empty_ui.sqlite")

    at = AppTest.from_file(APP_ENTRYPOINT, default_timeout=15).run()
    assert not at.exception
    assert len(at.info) >= 1

    at.switch_page("app_pages/intermediate.py").run()
    assert not at.exception
    assert len(at.info) >= 1

    at.switch_page("app_pages/dashboard.py").run()
    assert not at.exception
    assert len(at.info) >= 1


def test_upload_intermediate_dashboard_and_reset_flow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(stats_db, "DEFAULT_DB_PATH", tmp_path / "flow_ui.sqlite")
    jpeg_bytes = _make_jpeg_bytes()

    at = AppTest.from_file(APP_ENTRYPOINT, default_timeout=15).run()
    assert not at.exception

    at.file_uploader(key="predict_file_uploader").upload("sample.jpg", jpeg_bytes).run()
    assert not at.exception
    assert at.session_state["last_result"] is not None
    assert len(at.echarts_chart) == 1
    assert stats_db.get_stats()["total"] == 1

    # Rerunning with the same uploaded image must not duplicate the SQLite row.
    at.run()
    assert not at.exception
    assert stats_db.get_stats()["total"] == 1

    at.switch_page("app_pages/intermediate.py").run()
    assert not at.exception

    at.switch_page("app_pages/dashboard.py").run()
    assert not at.exception
    assert len(at.echarts_chart) == 2
    assert len(at.dataframe[0].value) == 1

    at.button(key="dashboard_confirm_reset").click().run()
    assert not at.exception
    assert stats_db.get_stats()["total"] == 0


def test_camera_input_flow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(stats_db, "DEFAULT_DB_PATH", tmp_path / "cam_ui.sqlite")
    jpeg_bytes = _make_jpeg_bytes((180, 90, 40))

    at = AppTest.from_file(APP_ENTRYPOINT, default_timeout=15).run()
    assert not at.exception

    at.segmented_control(key="predict_input_mode").set_value("Chụp từ camera").run()
    assert not at.exception

    at.camera_input(key="predict_camera_input").upload("cam.jpg", jpeg_bytes).run()
    assert not at.exception

    stats = stats_db.get_stats()
    assert stats["total"] == 1
    assert stats["recent"][0]["source"] == "camera"
