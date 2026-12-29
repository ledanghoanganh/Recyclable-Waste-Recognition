"""Streamlit entrypoint for the Recyclable Waste Recognition demo."""

from __future__ import annotations

import streamlit as st

import stats_db

st.set_page_config(layout="wide")

stats_db.init_db()

if "last_result" not in st.session_state:
    st.session_state["last_result"] = None
if "last_meta" not in st.session_state:
    st.session_state["last_meta"] = None
if "last_logged_key" not in st.session_state:
    st.session_state["last_logged_key"] = None

page = st.navigation(
    [
        st.Page(
            "app_pages/predict.py",
            title="Dự đoán",
            icon=":material/photo_camera:",
            url_path="predict",
            default=True,
            help=(
                "Tải ảnh hoặc chụp từ webcam để phân loại rác và xem gợi ý thùng chứa."
            ),
        ),
        st.Page(
            "app_pages/intermediate.py",
            title="Ảnh trung gian",
            icon=":material/tune:",
            url_path="intermediate",
            help=(
                "Xem từng bước xử lý ảnh: ảnh gốc, resize, khử nhiễu, CLAHE, "
                "biên Canny và Grad-CAM."
            ),
        ),
        st.Page(
            "app_pages/dashboard.py",
            title="Thống kê",
            icon=":material/bar_chart:",
            url_path="dashboard",
            help=(
                "Xem biểu đồ tỷ lệ phần trăm từng loại rác đã phân loại, "
                "lịch sử gần đây và xuất CSV."
            ),
        ),
    ],
    position="top",
)

st.title(page.title, icon=page.icon)
page.run()
