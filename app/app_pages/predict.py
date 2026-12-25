"""Predict page: upload or capture waste image and show bin recommendation."""

from __future__ import annotations

import hashlib
import io

import pandas as pd
from PIL import Image, UnidentifiedImageError
import streamlit as st

import bin_rules
import model_predictor
import stats_db

LABEL_DISPLAY: dict[str, str] = {
    "paper": "Giấy (paper)",
    "plastic": "Nhựa (plastic)",
    "glass": "Thủy tinh (glass)",
    "metal": "Kim loại (metal)",
    "organic": "Hữu cơ (organic)",
}

BADGE_COLORS: dict[str, str] = {
    "paper": "blue",
    "plastic": "orange",
    "glass": "primary",
    "metal": "gray",
    "organic": "green",
}

st.caption(
    "Chế độ khung thử nghiệm (Mock Predictor): sử dụng bộ xử lý ảnh OpenCV thật "
    "và xác suất giả lập cố định theo nội dung ảnh."
)

input_mode = st.segmented_control(
    "Nguồn ảnh đầu vào",
    options=["Tải ảnh lên", "Chụp từ camera"],
    default="Tải ảnh lên",
    key="predict_input_mode",
)
if input_mode is None:
    input_mode = "Tải ảnh lên"

uploaded_file = None
source_tag = "upload"
if input_mode == "Tải ảnh lên":
    uploaded_file = st.file_uploader(
        "Chọn ảnh rác cần phân loại",
        type=["jpg", "jpeg", "png", "webp"],
        key="predict_file_uploader",
    )
else:
    source_tag = "camera"
    uploaded_file = st.camera_input(
        "Chụp ảnh rác bằng webcam",
        key="predict_camera_input",
    )

if uploaded_file is not None:
    raw_bytes = uploaded_file.getvalue()
    image_hash = hashlib.md5(raw_bytes).hexdigest()
    current_key = f"{source_tag}:{image_hash}"

    try:
        pil_image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except (OSError, UnidentifiedImageError):
        st.error(
            "Không thể đọc tệp ảnh đã chọn. Vui lòng thử lại với tệp JPG hoặc PNG hợp lệ.",
            title="Lỗi đọc ảnh",
        )
        st.stop()

    if st.session_state.get("last_logged_key") != current_key:
        result = model_predictor.predict_with_intermediates(pil_image)
        filename = getattr(uploaded_file, "name", "") or f"{source_tag}.jpg"
        stats_db.log_prediction(
            label=result["pred_label"],
            confidence=result["confidence"],
            source=source_tag,
            filename=filename,
            latency_ms=result["latency_ms"],
        )
        st.session_state["last_result"] = result
        st.session_state["last_meta"] = {
            "filename": filename,
            "source": source_tag,
        }
        st.session_state["last_logged_key"] = current_key

last_result = st.session_state.get("last_result")
last_meta = st.session_state.get("last_meta") or {}

if last_result is None:
    st.info(
        "Hãy tải lên một ảnh rác hoặc chụp trực tiếp từ webcam để bắt đầu phân loại.",
        title="Chưa có ảnh đầu vào",
    )
    st.stop()

pred_label: str = last_result["pred_label"]
bin_info = bin_rules.get_bin_info(pred_label)
display_label = LABEL_DISPLAY.get(pred_label, pred_label)
badge_color = BADGE_COLORS.get(pred_label, "gray")

col_img, col_res = st.columns([1, 1.2], gap="large")

with col_img:
    with st.container(border=True):
        st.subheader("Ảnh đầu vào")
        st.image(
            last_result["intermediates"]["original"],
            caption=f"Nguồn: {last_meta.get('filename', 'ảnh đầu vào')}",
            width="stretch",
            alt=f"Ảnh rác đầu vào được phân loại là {display_label}",
        )
        st.page_link(
            "app_pages/intermediate.py",
            label="Xem ảnh trung gian từng bước",
            icon=":material/tune:",
        )

with col_res:
    with st.container(border=True):
        st.subheader("Kết quả phân loại")
        st.badge(display_label, icon=bin_info["icon"], color=badge_color)

        m_conf, m_lat = st.columns(2)
        m_conf.metric("Độ tin cậy", f"{last_result['confidence'] * 100:.1f}%")
        m_lat.metric("Thời gian xử lý", f"{last_result['latency_ms']:.1f} ms")

        st.success(
            bin_info["instruction"],
            title=bin_info["name"],
            icon=bin_info["icon"],
        )

        probs_df = pd.DataFrame(
            [
                {
                    "Loại rác": LABEL_DISPLAY.get(name, name),
                    "Xác suất": float(last_result["probs"].get(name, 0.0)),
                }
                for name in bin_rules.CLASS_NAMES
            ]
        ).sort_values("Xác suất", ascending=True)

        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
                "grid": {"left": "3%", "right": "10%", "top": 12, "bottom": 24, "containLabel": True},
                "dataset": {"source": probs_df},
                "xAxis": {
                    "type": "value",
                    "min": 0,
                    "max": 1,
                    "axisLabel": {"formatter": "percent"},
                },
                "yAxis": {"type": "category"},
                "series": [
                    {
                        "type": "bar",
                        "encode": {"x": "Xác suất", "y": "Loại rác"},
                        "label": {"show": True, "position": "right", "formatter": "percent"},
                    }
                ],
            },
            height=220,
            alt=f"Xác suất dự đoán theo 5 loại rác, cao nhất là {display_label}",
        )
