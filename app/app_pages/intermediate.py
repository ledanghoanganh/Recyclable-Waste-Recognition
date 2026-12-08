"""Intermediate page: visualize preprocessing steps and Grad-CAM."""

from __future__ import annotations

import streamlit as st

st.caption(
    "Chuỗi xử lý ảnh từng bước: Ảnh gốc → Resize 224×224 → Khử nhiễu Gaussian "
    "→ Cân bằng sáng CLAHE (kênh L) → Tách biên Canny → Grad-CAM."
)

last_result = st.session_state.get("last_result")
last_meta = st.session_state.get("last_meta") or {}

if last_result is None:
    st.info(
        "Chưa có ảnh nào được phân loại. Vui lòng tải ảnh hoặc chụp từ camera ở trang Dự đoán trước.",
        title="Chưa có dữ liệu ảnh trung gian",
    )
    st.page_link(
        "app_pages/predict.py",
        label="Đi tới trang Dự đoán",
        icon=":material/photo_camera:",
    )
    st.stop()

intermediates = last_result["intermediates"]
st.caption(
    f"Ảnh hiện tại: **{last_meta.get('filename', 'Không rõ')}** · "
    f"Nhãn dự đoán: **{last_result['pred_label']}** "
    f"({last_result['confidence'] * 100:.1f}%)"
)

steps = [
    (
        "1. Ảnh gốc",
        intermediates.get("original"),
        "Ảnh màu RGB gốc trước khi tiền xử lý.",
        "Ảnh rác gốc ở kích thước ban đầu",
    ),
    (
        "2. Resize 224×224",
        intermediates.get("resized"),
        "Chuẩn hóa kích thước đầu vào về 224×224 pixel.",
        "Ảnh rác sau khi resize về 224 nhân 224",
    ),
    (
        "3. Khử nhiễu Gaussian",
        intermediates.get("denoised"),
        "Làm mượt nhiễu hạt bằng bộ lọc Gaussian 3×3.",
        "Ảnh rác sau bước lọc nhiễu Gaussian 3 nhân 3",
    ),
    (
        "4. CLAHE (LAB)",
        intermediates.get("clahe"),
        "Tăng cường tương phản cục bộ trên kênh L của không gian màu LAB.",
        "Ảnh rác sau khi cân bằng sáng CLAHE trên kênh L",
    ),
    (
        "5. Tách biên Canny",
        intermediates.get("canny"),
        "Bản đồ biên cạnh Canny (ngưỡng 100–200) trên ảnh xám.",
        "Ảnh biên cạnh Canny làm nổi bật đường nét vật thể rác",
    ),
]

row1 = st.columns(3, gap="medium")
for col, (title, img, caption, alt_text) in zip(row1, steps[:3]):
    with col:
        with st.container(border=True):
            st.subheader(title)
            st.image(img, caption=caption, width="stretch", alt=alt_text)

row2 = st.columns(3, gap="medium")
for col, (title, img, caption, alt_text) in zip(row2[:2], steps[3:]):
    with col:
        with st.container(border=True):
            st.subheader(title)
            st.image(img, caption=caption, width="stretch", alt=alt_text)

with row2[2]:
    with st.container(border=True):
        st.subheader("6. Grad-CAM")
        gradcam = intermediates.get("gradcam")
        if gradcam is not None:
            st.image(
                gradcam,
                caption="Vùng ảnh mô hình tập trung khi đưa ra quyết định.",
                width="stretch",
                alt="Bản đồ nhiệt Grad-CAM trên vùng vật thể rác được mô hình chú ý",
            )
        else:
            st.info(
                "Mock predictor chưa sinh bản đồ nhiệt Grad-CAM. "
                "Tính năng này sẽ tự động kích hoạt khi tích hợp mô hình Deep Learning thật ở Tuần 2.",
                title="Chưa kích hoạt Grad-CAM",
            )
