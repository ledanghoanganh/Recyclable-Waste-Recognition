"""Dashboard page: waste classification statistics, charts, history, and CSV export."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import bin_rules
import stats_db

LABEL_DISPLAY: dict[str, str] = {
    "paper": "Giấy",
    "plastic": "Nhựa",
    "glass": "Thủy tinh",
    "metal": "Kim loại",
    "organic": "Hữu cơ",
}

st.caption(
    "Thống kê tỷ lệ phần trăm từng loại rác đã phân loại, lưu trữ cục bộ bằng SQLite."
)

stats = stats_db.get_stats(recent_limit=50)
total = stats["total"]
top_label = stats["top_label"]
top_display = (
    LABEL_DISPLAY.get(top_label, top_label) if top_label is not None else "—"
)

kpi1, kpi2, kpi3 = st.columns(3, gap="medium")
kpi1.metric("Tổng ảnh đã phân loại", f"{total}")
kpi2.metric("Loại rác phổ biến nhất", top_display)
kpi3.metric(
    "Độ tin cậy trung bình",
    f"{stats['avg_confidence'] * 100:.1f}%" if total > 0 else "—",
)

with st.container(horizontal=True):
    st.download_button(
        "Xuất file CSV",
        data=stats_db.export_csv(),
        file_name="waste_predictions.csv",
        mime="text/csv",
        icon=":material/download:",
        disabled=total == 0,
        key="dashboard_export_csv",
    )
    with st.popover(
        "Xóa toàn bộ thống kê",
        icon=":material/delete:",
        disabled=total == 0,
    ):
        st.warning(
            "Hành động này sẽ xóa vĩnh viễn toàn bộ lịch sử phân loại trong SQLite.",
            title="Xác nhận xóa dữ liệu",
        )
        if st.button(
            "Xác nhận xóa lịch sử",
            type="primary",
            key="dashboard_confirm_reset",
            width="stretch",
        ):
            stats_db.reset_stats()
            st.session_state["last_logged_key"] = None
            st.rerun()

if total == 0:
    st.info(
        "Chưa có lượt phân loại nào được lưu. Hãy sang trang Dự đoán để phân loại ảnh đầu tiên.",
        title="Chưa có dữ liệu thống kê",
    )
    st.page_link(
        "app_pages/predict.py",
        label="Đi tới trang Dự đoán",
        icon=":material/photo_camera:",
    )
    st.stop()

summary_rows = [
    {
        "Loại rác": LABEL_DISPLAY.get(name, name),
        "Số lượng": int(stats["counts"].get(name, 0)),
        "Tỷ lệ (%)": float(stats["percentages"].get(name, 0.0)),
    }
    for name in bin_rules.CLASS_NAMES
]
summary_df = pd.DataFrame(summary_rows)
pie_df = summary_df[summary_df["Số lượng"] > 0].reset_index(drop=True)
nonzero_classes = [
    name for name in bin_rules.CLASS_NAMES if int(stats["counts"].get(name, 0)) > 0
]
pie_colors = [bin_rules.get_bin_info(name)["color"] for name in nonzero_classes]

col_pie, col_bar = st.columns(2, gap="large")

with col_pie:
    with st.container(border=True):
        st.subheader("Tỷ lệ phần trăm từng loại rác")
        st.echarts_chart(
            {
                "color": pie_colors,
                "tooltip": {"trigger": "item", "formatter": "{b}: {c} ({d}%)"},
                "legend": {"bottom": 0},
                "dataset": {"source": pie_df},
                "series": [
                    {
                        "type": "pie",
                        "radius": ["40%", "70%"],
                        "center": ["50%", "44%"],
                        "encode": {"itemName": "Loại rác", "value": "Số lượng"},
                        "label": {"formatter": "{b}: {d}%"},
                    }
                ],
            },
            height=340,
            alt=f"Tỷ lệ phần trăm các loại rác đã phân loại, nhiều nhất là {top_display}",
        )

with col_bar:
    with st.container(border=True):
        st.subheader("Số lượng ảnh theo từng loại rác")
        st.echarts_chart(
            {
                "color": ["#2563EB"],
                "tooltip": {"trigger": "axis"},
                "grid": {"left": "4%", "right": "4%", "top": 24, "bottom": 32, "containLabel": True},
                "dataset": {"source": summary_df},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "minInterval": 1},
                "series": [
                    {
                        "type": "bar",
                        "encode": {"x": "Loại rác", "y": "Số lượng"},
                        "label": {"show": True, "position": "top"},
                    }
                ],
            },
            height=340,
            alt=f"Số lượng ảnh theo 5 loại rác, cao nhất là {top_display}",
        )

with st.container(border=True):
    st.subheader("Lịch sử phân loại gần đây")
    recent_df = pd.DataFrame(stats["recent"])
    recent_df["label"] = recent_df["label"].map(
        lambda val: LABEL_DISPLAY.get(val, val)
    )
    st.dataframe(
        recent_df,
        width="stretch",
        hide_index=True,
        column_config={
            "id": st.column_config.NumberColumn("ID", format="%d"),
            "created_at": st.column_config.TextColumn("Thời gian"),
            "label": st.column_config.TextColumn("Loại rác"),
            "confidence": st.column_config.ProgressColumn(
                "Độ tin cậy",
                min_value=0.0,
                max_value=1.0,
                format="%.2f",
            ),
            "source": st.column_config.TextColumn("Nguồn"),
            "filename": st.column_config.TextColumn("Tên tệp"),
            "latency_ms": st.column_config.NumberColumn("Độ trễ (ms)", format="%.1f"),
        },
        alt="Bảng lịch sử các lượt phân loại rác gần đây",
    )
