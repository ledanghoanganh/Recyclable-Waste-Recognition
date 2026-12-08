"""Waste-to-bin mapping rules for the Streamlit waste app."""

from __future__ import annotations

CLASS_NAMES: tuple[str, ...] = ("paper", "plastic", "glass", "metal", "organic")

BIN_INFO: dict[str, dict[str, str]] = {
    "paper": {
        "name": "Thùng tái chế Giấy",
        "color": "#2563EB",
        "icon": ":material/description:",
        "instruction": "Gỡ băng keo, gấp gọn, giữ khô trước khi bỏ.",
    },
    "plastic": {
        "name": "Thùng tái chế Nhựa",
        "color": "#D97706",
        "icon": ":material/local_drink:",
        "instruction": "Đổ hết chất lỏng, tráng sơ và ép dẹp chai.",
    },
    "glass": {
        "name": "Thùng tái chế Thủy tinh",
        "color": "#0D9488",
        "icon": ":material/wine_bar:",
        "instruction": "Rửa sạch, tháo nắp kim loại và tránh làm vỡ.",
    },
    "metal": {
        "name": "Thùng tái chế Kim loại",
        "color": "#64748B",
        "icon": ":material/hardware:",
        "instruction": "Rửa sạch lon/hộp và ép dẹp nếu có thể.",
    },
    "organic": {
        "name": "Thùng rác Hữu cơ",
        "color": "#16A34A",
        "icon": ":material/compost:",
        "instruction": "Tách khỏi túi nilon và để ráo nước trước khi bỏ.",
    },
}

DEFAULT_BIN_INFO: dict[str, str] = {
    "name": "Thùng rác chưa phân loại",
    "color": "#6B7280",
    "icon": ":material/delete:",
    "instruction": "Kiểm tra lại vật liệu và bỏ vào thùng rác phù hợp.",
}


def get_bin_info(label: str) -> dict[str, str]:
    """Return bin recommendation details for a predicted waste label.

    Args:
        label: Predicted waste class label.

    Returns:
        Dictionary containing ``name``, ``color``, ``icon``, and
        ``instruction`` for the matching bin, or a safe fallback for
        unknown labels.
    """
    normalized = label.strip().lower()
    return dict(BIN_INFO.get(normalized, DEFAULT_BIN_INFO))


if __name__ == "__main__":
    print(get_bin_info("organic"))
    print(get_bin_info("unknown"))
