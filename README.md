# Recyclable Waste Recognition

Ứng dụng nhận dạng rác thải tái chế từ ảnh — đồ án cuối kỳ môn **Xử lý ảnh số** (Đề tài 12).

> **Trạng thái:** đang phát triển trong 3 tuần.
> Kế hoạch tổng thể: [`docs/kehoach.md`](docs/kehoach.md) · Phân công qua GitHub: [`docs/github.md`](docs/github.md) · Backlog: [`docs/backlog.md`](docs/backlog.md)

---

## Giới thiệu

Hệ thống nhận ảnh rác (tải lên hoặc chụp từ webcam), chạy pipeline xử lý ảnh, dự đoán loại rác kèm độ tin cậy, gợi ý **loại thùng chứa phù hợp**, và hiển thị **dashboard thống kê tỷ lệ % từng loại rác**.

Bài toán: phân loại ảnh thành các lớp rác tái chế / không tái chế dựa trên bộ dữ liệu TrashNet (Kaggle `asdasdasasdas/garbage-classification`).

---

## Tính năng chính

- **Phân loại ảnh** với Transfer Learning (MobileNetV2 / ResNet50 / EfficientNetB0) + mô hình cải tiến.
- **Hiển thị ảnh trung gian** từng bước: gốc → resize/khử nhiễu → CLAHE → Canny / Grad-CAM.
- **Gợi ý thùng rác** theo vật liệu, kèm hướng dẫn sơ chế (rửa sạch, ép dẹp…).
- **Dashboard thống kê** tỷ lệ % từng loại rác đã phân loại (pie + bar, lưu SQLite, xuất CSV).
- **Đánh giá khoa học**: Accuracy / Precision / Recall / F1 / FPS, Confusion Matrix, robustness test, ablation study.
- **So sánh baseline**: đặc trưng cổ điển (HSV + HOG/LBP + Canny + SVM/RF) và Custom CNN.

---

## Pipeline

```mermaid
flowchart LR
    A["Ảnh đầu vào<br/>Upload / Camera"] --> B["Tiền xử lý<br/>Resize 224×224<br/>Khử nhiễu<br/>CLAHE (LAB)<br/>Normalize"]
    B --> C["Baseline cổ điển<br/>HSV + HOG/LBP + Canny<br/>→ SVM / Random Forest"]
    B --> D["Deep Learning<br/>MobileNetV2 / ResNet50<br/>EfficientNetB0<br/>+ cải tiến"]
    D --> E["Hậu xử lý<br/>Softmax + Confidence<br/>Grad-CAM<br/>Ánh xạ thùng rác"]
    E --> F["Web Demo (Streamlit)<br/>Ảnh trung gian<br/>Gợi ý thùng<br/>Dashboard %"]
```

---

## Công nghệ

| Nhóm | Công cụ |
|---|---|
| Ngôn ngữ | Python 3.10+ |
| Deep learning | PyTorch, torchvision, timm |
| Xử lý ảnh | OpenCV, scikit-image, Albumentations |
| ML cổ điển | scikit-learn |
| Giải thích | pytorch-grad-cam |
| Web demo | Streamlit, Plotly |
| Lưu trữ | SQLite |
| Trực quan | Matplotlib, Seaborn |

---

## Cấu trúc thư mục

```text
Recyclable-Waste-Recognition/
├── .github/                  # Issue/PR templates, CODEOWNERS
├── app/                      # Streamlit demo
│   ├── streamlit_app.py
│   ├── bin_rules.py
│   └── stats_db.py
├── data/
│   ├── raw/                  # dataset gốc (không commit)
│   ├── processed/            # splits.csv (commit)
│   └── real_world_test/      # ảnh tự chụp + labels.csv
├── docs/                     # kế hoạch, contract, backlog, issue decisions
├── notebooks/                # notebook train trên Colab/Kaggle
├── outputs/
│   ├── models/               # checkpoint (không commit)
│   ├── figures/              # hình cho báo cáo
│   └── tables/               # metrics CSV/JSON
├── report/                   # báo cáo Word/PDF
├── src/
│   ├── data_prep.py          # (A) làm sạch dữ liệu, split
│   ├── preprocessing.py      # (A) tiền xử lý + augmentation
│   ├── evaluate.py           # (A) metrics + FPS
│   ├── classical_baseline.py # (B) HSV + HOG/LBP + SVM/RF
│   ├── train_models.py       # (B) Custom CNN + transfer learning
│   ├── error_analysis.py     # (B) confusion matrix + Grad-CAM
│   ├── improved_model.py     # (C) weighted loss, fine-tune, TTA
│   └── robustness_ablation.py# (C) robustness + ablation
├── requirements.txt
├── CONTRIBUTING.md
└── README.md
```

---

## Cài đặt

```bash
git clone https://github.com/<org>/Recyclable-Waste-Recognition.git
cd Recyclable-Waste-Recognition

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt
```

> Trên Colab/Kaggle, `torch` và `torchvision` thường có sẵn — chỉ cần cài phần còn lại nếu tránh xung đột CUDA.

---

## Dữ liệu

1. Tải **Garbage Classification Dataset** (TrashNet) từ Kaggle.
2. Đặt `dataset.zip` vào `data/raw/` (hoặc thư mục gốc — script sẽ tự tìm).
3. Chạy:

```bash
python src/data_prep.py
```

Kết quả:
- `data/processed/splits.csv` — cột `filepath,label,split`, stratified 70/15/15, `seed=42`.
- `outputs/figures/class_dist.png` — biểu đồ phân bố lớp.

**Lưu ý:**
- Không commit ảnh gốc hay checkpoint (đã chặn trong `.gitignore`).
- Dataset có 2 thư mục trùng chữ hoa/thường trong zip — script chỉ lấy 1 nhánh để tránh **data leakage**.
- Quyết định có bổ sung lớp `organic` hay không: xem [`docs/issues/W1.3-data-plan-decision.md`](docs/issues/W1.3-data-plan-decision.md).

---

## Chạy nhanh

```bash
# 1. Chuẩn bị dữ liệu
python src/data_prep.py

# 2. Train baseline / model chính
python src/train_models.py --model custom_cnn --split val
python src/train_models.py --model mobilenetv2 --epochs 30 --patience 5 --min-delta 0.005 --split val

# 3. Đánh giá checkpoint đã huấn luyện
python src/evaluate.py --run-dir outputs/models/mobilenetv2

# 4. Chạy demo
streamlit run app/streamlit_app.py
```

MobileNetV2 tải trọng số ImageNet trong lần train đầu. CLI tự đánh giá checkpoint tốt nhất và ghi kết quả vào `outputs/tables/val/mobilenetv2_metrics.json`. Xem [kết quả #8](docs/issues/W1.8-mobilenetv2.md) và [notebook Colab](notebooks/train_mobilenetv2_colab.ipynb).

`evaluate.py` mặc định dùng tập `test` và ghi JSON vào `outputs/tables/<run>_metrics.json`. Thêm `--split val` để đánh giá trên validation và lưu vào `outputs/tables/val/`. Nếu run có `train.log`, lệnh vẽ lại `learning_curves.png` trong thư mục run. Dùng `--train-log` để chỉ định log ở vị trí khác.

> Các lệnh trên phản ánh interface dự kiến trong [`docs/interface-contract.md`](docs/interface-contract.md). Nếu script chưa có, xem issue tương ứng trong [`docs/backlog.md`](docs/backlog.md).

---

## Nhóm & phân công

| Thành viên | Mảng phụ trách | Mục phiếu điểm |
|---|---|---|
| **A** | Dữ liệu, tiền xử lý, evaluation, trực quan báo cáo | `1.1, 1.2, 2.1, 2.2, 3.3` |
| **B** | Model chính, baseline cổ điển, phân tích lỗi, IEEE | `1.3, 2.3, 2.4, 3.2, 3.4` |
| **C** | Cải tiến, robustness/ablation, web demo, ghép báo cáo | `1.4, 1.5, 2.5, 3.1, 3.5` |

Chi tiết: [`docs/kehoach.md`](docs/kehoach.md).

---

## Tài liệu

| File | Nội dung |
|---|---|
| [`docs/kehoach.md`](docs/kehoach.md) | Kế hoạch tổng thể, phân tích dataset, phân công, lộ trình 6 tuần |
| [`docs/github.md`](docs/github.md) | Nguyên tắc viết issue, setup GitHub, backlog 3 tuần |
| [`docs/backlog.md`](docs/backlog.md) | 30 issue chi tiết theo tuần |
| [`docs/interface-contract.md`](docs/interface-contract.md) | Hợp đồng dữ liệu/code giữa A, B, C |
| [`docs/issues/`](docs/issues/) | Nội dung các issue quyết định |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Quy trình branch, commit, PR, review |

---

## Quy trình đóng góp

Tóm tắt: **1 issue → 1 branch → 1 PR → 1 reviewer → squash merge**. Chi tiết trong [`CONTRIBUTING.md`](CONTRIBUTING.md).

---

## Ghi chú học thuật

Đồ án phục vụ mục đích học tập tại HCMUTE. Dữ liệu TrashNet thuộc bản quyền của tác giả gốc; mọi nguồn dữ liệu và thư viện được trích dẫn trong báo cáo theo chuẩn IEEE.

## Dự kiến báo cáo:
- [REPORT](docs/REPORT.pdf)
