# Interface Contract — A / B / C

> Mục đích: chốt trước các "hợp đồng" dữ liệu và code để 3 người ghép pipeline mà không lệch kết quả.
> Mọi thay đổi phá vỡ contract phải mở PR và được **A + C** duyệt (thêm **B** nếu đụng model artifact).

**Trạng thái:** Đã cập nhật đồng bộ theo bộ dữ liệu 5 lớp cân bằng (Decision #3 & `splits.csv` #4) · **Chốt lần 1:** cuối Tuần 1 (Interface Freeze)

---

## 1. Dataset contract

### 1.1. `data/processed/splits.csv`

| Cột | Kiểu | Ràng buộc |
|---|---|---|
| `filepath` | string | Đường dẫn **tương đối từ repo root**, dùng `/`. Ví dụ: `data/processed/balanced_dataset/train/paper/4eed5f7bcf_paper1.jpg` |
| `label` | string | Phải nằm trong `class_names` (mục 1.3) |
| `split` | string | Một trong `train`, `val`, `test` |

**Quy tắc:**
- **Phương án đã chốt (Issue #3 / #4):** 5 lớp cân bằng (`paper`, `plastic`, `glass`, `metal`, `organic`), bỏ `cardboard` và `trash` của TrashNet, bổ sung `organic` từ Kaggle *Waste Classification Data* (`TEST/O`).
- **Tổng số ảnh:** `2.050` ảnh duy nhất (**410 ảnh/lớp**), không có `filepath` trùng, không có ảnh hỏng hoặc trùng MD5.
- **Stratified 70/15/15, `seed=42`:** `train = 1.435` (287/lớp), `val = 305` (61/lớp), `test = 310` (62/lớp); mỗi lớp lệch tỷ lệ ≤ 1%.
- `splits.csv` được commit vào repo; **ảnh gốc (`data/raw/`) và ảnh đã chia (`data/processed/balanced_dataset/`) không commit** (xem `.gitignore`).
- Version của dataset = **git commit hash của `splits.csv`** (ví dụ hiện tại: `5687b4d`); ghi hash này vào mọi issue `experiment` và `metrics.json`.

### 1.2. Thư mục dữ liệu

```
data/
├── raw/                 # ảnh gốc TrashNet + O/ cho organic (không commit)
├── processed/
│   ├── splits.csv       # manifest 2.050 ảnh (commit)
│   └── balanced_dataset/# ảnh đã chia train/val/test từ data_prep.py (không commit)
└── real_world_test/     # 30–60 ảnh tự chụp (commit metadata + ảnh nếu nhẹ)
    └── labels.csv       # cột: filepath,label
```

### 1.3. Nhãn

Thứ tự lớp **cố định** trong toàn bộ project (index = class id):

```json
["paper", "plastic", "glass", "metal", "organic"]
```

- Index tương ứng: `0: paper`, `1: plastic`, `2: glass`, `3: metal`, `4: organic`.
- Hai lớp `cardboard` và `trash` của TrashNet không nằm trong bộ nhãn huấn luyện của đề tài này.
- Mọi module (train, eval, confusion matrix, `class_names.json`, `bin_rules.py`) bắt buộc dùng đúng thứ tự mảng trên.

---

## 2. Preprocessing contract

### 2.1. Định dạng ảnh

- Input: `PIL.Image` hoặc `np.ndarray` **RGB, uint8**.
- Output cho model: `np.ndarray` float32, shape `(224, 224, 3)`, đã normalize ImageNet.
- Không dùng BGR ở bất kỳ đâu trừ khi có ghi chú rõ (OpenCV đọc BGR → phải convert RGB ngay).

### 2.2. Chuỗi tiền xử lý chuẩn (eval)

| Bước | Tham số |
|---|---|
| Resize | Giữ tỉ lệ, fit vào `224×224`, padding đen; Pillow LANCZOS |
| Sharpen | Pillow `UnsharpMask`, nhẹ: `radius=1`, `percent=50`, `threshold=3` |
| Normalize | ImageNet: `mean=[0.485,0.456,0.406]`, `std=[0.229,0.224,0.225]` |

Denoise (Gaussian/Median) và CLAHE trên L của LAB không thuộc pipeline hiện tại.
Canny chỉ là ảnh trung gian hiển thị, không phải đầu vào model.

### 2.3. Augmentation (chỉ train)

- RandomHorizontalFlip, Rotation ±20°, ColorJitter, RandomResizedCrop.
- **Không** augmentation khi eval, trừ khi bật TTA có chủ đích (ghi rõ trong issue experiment).

### 2.4. Hàm công khai trong `src/preprocessing.py`

```python
def preprocess_image(image) -> np.ndarray:
    """RGB uint8 -> float32 (224,224,3) đã normalize ImageNet."""

def preprocess_for_display(image) -> dict:
    """Trả về các ảnh trung gian để hiển thị trên app.

    Returns:
        {
          "original": np.ndarray,   # RGB uint8
          "resized": np.ndarray,
          "sharpened": np.ndarray,
          "normalized": np.ndarray,
          "canny": np.ndarray,      # uint8 grayscale
        }
    """
```

---

## 3. Evaluation contract

### 3.1. Hàm chuẩn trong `src/evaluate.py`

```python
def evaluate_predictions(
    y_true,
    y_pred,
    y_prob=None,
    inference_times_ms=None,
    class_names=None,
) -> dict:
    ...
```

### 3.2. Schema kết quả (JSON)

Mọi model (classical, CNN, transfer, improved) phải xuất **cùng schema**:

```json
{
  "model_name": "mobilenetv2_clahe",
  "dataset_version": "<git hash của splits.csv>",
  "split": "test",
  "n_samples": 310,
  "accuracy": 0.0,
  "precision_macro": 0.0,
  "recall_macro": 0.0,
  "f1_macro": 0.0,
  "precision_weighted": 0.0,
  "recall_weighted": 0.0,
  "f1_weighted": 0.0,
  "per_class": {
    "paper": {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}
  },
  "confusion_matrix": [[0]],
  "latency_ms_per_image": 0.0,
  "fps": 0.0
}
```

**Quy ước:**
- `confusion_matrix[i][j]` = số mẫu thật lớp `i`, dự đoán lớp `j`; thứ tự theo `class_names`.
- `fps = 1000 / latency_ms_per_image`.
- Lưu tại `outputs/tables/<model_name>_metrics.json` cho `test` (và `outputs/tables/val/<model_name>_metrics.json` cho `val` để không ghi đè kết quả test).

---

## 4. Model artifact contract

### 4.1. Cấu trúc thư mục

```
outputs/models/<run_name>/
├── best_model.pth
├── class_names.json
├── config.json
└── metrics.json
```

- `best_model.pth`: state_dict (khuyến nghị) hoặc checkpoint có key `state_dict`.
- `class_names.json`: mảng theo đúng thứ tự index (mục 1.3).
- `config.json`: backbone, input size, normalization, preprocessing flags, seed.
- `metrics.json`: đúng schema mục 3.2.

### 4.2. Hàm predict cho app

```python
def predict_with_intermediates(image) -> dict:
    """image: PIL.Image hoặc np.ndarray RGB uint8.

    Returns:
        {
          "pred_label": "plastic",
          "pred_index": 1,
          "confidence": 0.93,
          "probs": {
            "paper": 0.02,
            "plastic": 0.93,
            "glass": 0.02,
            "metal": 0.02,
            "organic": 0.01
          },
          "intermediates": {
              "original": np.ndarray,
              "resized": np.ndarray,
              "sharpened": np.ndarray,
              "normalized": np.ndarray,
              "canny": np.ndarray,
              "gradcam": np.ndarray | None
          },
          "latency_ms": 42.0
        }
    """
```

- `probs` phải cộng xấp xỉ 1.0.
- `intermediates` dùng cho tab "Ảnh trung gian" của Streamlit.
- `gradcam` có thể `None` nếu model không hỗ trợ.

### 4.3. Nơi đặt code

- `src/train_models.py` (B) và `src/improved_model.py` (C) đều phải export hàm `load_model(run_dir)` và `predict_with_intermediates(image)`.
- App (C) **chỉ import** các hàm này, không tự viết lại logic tiền xử lý.

---

## 5. App contract

- `app/streamlit_app.py` là entrypoint duy nhất: `streamlit run app/streamlit_app.py`.
- `app/bin_rules.py`: `get_bin_info(label) -> dict` với `{name, color, icon, instruction}` — phải hỗ trợ đủ 5 lớp (`paper`, `plastic`, `glass`, `metal`, `organic`) và có fallback an toàn cho nhãn lạ.
- `app/stats_db.py`: `log_prediction(...)`, `get_stats()`, `reset_stats()`, `export_csv()`.
- DB mặc định: `app/history.sqlite` (đã ignore trong `.gitignore`).

---

## 6. Quy trình thay đổi contract

1. Mở issue `[Decision]` hoặc PR mô tả thay đổi + lý do.
2. Tag **A + C** review (thêm **B** nếu đụng mục 3–4).
3. Cập nhật chính file này trong cùng PR.
4. Chỉ merge khi cả 2 (hoặc 3) người approve.

> Nếu chưa chốt được, giữ nguyên contract cũ và ghi `TODO` trong issue — đừng tự đổi ngầm.
