# Kế hoạch phân công công việc qua GitHub Issues (3 tuần)

> Tài liệu dành cho thành viên **C** (vai trò integrator) khi setup repository và điều phối 3 thành viên A/B/C trong 3 tuần cuối.

---

## Trả lời thẳng câu hỏi "chi tiết hay chung chung"

**Không nên chọn một trong hai — nên chia làm 3 tầng:**

| Tầng | Độ chi tiết | Ví dụ |
|---|---|---|
| **Milestone / Epic** | Chung | "Tuần 1: Dữ liệu sạch + khung chạy được" |
| **Issue** | Vừa — *deliverable*, 0.5–2 ngày | "`data_prep.py`: giải nén sạch, dedupe MD5, xuất `splits.csv` + biểu đồ phân bố" |
| **Checklist trong issue** | Chi tiết | `- [ ] loại ảnh hỏng`, `- [ ] seed=42`, `- [ ] tỷ lệ 70/15/15 ±1%` |

**Quy tắc thực dụng:**
- Nếu issue **không demo được trong 5 phút** ở buổi sync → quá chung, phải tách.
- Nếu issue **không tạo ra file/PR/artifact** → quá vụn, gộp vào checklist.
- Ước lượng **> 2 ngày → tách**; **< 2 giờ → gộp**.
- Mỗi người **3–4 issue/tuần** là vừa (5–6 nếu nhiều việc nhỏ).
- Viết **Acceptance Criteria** (kết quả bàn giao), **không viết step-by-step cách làm** — vì đang điều phối sinh viên, không phải micro-manage. Cái cần chặt là **input/output/interface**, không phải implementation.

**Ví dụ cùng một việc:**

| Quá chung | Quá vụn | Vừa đủ |
|---|---|---|
| "Làm tiền xử lý" | "Viết hàm `cv2.resize`" | "`preprocessing.py`: 4 bước + augmentation, có hình before/after, chạy được trên `splits.csv`, có smoke test" |
| "Làm web app" | "Tạo nút Upload" | "Streamlit chạy được với mock model: 3 trang, upload + camera, có screenshot trong PR" |
| "Train model" | "Đổi learning rate" | "MobileNetV2 chạy xong trên `splits.csv`, có checkpoint + `metrics.json` + log config" |

---

## 1. Setup GitHub trước khi tạo issue (nên làm trong 0.5 ngày)

Repo hiện tại mới có skeleton, `requirements.txt` đang rỗng, `.gitignore` là mẫu Python chuẩn **chưa chặn `data/` và `outputs/models/`** — nếu không sửa, ai push dataset/checkpoint sẽ làm repo phình rất nhanh.

### 1.1. Milestones (3 milestone + 1 release)
- `W1 — Data & Skeleton` (cuối tuần 1)
- `W2 — Models & Integration` (cuối tuần 2)
- `W3 — Robustness & Report` (cuối tuần 3)
- `v1.0 — Submission`

### 1.2. Labels
```
type: data | model | app | report | infra
owner: A | B | C
size: XS | S | M | L        (XS<2h, S~0.5d, M~1d, L~2d)
priority: P0 | P1 | P2
status: blocked | needs-review
experiment                   (riêng cho các lần train lớn)
```

### 1.3. GitHub Project (Board)
Cột: `Backlog → Ready → In Progress → Review → Done`
Custom fields: `Owner`, `Week`, `Size`, `Area`.

### 1.4. Quy tắc branch/PR (ghi vào `CONTRIBUTING.md`)
- 1 issue = 1 branch: `feat/12-preprocessing-clahe`
- PR description có `Closes #12`
- 1 reviewer bắt buộc, CI xanh, **squash merge**
- PR ≤ ~400 dòng thay đổi (mềm)

### 1.5. `CODEOWNERS`
```
/src/data_prep.py        @A
/src/preprocessing.py    @A
/src/evaluate.py         @A
/src/classical_baseline.py @B
/src/train_models.py     @B
/src/error_analysis.py   @B
/src/improved_model.py   @C
/src/robustness_ablation.py @C
/app/                    @C
/report/                 @C
```

### 1.6. Issue "interface contract" — quan trọng nhất tuần 1
Tạo `docs/interface-contract.md` chốt trước:
- Schema `splits.csv`: `filepath,label,split`
- Signature `evaluate_predictions(y_true, y_pred, y_prob, inference_times)`
- Chuẩn model artifact: `best_model.pth` + `class_names.json` + `predict_with_intermediates(image)`
- Quy ước thư mục output: `outputs/models`, `outputs/figures`, `outputs/tables`

Có file này thì A/B/C mới ghép code mà không lệch kết quả.

---

## 2. Backlog 3 tuần (30 issue)

**Quy ước size:** XS < 2h · S ~0.5 ngày · M ~1 ngày · L ~2 ngày.

### Tuần 1 — Nền dữ liệu & khung chạy được
> Mục tiêu: A chốt `splits.csv` + `preprocessing.py`; B có baseline cổ điển + 1 model chạy; C có app mock + template báo cáo.

| ID | Issue | Owner | Size | Phụ thuộc |
|---|---|---|---|---|
| W1.1 | Repo workflow: labels, milestones, templates, board, CODEOWNERS, sửa `.gitignore` (chặn `data/`, `*.pth`, `*.zip`, `*.sqlite`) | C | S | – |
| W1.2 | `docs/interface-contract.md` (splits schema, eval signature, model artifact) | C, A/B review | S | – |
| W1.3 | **Chốt phương án dữ liệu**: 6 lớp gốc (PA2) hay + `organic` (PA1) — ghi decision note | A | XS | – |
| W1.4 | `data_prep.py`: giải nén 1 nhánh, dedupe MD5, stratified 70/15/15, chart phân bố | A | M | W1.3 |
| W1.5 | `preprocessing.py`: resize/denoise/CLAHE/normalize/augment + ảnh before/after | A | M | W1.4 |
| W1.6 | `classical_baseline.py`: HSV + HOG/LBP + Canny → SVM/RF, xuất metrics | B | M | W1.4 |
| W1.7 | `train_models.py` + Custom CNN, log config + checkpoint | B | M | W1.4, W1.5 |
| W1.8 | MobileNetV2 first run (Colab/Kaggle) + lưu checkpoint/log | B | M | W1.7 |
| W1.9 | Danh mục 15–20 tài liệu IEEE + citation map | B | S | – |
| W1.10 | Streamlit skeleton với **mock predictor**: 3 trang (Predict / Intermediate / Dashboard) + `bin_rules.py` + `stats_db.py` | C | M | W1.2 |
| W1.11 | Template Word HCMUTE + outline 8 chương + quy ước đánh số hình/bảng | C | S | – |
| W1.12 | Protocol test thực tế + chụp 15–20 ảnh đầu tiên | C | S | – |

**Mốc cuối tuần 1:** A push `splits.csv` + `preprocessing.py`; cả nhóm review W1.2; board không còn issue `P0` ở Backlog.

### Tuần 2 — Model chính, cải tiến, đo đạc, tích hợp
> Mục tiêu: có model tốt nhất, có số liệu so sánh, app chạy model thật.

| ID | Issue | Owner | Size | Phụ thuộc |
|---|---|---|---|---|
| W2.1 | Train ResNet50 + EfficientNetB0, so sánh và chọn best | B | L | W1.8 |
| W2.2 | `evaluate.py`: Acc/P/R/F1 (macro/weighted/per-class) + FPS + JSON/CSV + plot Loss/Acc | A | M | W1.8 |
| W2.3 | Preprocessing ablation: Raw vs +CLAHE vs +Augmentation (cùng 1 backbone) | A | M | W2.2 |
| W2.4 | `error_analysis.py`: Confusion Matrix + 10–15 ảnh đúng/sai + Grad-CAM + note nguyên nhân | B | M | W2.1 |
| W2.5 | `improved_model.py`: weighted CE + fine-tune 2 giai đoạn + TTA (hoặc attention) + Grad-CAM | C | L | W2.1 |
| W2.6 | Tích hợp model thật vào Streamlit: ảnh trung gian + Grad-CAM + dashboard đọc SQLite | C | M | W1.10, W2.1 |
| W2.7 | Hoàn tất 30–60 ảnh real-world + `labels.csv` | C | S | W1.12 |
| W2.8 | Model card + đóng gói `best_model.pth` / `class_names.json` / `predict_with_intermediates` | B + C | S | W2.1, W2.5 |
| W2.9 | **Mid-sync + Model Freeze**: chốt checkpoint, demo chạy được trên máy nhau | All | XS | W2.1–W2.8 |

### Tuần 3 — Robustness, báo cáo, đóng gói
> Mục tiêu: đủ số liệu, đủ 8 chương ≥ 40 trang, demo không lỗi.

| ID | Issue | Owner | Size | Phụ thuộc |
|---|---|---|---|---|
| W3.1 | `robustness_ablation.py`: brightness/noise/blur/rotate/downscale + ablation + real-world eval | C | L | W2.8 |
| W3.2 | Final figures 300 DPI + pseudo-code + rà soát đánh số toàn bài | A | M | W2.3, W3.1 |
| W3.3 | 2 bảng so sánh cuối: (1) giữa các model, (2) giữa các preprocessing → CSV/Excel + caption | A | S | W2.1, W2.5, W3.1 |
| W3.4 | Draft Ch2 (DL) + Ch4 (kiến trúc) + Ch5 (phân tích so sánh/lỗi) | B | L | W2.4, W3.3 |
| W3.5 | Rà soát trích dẫn IEEE khớp nội dung + kiểm tra đạo văn | B | S | W3.4 |
| W3.6 | Draft Ch1 + Ch6 (demo, dùng screenshot W2.6) + Ch7 | C | M | W2.6 |
| W3.7 | Ghép 8 chương + format HCMUTE + xuất Word/PDF (≥ 40 trang) | C | L | W3.2–W3.6 |
| W3.8 | Slide + tổng duyệt demo + ảnh dự phòng + quay 5 video vấn đáp | All | M | W3.7 |
| W3.9 | Điền phiếu điểm + nộp | All | S | W3.8 |

**Mốc chốt:**
- Cuối W1: **Interface Freeze**
- Cuối W2: **Model Freeze**
- Ngày 4 W3: **Content Freeze** (không thêm số liệu mới)
- Trước demo: **Code Freeze**

---

## 3. Mẫu issue + Acceptance Criteria

### Mẫu chung (`.github/ISSUE_TEMPLATE/task.md`)
```markdown
## Mục tiêu
## In scope / Out of scope
## Acceptance Criteria
- [ ] ...
## Artifacts (file/thư mục cần có)
## Dependencies
Blocked by #
## Notes
```

### Ví dụ 1 — Issue dữ liệu (W1.4)
```markdown
## Mục tiêu
Tạo splits.csv sạch, tái lập được, dùng chung cho A/B/C.

## In scope
- Giải nén đúng 1 nhánh "Garbage classification/Garbage classification/"
- Dedupe MD5, loại ảnh hỏng
- Stratified 70/15/15, seed=42

## Out of scope
- Augmentation (thuộc W1.5)
- Lớp organic (chờ W1.3)

## Acceptance Criteria
- [ ] `python src/data_prep.py` chạy < 2 phút, không lỗi
- [ ] `data/processed/splits.csv` đúng cột `filepath,label,split`
- [ ] Tổng 2.527 ảnh, không còn MD5 trùng
- [ ] Mỗi lớp lệch tỷ lệ split ≤ 1%
- [ ] Biểu đồ `outputs/figures/class_dist.png`
- [ ] PR có screenshot + bảng số liệu tóm tắt
```

### Ví dụ 2 — Issue model (W2.1)
```markdown
## Acceptance Criteria
- [ ] `python src/train_models.py --model resnet50` chạy được trên splits.csv
- [ ] Log đủ: epochs, batch_size, optimizer, lr, scheduler, aug
- [ ] Checkpoint + `metrics.json` trong `outputs/`
- [ ] Bảng Acc / Precision / Recall / F1-macro
- [ ] Không commit dataset/checkpoint nặng (dùng .gitignore hoặc link Drive)
```

### Ví dụ 3 — Issue app (W2.6)
```markdown
## Acceptance Criteria
- [ ] `streamlit run app/streamlit_app.py` chạy local
- [ ] Upload + `st.camera_input` hoạt động
- [ ] Hiển thị 4 ảnh trung gian: gốc → resize/denoise → CLAHE → Canny/Grad-CAM
- [ ] Dự đoán + confidence + top-k + thẻ gợi ý thùng rác
- [ ] Dashboard: pie + bar + reset + export CSV, đọc từ SQLite
- [ ] Có screenshot trong PR
```

### Mẹo: dùng issue cho "experiment"
Mỗi lần train lớn tạo 1 issue label `experiment`, đóng lại bằng metrics + config + link checkpoint. Khi viết Chương 5, chỉ cần mở các issue này — không phải lục notebook. Đây là cách biến GitHub thành **experiment log** miễn phí.

---

## 4. Lưu ý riêng cho C (integrator)

C đang giữ 5 mục nhưng khối lượng thực tế nặng nhất: **41% là tổng hợp/format báo cáo**, cộng app + cải tiến + robustness. Vài nguyên tắc để không bị ngộp:

1. **Front-load việc code**: làm W1.10 (app skeleton) và W2.5 (improved model) sớm, đừng để tích hợp app sang tuần 3.
2. **Viết Chương 6 ngay sau W2.6** — lúc còn screenshot và luồng demo mới, viết rất nhanh.
3. **Ch1/Ch7 viết sau cùng** vì phụ thuộc kết quả; đừng viết trước rồi sửa lại.
4. **Đặt deadline cứng cho A/B gửi chapter draft**: hết ngày 2 tuần 3. Nếu không, W3.7 (ghép bài) sẽ vỡ.
5. **Tạo "handoff issue"** cho các điểm bàn giao: A giao `splits.csv`, B giao checkpoint, B/C giao model card. Issue handoff có `blocked` label giúp thấy ngay ai đang chặn ai.
6. **Đừng tự viết hết báo cáo**: C giữ vai trò biên tập/ghép bài, còn nội dung kỹ thuật mỗi người tự viết như mục 3.4 của kế hoạch.
7. **Giữ 1 ngày buffer** ở tuần 3 cho sự cố demo/format.

---

## 5. 3 tuần thì nên cắt gì?

Kế hoạch gốc là 6 tuần, nên cần giảm scope có chủ đích:

**Nên cắt / giảm:**
- 3 backbone → **2** (MobileNetV2 + ResNet50), EfficientNetB0 chỉ nếu còn thời gian.
- Attention (SE/CBAM) → chỉ dùng **TTA**, đơn giản và dễ đo hơn.
- Real-world test → **30 ảnh** thay vì 60.
- Lớp `organic` (PA1) → chỉ chọn nếu tải được dữ liệu **trong ngày 1**; nếu không, dùng PA2 (6 lớp) và ghi là hướng mở rộng.

**Không nên cắt:**
- Pipeline tiền xử lý + ảnh before/after
- Baseline cổ điển + Custom CNN (để có bảng so sánh)
- `evaluate.py` + Confusion Matrix + Grad-CAM
- Dashboard thống kê % (yêu cầu mở rộng của đề tài 12)
- Đủ 8 chương + IEEE + ≥ 40 trang

---

## 6. Bước tiếp theo

Các artifact nên tạo trong repo:
- `.github/ISSUE_TEMPLATE/task.md`, `experiment.md`, `bug.md`
- `.github/PULL_REQUEST_TEMPLATE.md`
- `.github/CODEOWNERS` (placeholder username)
- `docs/interface-contract.md`
- `docs/backlog.md` chứa đúng 30 issue ở trên (để copy sang GitHub)
- Sửa `.gitignore` chặn `data/`, `outputs/models/*.pth`, `*.zip`, `*.sqlite`
- `requirements.txt` khung (torch, torchvision, streamlit, scikit-learn, opencv-python, albumentations, matplotlib, seaborn, pandas, pillow)
