# Backlog 3 tuần — 30 GitHub Issues

> Dùng cùng với `docs/github.md` (nguyên tắc viết issue) và `docs/interface-contract.md` (hợp đồng dữ liệu/code).
> ID `W1.1`… chỉ là mã nội bộ trong tài liệu; khi tạo issue thật, GitHub sẽ cấp số `#1`, `#2`… — hãy cập nhật lại cột "Depends" cho đúng số.

---

## Cách dùng

1. Tạo **labels** trước (Settings → Labels):
   `type: data`, `type: model`, `type: app`, `type: report`, `type: infra`,
   `owner: A`, `owner: B`, `owner: C`,
   `size: XS`, `size: S`, `size: M`, `size: L`,
   `priority: P0`, `priority: P1`, `priority: P2`,
   `status: blocked`, `status: needs-review`,
   `experiment`, `bug`, `decision`.
2. Tạo **milestones**: `W1`, `W2`, `W3`, `v1.0`.
3. Tạo **Project board**: `Backlog → Ready → In Progress → Review → Done`.
4. Với mỗi mục dưới đây: New issue → chọn template `Task` (hoặc `Experiment` / `Decision`) → copy nội dung.
5. Gán milestone, labels `owner:*`, `size:*`, và điền "Depends" bằng số issue thật.

**Definition of Done chung (áp cho mọi issue code):**
- Chạy được bằng **một lệnh** ghi trong README/PR.
- Có artifact đúng thư mục (`outputs/...`).
- PR có screenshot hoặc bảng số liệu.
- 1 reviewer approve + CI xanh.
- Không commit dataset/checkpoint nặng.

---

## Bảng tổng

| ID | Issue | Owner | Size | Milestone | Depends |
|---|---|---|---|---|---|
| W1.1 | Repo workflow setup | C | S | W1 | – |
| W1.2 | Interface contract | C (A/B review) | S | W1 | – |
| W1.3 | Decision: chọn phương án dữ liệu | A | XS | W1 | – |
| W1.4 | `data_prep.py` + `splits.csv` | A | M | W1 | W1.3 |
| W1.5 | `preprocessing.py` + ảnh before/after | A | M | W1 | W1.4 |
| W1.6 | `classical_baseline.py` | B | M | W1 | W1.4 |
| W1.7 | `train_models.py` + Custom CNN | B | M | W1 | W1.4, W1.5 |
| W1.8 | MobileNetV2 first run | B | M | W1 | W1.7 |
| W1.9 | Danh mục IEEE + citation map | B | S | W1 | – |
| W1.10 | Streamlit skeleton (mock) | C | M | W1 | W1.2 |
| W1.11 | Report template + outline | C | S | W1 | – |
| W1.12 | Protocol real-world + 15–20 ảnh | C | S | W1 | – |
| W2.1 | Train ResNet50 + EfficientNetB0 | B | L | W2 | W1.8 |
| W2.2 | `evaluate.py` | A | M | W2 | W1.8 |
| W2.3 | Preprocessing ablation | A | M | W2 | W2.2 |
| W2.4 | `error_analysis.py` | B | M | W2 | W2.1 |
| W2.5 | `improved_model.py` | C | L | W2 | W2.1 |
| W2.6 | Tích hợp model thật vào app | C | M | W2 | W1.10, W2.1 |
| W2.7 | Hoàn tất real-world test set | C | S | W2 | W1.12 |
| W2.8 | Model card + đóng gói artifact | B + C | S | W2 | W2.1, W2.5 |
| W2.9 | Mid-sync + Model Freeze | All | XS | W2 | W2.1–W2.8 |
| W3.1 | `robustness_ablation.py` | C | L | W3 | W2.8 |
| W3.2 | Final figures + pseudo-code + numbering | A | M | W3 | W2.3, W3.1 |
| W3.3 | 2 bảng so sánh cuối | A | S | W3 | W2.1, W2.5, W3.1 |
| W3.4 | Draft Ch2 + Ch4 + Ch5 | B | L | W3 | W2.4, W3.3 |
| W3.5 | IEEE citation pass + plagiarism | B | S | W3 | W3.4 |
| W3.6 | Draft Ch1 + Ch6 + Ch7 | C | M | W3 | W2.6 |
| W3.7 | Ghép 8 chương + format + PDF | C | L | W3 | W3.2–W3.6 |
| W3.8 | Slide + rehearsal + 5 video | All | M | W3 | W3.7 |
| W3.9 | Điền phiếu điểm + nộp | All | S | W3 | W3.8 |

---

## Tuần 1 — Nền dữ liệu & khung chạy được

### W1.1 — Repo workflow setup
**Owner:** C · **Size:** S · **Depends:** –

**Mục tiêu:** Có hạ tầng GitHub đủ để cả nhóm làm việc thống nhất.

**AC:**
- [ ] Labels + milestones + Project board tạo đủ theo `docs/github.md`.
- [ ] `.github/ISSUE_TEMPLATE/*`, `PULL_REQUEST_TEMPLATE.md`, `CODEOWNERS` có trên `main`.
- [ ] `.gitignore` chặn `data/`, checkpoint, `*.zip`, `*.sqlite`.
- [ ] README có quickstart + cấu trúc thư mục.

---

### W1.2 — Interface contract
**Owner:** C · **Review:** A, B · **Size:** S · **Depends:** –

**Mục tiêu:** Chốt schema dữ liệu, hàm đánh giá và model artifact trước khi viết code.

**AC:**
- [ ] `docs/interface-contract.md` được merge.
- [ ] A và B comment "approved".
- [ ] Có ví dụ JSON cho `metrics.json` và cấu trúc `outputs/models/<run>/`.
- [ ] Ghi rõ thứ tự `class_names`.

---

### W1.3 — Decision: chọn phương án dữ liệu (PA1 vs PA2)
**Owner:** A · **Size:** XS · **Depends:** –

**Mục tiêu:** Chốt có bổ sung lớp `organic` hay giữ 6 lớp gốc.

**AC:**
- [ ] Issue `[Decision]` điền đủ bảng so sánh PA1/PA2.
- [ ] A ghi quyết định + lý do + ngày ở cuối issue.
- [ ] B và C confirm trong comment.
- [ ] Nếu PA1: ghi rõ nguồn `organic`, số ảnh, deadline tải (ngày 1).

> Nội dung chi tiết đã soạn sẵn tại `docs/issues/W1.3-data-plan-decision.md`.

---

### W1.4 — `data_prep.py` + `splits.csv`
**Owner:** A · **Size:** M · **Depends:** W1.3

**Mục tiêu:** Tạo tập dữ liệu sạch, tái lập được, dùng chung cho cả nhóm.

**AC:**
- [ ] `python src/data_prep.py` chạy < 2 phút, không lỗi.
- [ ] Giải nén đúng 1 nhánh, dedupe MD5, loại ảnh hỏng.
- [ ] `data/processed/splits.csv` đúng schema `filepath,label,split`.
- [ ] Tổng 2.527 ảnh (PA2) hoặc + organic (PA1), không trùng MD5.
- [ ] Stratified 70/15/15, `seed=42`, mỗi lớp lệch ≤ 1%.
- [ ] Biểu đồ `outputs/figures/class_dist.png`.

---

### W1.5 — `preprocessing.py` + ảnh before/after
**Owner:** A · **Size:** M · **Depends:** W1.4

**Mục tiêu:** Module tiền xử lý dùng chung + minh họa từng bước cho báo cáo.

**AC:**
- [ ] Resize, denoise (Gaussian/Median), CLAHE trên L của LAB, normalize ImageNet.
- [ ] Augmentation chỉ áp dụng cho train.
- [ ] `preprocess_for_display()` trả đủ 5 ảnh trung gian.
- [ ] Bộ figure before/after 5 bước trong `outputs/figures/preprocessing/`.
- [ ] Smoke test: import được, output shape `(224, 224, 3)`.

---

### W1.6 — `classical_baseline.py`
**Owner:** B · **Size:** M · **Depends:** W1.4

**Mục tiêu:** Baseline xử lý ảnh cổ điển để so sánh với deep learning.

**AC:**
- [ ] Trích HSV histogram + HOG + LBP + Canny.
- [ ] Train SVM và Random Forest trên `splits.csv`.
- [ ] Xuất metrics đúng schema `evaluate_predictions`.
- [ ] Ghi lại thời gian train + inference.

---

### W1.7 — `train_models.py` + Custom CNN
**Owner:** B · **Size:** M · **Depends:** W1.4, W1.5

**Mục tiêu:** Khung train thống nhất + baseline CNN tự xây.

**AC:**
- [ ] CLI `--model custom_cnn` chạy được trên `splits.csv`.
- [ ] Log đủ config: epochs, batch, optimizer, lr, scheduler, aug.
- [ ] Lưu checkpoint + `metrics.json`.
- [ ] Có biểu đồ Loss/Accuracy.

---

### W1.8 — MobileNetV2 first run
**Owner:** B · **Size:** M · **Depends:** W1.7

**Mục tiêu:** Có kết quả transfer learning đầu tiên để cả nhóm bám vào.

**AC:**
- [ ] Train MobileNetV2 trên Colab/Kaggle, lưu checkpoint.
- [ ] `metrics.json` đúng schema.
- [ ] Ghi chú accuracy sơ bộ + thời gian train.
- [ ] Không commit checkpoint nặng (dùng link Drive hoặc release asset).

---

### W1.9 — Danh mục IEEE + citation map
**Owner:** B · **Size:** S · **Depends:** –

**Mục tiêu:** Đủ nguồn học thuật cho toàn báo cáo.

**AC:**
- [ ] ≥ 15 tài liệu (TrashNet, ResNet, MobileNetV2, EfficientNet, CLAHE, Grad-CAM, HOG, SVM…).
- [ ] Đúng định dạng IEEE.
- [ ] Citation map: chương/mục nào dùng ref nào.
- [ ] Lưu tại `report/references.md` (hoặc `.bib`).

---

### W1.10 — Streamlit skeleton (mock predictor)
**Owner:** C · **Size:** M · **Depends:** W1.2

**Mục tiêu:** Có app chạy được trước khi có model thật.

**AC:**
- [ ] `streamlit run app/streamlit_app.py` chạy local.
- [ ] 3 trang: Predict / Intermediate / Dashboard.
- [ ] Upload + `st.camera_input` hoạt động với mock predictor.
- [ ] `bin_rules.py` + `stats_db.py` có hàm cơ bản.
- [ ] Screenshot trong PR.

---

### W1.11 — Report template + outline
**Owner:** C · **Size:** S · **Depends:** –

**Mục tiêu:** Cả nhóm viết chung một format ngay từ đầu.

**AC:**
- [ ] Template `.docx` chuẩn HCMUTE (font, lề, heading style).
- [ ] Outline 8 chương + phân trang dự kiến.
- [ ] Quy ước đánh số hình/bảng/thuật toán.
- [ ] Link template ghim trong README hoặc issue.

---

### W1.12 — Protocol real-world + 15–20 ảnh đầu
**Owner:** C · **Size:** S · **Depends:** –

**Mục tiêu:** Bắt đầu xây tập test thực địa.

**AC:**
- [ ] `data/real_world_test/README.md` mô tả protocol chụp + gán nhãn.
- [ ] ≥ 15 ảnh, đa dạng sáng/nền.
- [ ] `labels.csv` cột `filepath,label`.
- [ ] Ảnh nặng không commit — dùng link Drive nếu cần.

---

## Tuần 2 — Model chính, cải tiến, đo đạc, tích hợp

### W2.1 — Train ResNet50 + EfficientNetB0
**Owner:** B · **Size:** L · **Depends:** W1.8

**Mục tiêu:** So sánh 2–3 backbone và chọn model chính.

**AC:**
- [ ] ResNet50 và EfficientNetB0 train xong, có checkpoint.
- [ ] `metrics.json` đúng schema cho từng model.
- [ ] Bảng so sánh sơ bộ Acc/F1/FPS.
- [ ] Kết luận chọn backbone nào + lý do.

---

### W2.2 — `evaluate.py`
**Owner:** A · **Size:** M · **Depends:** W1.8

**Mục tiêu:** Một bộ đo chuẩn cho mọi model.

**AC:**
- [ ] `python src/evaluate.py --run-dir outputs/models/<run>` chạy được.
- [ ] Xuất JSON đúng schema mục 3.2 của interface contract.
- [ ] Có per-class metrics + confusion matrix + FPS.
- [ ] Vẽ Loss/Accuracy từ log train.
- [ ] Unit test nhỏ với dữ liệu giả.

---

### W2.3 — Preprocessing ablation
**Owner:** A · **Size:** M · **Depends:** W2.2

**Mục tiêu:** Đo đóng góp của CLAHE và augmentation.

**AC:**
- [ ] 3 cấu hình: Raw / +CLAHE / +Augmentation.
- [ ] Cùng backbone, cùng seed, cùng split.
- [ ] Bảng CSV trong `outputs/tables/preprocessing_ablation.csv`.
- [ ] Nhận xét ngắn: cấu hình nào tốt nhất, vì sao.

---

### W2.4 — `error_analysis.py`
**Owner:** B · **Size:** M · **Depends:** W2.1

**Mục tiêu:** Hiểu model sai ở đâu để viết Chương 5.

**AC:**
- [ ] Confusion matrix chuẩn, lưu figure.
- [ ] 10–15 ảnh đúng/sai tiêu biểu + Grad-CAM.
- [ ] Phân tích cặp dễ nhầm: `glass ↔ plastic`, `paper ↔ cardboard`.
- [ ] Note nguyên nhân (nền, ánh sáng, góc chụp).

---

### W2.5 — `improved_model.py`
**Owner:** C · **Size:** L · **Depends:** W2.1

**Mục tiêu:** Mô hình cải tiến vượt baseline có đo lường.

**AC:**
- [ ] Class-weighted CE (hoặc focal loss) cho lớp `trash`.
- [ ] Fine-tune 2 giai đoạn (freeze → unfreeze + cosine LR).
- [ ] TTA hoặc attention block (chọn 1, ghi rõ).
- [ ] Metrics so sánh trực tiếp với model gốc.
- [ ] Grad-CAM hoạt động trên model cải tiến.

---

### W2.6 — Tích hợp model thật vào app
**Owner:** C · **Size:** M · **Depends:** W1.10, W2.1

**Mục tiêu:** App chạy end-to-end với model thật, bỏ mock.

**AC:**
- [ ] Upload/camera → predict → hiển thị nhãn + confidence + top-k.
- [ ] Tab ảnh trung gian: gốc → resize/denoise → CLAHE → Canny/Grad-CAM.
- [ ] Thẻ gợi ý thùng rác lấy từ `bin_rules.py`.
- [ ] Dashboard đọc SQLite: pie + bar + reset + export CSV.
- [ ] Screenshot đầy đủ trong PR.

---

### W2.7 — Hoàn tất real-world test set
**Owner:** C · **Size:** S · **Depends:** W1.12

**Mục tiêu:** Đủ ảnh thực địa cho robustness.

**AC:**
- [ ] 30–60 ảnh, ít nhất 3 điều kiện sáng khác nhau.
- [ ] `labels.csv` đầy đủ, không ảnh thiếu nhãn.
- [ ] README ghi thiết bị chụp + bối cảnh.
- [ ] Không commit ảnh nặng nếu repo > 100 MB.

---

### W2.8 — Model card + đóng gói artifact
**Owner:** B + C · **Size:** S · **Depends:** W2.1, W2.5

**Mục tiêu:** Chuẩn hóa model để app và báo cáo dùng chung.

**AC:**
- [ ] `outputs/models/best/` có `best_model.pth`, `class_names.json`, `config.json`, `metrics.json`.
- [ ] `load_model(run_dir)` và `predict_with_intermediates(image)` chạy được.
- [ ] Model card: dataset, metric, hạn chế, cách dùng.
- [ ] Cập nhật `docs/interface-contract.md` nếu có thay đổi.

---

### W2.9 — Mid-sync + Model Freeze
**Owner:** All · **Size:** XS · **Depends:** W2.1–W2.8

**Mục tiêu:** Chốt model trước khi bước sang robustness/báo cáo.

**AC:**
- [ ] Demo chạy được trên máy từng người.
- [ ] Chốt checkpoint `best`.
- [ ] Tag `v0.2-model-freeze`.
- [ ] Ghi lại các việc còn nợ vào cột Backlog.

---

## Tuần 3 — Robustness, báo cáo, đóng gói

### W3.1 — `robustness_ablation.py`
**Owner:** C · **Size:** L · **Depends:** W2.8

**Mục tiêu:** Đo độ bền model và đóng góp từng cải tiến.

**AC:**
- [ ] 5 loại biến đổi: brightness ±40%, Gaussian noise, blur, rotate, downscale.
- [ ] Bảng kết quả theo từng mức biến đổi.
- [ ] Ablation: bật/tắt từng cải tiến (weighted loss, CLAHE, TTA, fine-tune 2 stage).
- [ ] Đánh giá trên 30–60 ảnh real-world.
- [ ] Figure + nhận xét trong `outputs/figures/robustness/`.

---

### W3.2 — Final figures + pseudo-code + numbering
**Owner:** A · **Size:** M · **Depends:** W2.3, W3.1

**Mục tiêu:** Hình/bảng/pseudo-code đạt chuẩn in.

**AC:**
- [ ] Toàn bộ figure xuất 300 DPI.
- [ ] Pseudo-code cho: CLAHE + Augmentation, train 2 giai đoạn, Grad-CAM.
- [ ] Đánh số hình/bảng/thuật toán thống nhất.
- [ ] Danh mục hình/bảng tự động.

---

### W3.3 — 2 bảng so sánh cuối
**Owner:** A · **Size:** S · **Depends:** W2.1, W2.5, W3.1

**Mục tiêu:** Bảng số liệu chính thức cho Chương 5.

**AC:**
- [ ] Bảng 1: Classical vs Custom CNN vs MobileNetV2 vs ResNet50 vs Improved.
- [ ] Bảng 2: Raw vs +CLAHE vs +Aug vs +Weighted Loss.
- [ ] Xuất CSV/Excel trong `outputs/tables/`.
- [ ] Số liệu khớp `metrics.json`, có caption.

---

### W3.4 — Draft Ch2 + Ch4 + Ch5
**Owner:** B · **Size:** L · **Depends:** W2.4, W3.3

**Mục tiêu:** Phần lý thuyết học sâu + kiến trúc + phân tích kết quả.

**AC:**
- [ ] Ch2: CNN, transfer learning, residual/inverted residual, Grad-CAM.
- [ ] Ch4: kiến trúc baseline + model chính, input/output, hyperparams.
- [ ] Ch5: bảng so sánh, confusion matrix, phân tích lỗi + Grad-CAM.
- [ ] Trích dẫn `[n]` đúng vị trí.
- [ ] Gửi C trước ngày 2 tuần 3.

---

### W3.5 — IEEE citation pass + plagiarism
**Owner:** B · **Size:** S · **Depends:** W3.4

**Mục tiêu:** Danh mục tham khảo khớp nội dung, không đạo văn.

**AC:**
- [ ] Mọi `[n]` trong bài khớp Chương 8.
- [ ] ≥ 15–20 tài liệu, đúng IEEE.
- [ ] Chạy kiểm tra đạo văn, lưu báo cáo.
- [ ] Ghi chú các đoạn cần paraphrase.

---

### W3.6 — Draft Ch1 + Ch6 + Ch7
**Owner:** C · **Size:** M · **Depends:** W2.6

**Mục tiêu:** Mở đầu, demo, kết luận.

**AC:**
- [ ] Ch1: bối cảnh, mục tiêu, phạm vi, đóng góp.
- [ ] Ch6: kiến trúc app + screenshot đầy đủ chức năng.
- [ ] Ch7: kết quả đạt được, hạn chế, hướng phát triển.
- [ ] Số liệu trong Ch7 khớp Ch5.

---

### W3.7 — Ghép 8 chương + format + PDF
**Owner:** C · **Size:** L · **Depends:** W3.2–W3.6

**Mục tiêu:** Bản báo cáo hoàn chỉnh, đúng quy định.

**AC:**
- [ ] Đủ 8 chương, ≥ 40 trang (không tính phụ lục).
- [ ] Mục lục + danh mục hình/bảng tự động.
- [ ] Format HCMUTE: font, lề, giãn dòng, header/footer.
- [ ] Xuất cả `.docx` và `.pdf`.
- [ ] Chạy checklist mục 6 của `docs/kehoach.md`.

---

### W3.8 — Slide + rehearsal + 5 video
**Owner:** All · **Size:** M · **Depends:** W3.7

**Mục tiêu:** Sẵn sàng bảo vệ và vấn đáp.

**AC:**
- [ ] Slide 15–20 trang.
- [ ] Dry run demo trực tiếp, có ảnh dự phòng offline.
- [ ] Mỗi người quay 5 video (2–4 phút/mục).
- [ ] Link video dán vào phiếu điểm.

---

### W3.9 — Điền phiếu điểm + nộp
**Owner:** All · **Size:** S · **Depends:** W3.8

**Mục tiêu:** Nộp đúng hạn, đúng phân công.

**AC:**
- [ ] Đủ 15 mục, mỗi mục đúng 1 người.
- [ ] Điểm khớp bảng cân bằng trong `docs/kehoach.md`.
- [ ] Kiểm tra công thức Excel (cột E/F) trước khi nộp.
- [ ] Nộp báo cáo + source + phiếu điểm + link video.
