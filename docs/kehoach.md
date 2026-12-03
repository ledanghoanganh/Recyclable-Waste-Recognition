# KẾ HOẠCH THỰC HIỆN ĐỒ ÁN CUỐI KỲ MÔN XỬ LÝ ẢNH SỐ

**Đề tài số 12:** Ứng dụng nhận dạng rác thải tái chế (*Recyclable Waste Recognition*)  
**Quy mô nhóm:** 3 thành viên (**A**, **B**, **C**)  
**Tài liệu căn cứ:**
- `Đề tài môn XLA_UTE.pdf` (Đề tài 12)
- `YeuCau_DoAn_XuLyAnh.pdf` (5 yêu cầu bắt buộc của đồ án)
- `Phieu_diem_Xu_ly_anh_cuoi_ky.xlsx` (Phiếu điểm 330 điểm, tối đa 40đ/mục, tối đa 100đ/SV)
- `dataset.zip` (Bộ dữ liệu *Garbage Classification Dataset* hiện có trong thư mục đồ án)

---

## 1. TỔNG QUAN ĐỀ TÀI & PHÂN TÍCH DỮ LIỆU HIỆN CÓ

### 1.1. Mục tiêu đề tài 12
- **Nhiệm vụ cốt lõi:** Phân loại ảnh rác thải (*Image Classification / Recognition*) thành các nhóm rác tái chế và không tái chế/hữu cơ.
- **Ứng dụng gợi ý:** Ứng dụng Web cho phép người dùng tải ảnh rác (hoặc chụp từ camera) $\rightarrow$ hiển thị các bước xử lý ảnh trung gian $\rightarrow$ dự đoán loại rác + độ tin cậy $\rightarrow$ **gợi ý loại thùng chứa phù hợp**.
- **Tính năng mở rộng bắt buộc theo đề tài:** **Dashboard thống kê tỷ lệ % từng loại rác đã phân loại** (theo phiên làm việc / lịch sử lưu trữ, kèm biểu đồ trực quan).

### 1.2. Kết quả khảo sát nhanh `dataset.zip` hiện có & Lưu ý quan trọng
Qua kiểm tra trực tiếp file `dataset.zip` trong thư mục làm việc (nguồn: Kaggle `asdasdasasdas/garbage-classification` — đúng link trong `Đề tài môn XLA_UTE.pdf`):
- **Định dạng & kích thước:** Ảnh màu RGB, định dạng `.jpg`, kích thước chuẩn `512 × 384`.
- **Tổng số ảnh thực tế:** **2,527 ảnh duy nhất** chia thành **6 lớp**:
  | STT | Tên lớp gốc | Số ảnh | Tỷ lệ | Nhóm thùng chứa gợi ý |
  | :-: | :--- | :-: | :-: | :--- |
  | 1 | `paper` (Giấy) | 594 | 23.5% | Thùng tái chế – Giấy |
  | 2 | `glass` (Thủy tinh) | 501 | 19.8% | Thùng tái chế – Thủy tinh |
  | 3 | `plastic` (Nhựa) | 482 | 19.1% | Thùng tái chế – Nhựa |
  | 4 | `metal` (Kim loại) | 410 | 16.2% | Thùng tái chế – Kim loại |
  | 5 | `cardboard` (Bìa carton) | 403 | 15.9% | Thùng tái chế – Giấy/Bìa |
  | 6 | `trash` (Rác hỗn hợp/khó tái chế) | 137 | 5.4% | Thùng rác thải còn lại |
- **File split có sẵn trong zip:** `one-indexed-files-notrash_train.txt` (1,768 ảnh ~70%), `val.txt` (328 ảnh ~13%), `test.txt` (431 ảnh ~17%).

> **⚠️ 2 Vấn đề kỹ thuật CẦN XỬ LÝ NGAY ở giai đoạn dữ liệu:**
> 1. **Lỗi trùng lặp thư mục trong `dataset.zip`:** File zip chứa 2 thư mục gốc chỉ khác chữ hoa/thường (`Garbage classification/...` và `garbage classification/...`), làm tổng số entry lên 5,054 ảnh (nhân đôi 2,527 ảnh). Nếu nạp trực tiếp không lọc sẽ gây **rò rỉ dữ liệu (Data Leakage)** giữa tập train và test. Cần viết script giải nén **chỉ lấy đúng 1 nhánh `Garbage classification/Garbage classification/`** và kiểm tra trùng MD5.
> 2. **Thiếu lớp `organic` (Rác hữu cơ) so với mô tả đề tài 12:** Mô tả đề tài ghi *(giấy, nhựa, thủy tinh, kim loại, hữu cơ)*, trong khi TrashNet (`dataset.zip`) có `cardboard` và `trash` nhưng không có `organic`. Nhóm chọn **1 trong 2 phương án** (khuyến nghị Phương án 1):
>    - **Phương án 1 (Khuyên dùng – Khớp 100% mô tả đề tài):** Sử dụng 2,527 ảnh từ `dataset.zip` (có thể giữ riêng `cardboard` hoặc gộp nhóm hiển thị với thùng Giấy) **và bổ sung thêm lớp `organic` (~450–500 ảnh)** từ tập dữ liệu công khai trên Kaggle (*Garbage Classification 12 classes* – lớp `biological` hoặc *Waste Classification Data* – lớp `O`) + **30–60 ảnh tự chụp thực tế** để kiểm thử thực địa. Ghi rõ nguồn, công cụ và quy trình bổ sung trong Báo cáo Chương 3.
>    - **Phương án 2 (Giữ nguyên benchmark gốc 6 lớp):** Dùng nguyên 6 lớp của `dataset.zip`, ánh xạ 5 lớp tái chế vào thùng tái chế theo vật liệu và lớp `trash` vào thùng rác thông thường; nêu rõ việc thiếu lớp hữu cơ là hạn chế của dataset và là hướng mở rộng ở Chương 5 & Chương 7.
> 3. **Mất cân bằng lớp (Class Imbalance):** Lớp `trash` chỉ có 137 ảnh (bằng ~23% lớp `paper`). Cần áp dụng **Data Augmentation mạnh hơn cho lớp thiểu số** và **Class-Weighted Cross-Entropy Loss / Focal Loss** làm một điểm cải tiến (Mục 1.4).

---

## 2. KIẾN TRÚC KỸ THUẬT & CÁCH THỰC HIỆN ĐỒ ÁN ĐẠT ĐIỂM TỐI ĐA

### 2.1. Sơ đồ Pipeline tổng thể hệ thống

```mermaid
flowchart LR
    A["Ảnh đầu vào<br/>(Upload / Camera)"] --> B["Tiền xử lý XLA<br/>Resize 224x224<br/>Khử nhiễu Gaussian/Median<br/>Cân bằng sáng CLAHE<br/>Chuẩn hóa RGB"]
    B --> C["Nhánh Baseline Cổ điển<br/>HSV Histogram + HOG/LBP<br/>+ Biên Canny → SVM/RF"]
    B --> D["Nhánh Deep Learning chính<br/>Transfer Learning<br/>MobileNetV2 / ResNet50 / EfficientNetB0<br/>+ Cải tiến Fine-tune & Weighted Loss"]
    D --> E["Giải thích & Hậu xử lý<br/>Softmax + Confidence Score<br/>Grad-CAM Heatmap<br/>Ánh xạ Thùng chứa"]
    E --> F["Ứng dụng Web Demo (Streamlit)<br/>Hiển thị ảnh trung gian<br/>Gợi ý thùng rác + Hướng dẫn<br/>Dashboard Thống kê % loại rác"]
```

### 2.2. Thiết kế 5 trụ cột kỹ thuật (đáp ứng cả `YeuCau_DoAn_XuLyAnh.pdf` và Phiếu điểm)

| Trụ cột | Nội dung triển khai cụ thể | Đáp ứng tiêu chí |
| :--- | :--- | :--- |
| **1. Dữ liệu & Tiền xử lý** | Làm sạch `dataset.zip` (chống trùng lặp), chuẩn hóa phân chia **Stratified Train / Val / Test (70% / 15% / 15%)**. Xây dựng module tiền xử lý Xử lý ảnh cổ điển: Resize (`224×224`), lọc nhiễu (Gaussian/Median), tăng cường tương phản **CLAHE trên kênh L (không gian màu LAB)** để giảm ảnh hưởng bóng đổ/ánh sáng yếu, chuẩn hóa theo chuẩn ImageNet, và Data Augmentation (Random Flip, Rotation ±20°, ColorJitter, RandomResizedCrop). Lưu lại ảnh trước/sau từng bước. | YC 1, Mục 1.1, 1.2, 2.1 |
| **2. Mô hình Baseline & Mô hình Chính** | Triển khai có hệ thống từ thấp đến cao để so sánh khoa học:<br>• **Baseline 1 (XLA cổ điển):** Trích đặc trưng màu (HSV Histogram) + kết cấu (HOG, LBP) + đặc trưng biên (Canny) $\rightarrow$ bộ phân loại SVM / Random Forest.<br>• **Baseline 2 (CNN cơ bản):** Mạng CNN 4–5 block tự xây dựng từ đầu.<br>• **Mô hình Chính (Transfer Learning):** Huấn luyện & so sánh 2–3 backbone phổ biến (**MobileNetV2**, **ResNet50**, **EfficientNetB0**). Ghi nhận đầy đủ: `epoch`, `batch_size`, `optimizer (AdamW)`, `learning_rate`, `scheduler`, biểu đồ Loss & Accuracy theo từng epoch. | YC 2, YC 5, Mục 1.3, 2.4 |
| **3. Đề xuất Cải tiến (Mục 1.4)** | Triển khai rõ ràng ít nhất **3 cải tiến đo lường được** so với mô hình Transfer Learning mặc định:<br>1. **Tiền xử lý nâng cao:** Áp dụng CLAHE (kênh L trong LAB) + tăng cường dữ liệu có chủ đích.<br>2. **Xử lý mất cân bằng lớp:** Dùng *Class-Weighted Cross-Entropy* hoặc *Label Smoothing* giúp tăng Recall/F1 của lớp thiểu số (`trash`).<br>3. **Chiến lược huấn luyện & giải thích:** Fine-tuning 2 giai đoạn (*Stage 1: đóng băng backbone huấn luyện classifier head; Stage 2: mở khóa các tầng sâu với Cosine Annealing LR*) + **Test-Time Augmentation (TTA)** hoặc tích hợp khối Attention (**SE/CBAM**) + **Grad-CAM** trực quan hóa vùng ảnh quyết định. | Mục 1.4, 2.5 |
| **4. Thực nghiệm, Đánh giá & Độ bền vững** | • **Độ đo định lượng:** Accuracy, Precision, Recall, F1-score (macro & weighted), từng lớp, và tốc độ suy luận (**ms/ảnh & FPS**).<br>• **So sánh 2 chiều (bắt buộc):** (i) Bảng so sánh giữa các mô hình (Classical vs Custom CNN vs ResNet50 vs MobileNetV2 vs Improved); (ii) Bảng so sánh giữa các cấu hình tiền xử lý (Raw vs +CLAHE vs +Augmentation vs +Weighted Loss).<br>• **Phân tích lỗi định tính:** Confusion Matrix, phân tích cặp dễ nhầm (`glass` ↔ `plastic`, `paper` ↔ `cardboard`) kèm ảnh minh họa đúng/sai và bản đồ nhiệt Grad-CAM.<br>• **Robustness & Ablation:** Kiểm thử độ bền trên ảnh bị thay đổi độ sáng (±40%), nhiễu Gaussian, làm mờ Motion/Gaussian Blur, xoay góc, giảm độ phân giải + **tập 30–60 ảnh tự chụp thực tế** ngoài môi trường thật. | YC 5, Mục 2.2, 2.3, 2.4, 2.5 |
| **5. Ứng dụng Web Demo & Mở rộng** | Xây dựng Web App bằng **Streamlit** (chạy ổn định, giao diện trực quan, dễ trình diễn trực tiếp):<br>• **Đầu vào:** Tải ảnh đơn / tải hàng loạt ảnh từ máy tính **và** chụp trực tiếp từ Webcam (`st.camera_input`).<br>• **Hiển thị ảnh trung gian (bắt buộc theo Mục 1.5):** Tab/panel hiển thị trực tiếp chuỗi: *Ảnh gốc $\rightarrow$ Ảnh Resize & Khử nhiễu $\rightarrow$ Ảnh sau CLAHE $\rightarrow$ Ảnh tách biên Canny / Bản đồ nhiệt Grad-CAM*.<br>• **Đầu ra:** Tên loại rác dự đoán, xác suất (Confidence Score + biểu đồ xác suất Top-K), **Thẻ gợi ý loại thùng chứa** (màu thùng, biểu tượng, hướng dẫn sơ chế như rửa sạch/ép dẹp trước khi bỏ).<br>• **Tính năng Mở rộng (Đề tài 12):** Lưu lịch sử dự đoán vào SQLite/CSV và hiển thị **Dashboard thống kê % từng loại rác đã phân loại** (Biểu đồ tròn Pie/Donut, biểu đồ cột số lượng, nút Reset/Xuất file CSV). | YC 4, Mục 1.5, Mở rộng Đề tài 12 |

### 2.3. Khung Báo cáo Khoa học (≥ 40 trang, chuẩn IEEE)
Tuân thủ tuyệt đối **8 chương bắt buộc** trong `YeuCau_DoAn_XuLyAnh.pdf`:
1. **Chương 1. Giới thiệu đề tài** (~4 trang): Bối cảnh môi trường & phân loại rác, mục tiêu, phạm vi, đóng góp chính, bố cục báo cáo.
2. **Chương 2. Tổng quan lý thuyết xử lý ảnh** (~8 trang): Biểu diễn ảnh số & không gian màu (RGB, HSV, LAB), lọc nhiễu không gian (Gaussian, Median), cân bằng histogram & CLAHE, phát hiện biên Canny, trích đặc trưng cổ điển (HOG, LBP), lý thuyết mạng CNN, Transfer Learning (Residual/Inverted Residual Block), Grad-CAM.
3. **Chương 3. Mô tả bài toán & Dataset** (~6 trang): Phát biểu toán học bài toán phân loại, mô tả chi tiết dataset (nguồn, kích thước `512×384`, định dạng `.jpg`, số lớp & ý nghĩa, minh chứng hình ảnh từng lớp), xử lý lỗi trùng lặp zip & bổ sung dữ liệu (nếu có), phân chia Train/Val/Test, thống kê phân bố lớp và quy trình tiền xử lý + Augmentation.
4. **Chương 4. Phương pháp đề xuất / Mô hình** (~8 trang): Sơ đồ pipeline tổng thể, thiết kế Baseline cổ điển & CNN, kiến trúc mô hình chính (lý do chọn, Input–Output, siêu tham số), các đề xuất cải tiến, **Pseudo-code chi tiết cho thuật toán tiền xử lý (CLAHE + Augmentation), thuật toán huấn luyện 2 giai đoạn và thuật toán Grad-CAM**.
5. **Chương 5. Thí nghiệm – Kết quả – So sánh** (~9 trang): Cấu hình phần cứng/phần mềm, biểu đồ Loss & Accuracy, kết quả định lượng (Accuracy, Precision, Recall, F1, FPS), **Bảng so sánh các mô hình**, **Bảng so sánh các kỹ thuật tiền xử lý**, Confusion Matrix, phân tích ảnh đúng/sai + Grad-CAM, thí nghiệm Robustness (ánh sáng, nhiễu, mờ, ảnh thực tế) & Ablation Study, phân tích nguyên nhân tốt/xấu và hạn chế của dataset.
6. **Chương 6. Demo ứng dụng** (~4 trang): Kiến trúc ứng dụng Web Streamlit, quy trình tương tác người dùng, ảnh chụp màn hình đầy đủ các chức năng (Upload, Camera, Ảnh trung gian, Gợi ý thùng chứa, Dashboard thống kê % rác).
7. **Chương 7. Kết luận & Hướng phát triển** (~2 trang): Tổng kết kết quả đạt được, hạn chế còn tồn tại, hướng phát triển (Object Detection YOLO nhận diện nhiều rác trong 1 ảnh, triển khai lên Raspberry Pi / thùng rác thông minh IoT).
8. **Chương 8. Tài liệu tham khảo (chuẩn IEEE)** (~2 trang): Tối thiểu 15–20 tài liệu khoa học, bài báo gốc (TrashNet, ResNet, MobileNetV2, EfficientNet, CLAHE, Grad-CAM, HOG, SVM…) được trích dẫn đúng vị trí `[1]`, `[2]` trong nội dung.

*(Tổng cộng dự kiến: **43–48 trang** không tính phụ lục, vượt an toàn ngưỡng tối thiểu 40 trang).*

---

## 3. PHÂN CÔNG NHIỆM VỤ ĐỒNG ĐỀU CHO 3 THÀNH VIÊN (A, B, C)

### 3.1. Nguyên tắc phân công theo `Phieu_diem_Xu_ly_anh_cuoi_ky.xlsx`
- Toàn phiếu gồm **15 nội dung** chia đều cho 3 mục lớn (Mục 1: 110đ, Mục 2: 110đ, Mục 3: 110đ $\rightarrow$ Tổng **330 điểm**).
- **Mỗi nội dung (`1.1` … `3.5`) chỉ giao cho ĐÚNG 1 sinh viên** chịu trách nhiệm chính và **tự trình bày vấn đáp / quay video vấn đáp** cho nội dung đó.
- **Trần điểm:** Tối đa **40 điểm/mục/SV** và tối đa **100 điểm tổng/SV** (nhưng điểm thang lớn hơn 100 tạo dư địa bù trừ khi mất điểm nhỏ ở một vài ý).
- **Bài toán cân bằng tối ưu cho nhóm 3 người:**
  - Số nội dung: **5 mục / người** (`A: 5`, `B: 5`, `C: 5`).
  - Tổng điểm thang gốc: **110 điểm / người** (`A: 110`, `B: 110`, `C: 110`) — **bằng nhau tuyệt đối 100%**, khớp đúng ví dụ khuyến nghị trong sheet *Hướng dẫn* của giảng viên.
  - Tổng điểm sau trần mục (≤ 40đ/mục): `A = 105đ`, `B = 110đ`, `C = 105đ` $\rightarrow$ **Cả 3 thành viên đều đạt tối đa 100/100 điểm** và đều có **5–10 điểm dư địa bù trừ**!

### 3.2. Bảng Phân công Chi tiết 15 Nội dung trên Phiếu điểm

| STT | Nội dung theo Phiếu điểm | Thang điểm | SV thực hiện | Phạm vi công việc cụ thể cho Đề tài 12 |
| :-: | :--- | :-: | :-: | :--- |
| **1** | **Giải pháp và cài đặt xử lý ảnh (110đ, ≤ 40đ/SV)** | **110** | | |
| 1.1 | Phân tích bài toán, đặc điểm ảnh đầu vào & xây dựng sơ đồ pipeline tổng thể | 20 | **A** | Khảo sát kích thước (`512×384`), kênh màu RGB/LAB/HSV, điều kiện ánh sáng/nền của dataset; thiết kế sơ đồ pipeline hoàn chỉnh từ đầu vào đến gợi ý thùng rác & thống kê %. |
| 1.2 | Cài đặt các bước tiền xử lý & tăng cường ảnh, có minh họa trước/sau & giải thích | 20 | **A** | Code module `preprocessing.py` (Resize, lọc nhiễu Gaussian/Median, CLAHE, Normalize, Data Augmentation); xuất bộ ảnh so sánh trước/sau từng bước và giải thích cơ sở toán học. |
| 1.3 | Cài đặt kỹ thuật/mô hình xử lý ảnh chính, giải thích nguyên lý & tham số | 30 | **B** | Code & huấn luyện mô hình Deep Learning chính (Transfer Learning: MobileNetV2 / ResNet50 / EfficientNetB0); giải thích kiến trúc, hàm mất mát, optimizer, learning rate, batch size, epoch. |
| 1.4 | Đề xuất & triển khai cải tiến so với phương pháp gốc | 20 | **C** | Triển khai bộ cải tiến: kết hợp tiền xử lý CLAHE + Class-Weighted Loss (xử lý mất cân bằng lớp `trash`) + Fine-tuning 2 giai đoạn (hoặc Attention/TTA) + tích hợp Grad-CAM giải thích dự đoán. |
| 1.5 | Xây dựng giao diện/chương trình demo (nạp ảnh/camera, hiển thị kết quả & ảnh trung gian) | 20 | **C** | Xây dựng Web App **Streamlit**: Upload 1/nhiều ảnh & chụp Webcam, hiển thị **ảnh trung gian từng bước xử lý**, nhãn + độ tin cậy + **gợi ý thùng chứa** + **Dashboard thống kê % từng loại rác**. |
| **2** | **Thực nghiệm và đánh giá (110đ, ≤ 40đ/SV)** | **110** | | |
| 2.1 | Xây dựng bộ dữ liệu ảnh phù hợp (nguồn, số lượng, nhãn, train/val/test, thống kê phân bố) | 20 | **A** | Lọc trùng thư mục trong `dataset.zip`, (bổ sung lớp `organic` nếu chọn PA1), kiểm tra ảnh lỗi, chia Stratified Train/Val/Test (70/15/15), vẽ biểu đồ phân bố lớp & lập bảng mô tả dataset. |
| 2.2 | Thực hiện thực nghiệm & thu thập kết quả bằng độ đo phù hợp (Acc, P, R, F1, FPS…) | 25 | **A** | Xây dựng script đánh giá chuẩn `evaluate.py` đo Accuracy, Precision, Recall, F1 (macro/weighted/per-class), thời gian suy luận (ms/ảnh, FPS), xuất biểu đồ Loss/Accuracy theo epoch. |
| 2.3 | Phân tích kết quả định lượng & định tính (Confusion Matrix, ảnh đúng/sai, nguyên nhân lỗi) | 20 | **B** | Vẽ & phân tích Ma trận nhầm lẫn (Confusion Matrix), trích xuất các ca dự đoán đúng/sai tiêu biểu kèm Grad-CAM, phân tích nguyên nhân lỗi (vd: `glass` vs `plastic`, `paper` vs `cardboard`, nền nhiễu). |
| 2.4 | So sánh với phương pháp tham chiếu (baseline cổ điển, mô hình gốc chưa cải tiến…) | 20 | **B** | Cài đặt Baseline XLA cổ điển (**HSV + HOG/LBP + Canny + SVM/RF**) và **Custom CNN**, lập 2 bảng so sánh: (1) giữa các mô hình; (2) giữa các kỹ thuật preprocessing. |
| 2.5 | Đánh giá độ bền vững & mở rộng (ánh sáng, nhiễu, mờ, góc chụp, tập ảnh ngoài, ablation) | 25 | **C** | Tạo bộ kiểm thử nhiễu/biến đổi (độ sáng, Gaussian noise, blur, xoay, giảm phân giải), thu thập & test trên 30–60 ảnh chụp rác thực tế, chạy **Ablation Study** đo đóng góp từng cải tiến. |
| **3** | **Báo cáo đồ án (110đ, ≤ 40đ/SV)** | **110** | | |
| 3.1 | Báo cáo đầy đủ các nội dung theo yêu cầu (8 chương chuẩn, ≥ 40 trang) | 25 | **C** | Tổng hợp toàn bộ báo cáo, trực tiếp viết Chương 1, Chương 6, Chương 7 và rà soát độ đầy đủ 8 chương bắt buộc cùng định mức tối thiểu 40 trang (không tính phụ lục). |
| 3.2 | Nội dung báo cáo thể hiện rõ quá trình khảo sát, xây dựng và đánh giá giải pháp | 20 | **B** | Biên tập tính liền mạch học thuật cho phần khảo sát, thiết kế mô hình & phân tích thí nghiệm (trực tiếp viết Chương 2 phần Deep Learning, Chương 4 phần mô hình chính & Chương 5 phân tích so sánh). |
| 3.3 | Hình ảnh minh họa từng bước xử lý, sơ đồ, bảng biểu, thuật toán (pseudo-code) rõ nét, đánh số | 25 | **A** | Chuẩn hóa toàn bộ hình ảnh minh họa trước/sau tiền xử lý, sơ đồ pipeline, biểu đồ, bảng biểu và viết **pseudo-code** thuật toán; đánh số & chú thích thống nhất toàn báo cáo (Danh mục hình/bảng). |
| 3.4 | Trích dẫn & tài liệu tham khảo đầy đủ, đúng chuẩn IEEE, có trích dẫn trong nội dung | 20 | **B** | Quản lý danh mục ≥ 15–20 tài liệu tham khảo đúng chuẩn **IEEE**, gắn trích dẫn `[1]`, `[2]` đầy đủ trong các chương và rà soát chống sao chép không trích dẫn. |
| 3.5 | Hình thức trình bày báo cáo đúng quy định & đảm bảo tính học thuật | 20 | **C** | Định dạng chuẩn văn bản HCMUTE (canh lề, Times New Roman, giãn dòng, header/footer, mục lục tự động), kiểm lỗi chính tả/thuật ngữ, đóng gói file Word & PDF hoàn chỉnh. |

### 3.3. Bảng Kiểm tra Độ Cân bằng Điểm số & Khối lượng

| Thành viên | Vai trò chính | Số mục vấn đáp | Mục 1 (thang / trần 40) | Mục 2 (thang / trần 40) | Mục 3 (thang / trần 40) | Tổng điểm thang | Tổng sau trần mục | Điểm tối đa (trần 100) | Dư địa bù trừ |
| :---: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **A** | Dữ liệu, Tiền xử lý, Khung Đánh giá & Trực quan Báo cáo | **5** (`1.1, 1.2, 2.1, 2.2, 3.3`) | 40 / **40** | 45 / **40** | 25 / **25** | **110đ** | 105đ | **100đ** | +5đ (và +5đ ở Mục 2) |
| **B** | Mô hình Chính, Baseline Cổ điển, Phân tích Lỗi & Lý thuyết/IEEE | **5** (`1.3, 2.3, 2.4, 3.2, 3.4`) | 30 / **30** | 40 / **40** | 40 / **40** | **110đ** | 110đ | **100đ** | +10đ |
| **C** | Cải tiến Mô hình, Robustness/Ablation, Web Demo & Hoàn thiện Báo cáo | **5** (`1.4, 1.5, 2.5, 3.1, 3.5`) | 40 / **40** | 25 / **25** | 45 / **40** | **110đ** | 105đ | **100đ** | +5đ (và +5đ ở Mục 3) |
| **Tổng** | | **15 mục** | **110đ** | **110đ** | **110đ** | **330đ** | — | **100đ/SV** | Cân bằng tối ưu |

> **⚠️ Lưu ý quan trọng khi điền file `Phieu_diem_Xu_ly_anh_cuoi_ky.xlsx`:**
> 1. Trong sheet `Cuối kỳ` hiện tại, ô công thức dòng 35–38 ở cột **E** (tiêu đề `Mục 3 (≤40)`) đang viết `=IF($B35="","",MIN(SUM(C35:D35),100))` và cột **F** (`Tổng kết`) đang viết `=COUNTIF(...)` — đây là lỗi công thức nhẹ từ file mẫu của giảng viên (thiếu hàm `SUMIF` cho vùng `$D$26:$D$30`). Nhóm **nên báo lại giảng viên hoặc kiểm tra phiên bản mới nhất** trước khi nộp, đồng thời giữ đúng phân công 15 mục như bảng trên vì đã cân bằng chuẩn xác 110đ/người theo đúng quy tắc sheet *Hướng dẫn*.
> 2. Về **cột E (`CHỮ KÝ`) vs `Link video vấn đáp`** trong sheet *Hướng dẫn*: nhóm hỏi xác nhận giảng viên hình thức vấn đáp (quay video từng mục dán link vào file hay vấn đáp trực tiếp ký tên). Dù theo hình thức nào, mỗi thành viên vẫn chuẩn bị kịch bản trình bày riêng cho đúng **5 mục** mình phụ trách.

### 3.4. Phân bổ Công bằng Khối lượng Viết Báo cáo (~45 trang)
Để tránh tình trạng người giữ mục `3.1` hoặc `3.5` phải tự viết toàn bộ 40 trang, **cả 3 thành viên cùng viết nội dung phần kỹ thuật của mình (~14–16 trang/người)**, sau đó chịu trách nhiệm kiểm duyệt & vấn đáp theo đúng mục 3.x đã phân công:

| Thành viên | Phần nội dung trực tiếp soạn thảo | Số trang dự kiến | Trách nhiệm Mục 3 trên Phiếu điểm |
| :---: | :--- | :-: | :--- |
| **A** | Chương 2 (phần XLA cổ điển: không gian màu, lọc nhiễu, CLAHE, Augmentation), Chương 3 (toàn bộ bài toán & Dataset), Chương 4 (sơ đồ pipeline & pseudo-code tiền xử lý), Chương 5 (phần độ đo & biểu đồ Loss/Acc/FPS). | ~15 trang | Chịu trách nhiệm chuẩn hóa toàn bộ hình vẽ, sơ đồ, bảng biểu, pseudo-code (**3.3**). |
| **B** | Chương 2 (phần đặc trưng cổ điển HOG/LBP/Canny, CNN & Transfer Learning), Chương 4 (kiến trúc Baseline & Mô hình chính), Chương 5 (Bảng so sánh mô hình/preprocessing, Confusion Matrix, phân tích lỗi & Grad-CAM), Chương 8 (Tài liệu tham khảo IEEE). | ~15 trang | Chịu trách nhiệm tính logic khoa học toàn bài (**3.2**) & trích dẫn IEEE (**3.4**). |
| **C** | Chương 1 (Giới thiệu đề tài), Chương 4 (phần đề xuất cải tiến & Grad-CAM), Chương 5 (phần Robustness, tập ảnh thực tế & Ablation Study), Chương 6 (Demo ứng dụng Web + Thống kê %), Chương 7 (Kết luận & hướng phát triển). | ~15 trang | Chịu trách nhiệm ghép bài đủ 8 chương ≥ 40 trang (**3.1**) & định dạng chuẩn HCMUTE (**3.5**). |

---

## 4. CẤU TRÚC THƯ MỤC DỰ ÁN (CHIA RÕ QUYỀN CODE ĐỂ KHÔNG XUNG ĐỘT)

Nhóm tạo 1 repository GitHub chung với cấu trúc thư mục tách bạch theo thành viên:

```text
recyclable-waste-recognition/
├── data/
│   ├── raw/                     # (A) Giải nén sạch từ dataset.zip (đã loại bỏ thư mục trùng)
│   ├── processed/               # (A) Chia train/val/test cố định (lưu file splits.csv)
│   └── real_world_test/         # (C) 30–60 ảnh rác tự chụp thực tế để test độ bền
├── src/
│   ├── data_prep.py             # (A) Giải nén lọc trùng, thống kê lớp, chia stratified split
│   ├── preprocessing.py         # (A) Resize, Gaussian/Median, CLAHE (LAB), Normalize, Augmentation
│   ├── evaluate.py              # (A) Tính Acc/P/R/F1/FPS, vẽ Loss/Acc & lưu metrics JSON/CSV
│   ├── classical_baseline.py    # (B) Trích HSV + HOG + LBP + Canny → huấn luyện SVM/RF
│   ├── train_models.py          # (B) Huấn luyện Custom CNN, MobileNetV2, ResNet50, EfficientNetB0
│   ├── error_analysis.py        # (B) Confusion Matrix, xuất ảnh đúng/sai tiêu biểu
│   ├── improved_model.py        # (C) Weighted Loss, Fine-tune 2 giai đoạn, Attention/TTA, Grad-CAM
│   └── robustness_ablation.py   # (C) Script tạo nhiễu/sáng/mờ/xoay & chạy Ablation Study
├── app/
│   ├── streamlit_app.py         # (C) Web Demo: Upload, Camera, Ảnh trung gian, Gợi ý thùng rác
│   ├── bin_rules.py             # (C) Bảng ánh xạ nhãn → loại thùng chứa + hướng dẫn xử lý
│   └── stats_db.py              # (C) Lưu lịch sử phân loại & tính thống kê % từng loại rác
├── notebooks/                   # Notebook chạy train trên Google Colab / Kaggle GPU
├── outputs/
│   ├── models/                  # Lưu trọng số mô hình tốt nhất (.pth / .h5)
│   ├── figures/                 # (A tổng hợp) Toàn bộ biểu đồ, ảnh trước/sau, Grad-CAM cho báo cáo
│   └── tables/                  # File CSV/Excel kết quả thực nghiệm để đưa vào báo cáo
├── report/                      # File Word báo cáo chuẩn HCMUTE + file Excel Phiếu điểm
├── requirements.txt
└── README.md
```

**Giao ước chung (Interface Contract) để 3 người ghép code mượt mà:**
1. **A** chốt file `splits.csv` (cột: `filepath, label, split`) và module `preprocessing.py` ngay cuối Tuần 1 để **B** và **C** dùng chung 100% cùng một tập train/val/test (tránh lệch kết quả khi so sánh).
2. **A** cung cấp hàm `evaluate_predictions(y_true, y_pred, y_prob, inference_times)` trong `evaluate.py` để **B** (baseline & model chính) và **C** (model cải tiến & robustness) xuất ra cùng một định dạng kết quả.
3. **B** và **C** thống nhất chuẩn lưu mô hình (`best_model.pth` kèm `class_names.json` và hàm `predict_with_intermediates(image)`) để **C** tích hợp trực tiếp vào `streamlit_app.py`.

---

## 5. LỘ TRÌNH THỰC HIỆN CHI TIẾT (KẾ HOẠCH 6 TUẦN)

*(Nếu thời gian còn lại ngắn hơn, ví dụ 4 tuần, gộp Tuần 1–2 thành Tuần 1 và rút ngắn Tuần 5–6).*

### Tuần 1: Khởi động, Làm sạch Dữ liệu & Tiền xử lý
- **Mục tiêu chung:** Chốt phương án dữ liệu (6 lớp gốc hay + lớp `organic`), dựng repo GitHub, hoàn thành bộ dữ liệu sạch và pipeline tiền xử lý.
- **Thành viên A:**
  - Viết `data_prep.py` giải nén `dataset.zip` lọc bỏ thư mục trùng lặp, kiểm tra ảnh hỏng/trùng MD5.
  - Bổ sung dữ liệu lớp `organic` (nếu chọn PA1), tạo file `splits.csv` (70/15/15 stratified) và biểu đồ phân bố lớp (**2.1**).
  - Cài đặt `preprocessing.py` (Resize, lọc nhiễu, CLAHE, Augmentation), xuất bộ ảnh minh họa trước/sau (**1.2**) và vẽ sơ đồ pipeline tổng thể (**1.1**).
- **Thành viên B:**
  - Nghiên cứu lý thuyết & cài đặt khung **Classical Baseline** (`HSV + HOG + LBP + Canny + SVM/RF`) sẵn sàng chạy ngay khi A đẩy `splits.csv` (**2.4**).
  - Thu thập ≥ 15 tài liệu khoa học chuẩn IEEE cho đề tài (**3.4**).
- **Thành viên C:**
  - Thiết kế wireframe giao diện Web Streamlit (trang Dự đoán + Ảnh trung gian + Gợi ý thùng rác + trang Thống kê %).
  - Dựng khung `app/streamlit_app.py`, `bin_rules.py`, `stats_db.py` chạy thử với dự đoán giả lập (**1.5**).
  - Tạo template file Word báo cáo chuẩn định dạng HCMUTE (canh lề, font, style đề mục tự động) để cả nhóm dùng chung (**3.5**).
- **Mốc đồng bộ cuối Tuần 1:** A push `splits.csv` + `preprocessing.py`; cả nhóm thống nhất template báo cáo và cấu hình thư mục.

### Tuần 2: Huấn luyện Baseline & Mô hình Chính
- **Mục tiêu chung:** Có đầy đủ kết quả chạy thử nghiệm đầu tiên của Baseline cổ điển, Custom CNN và các mô hình Transfer Learning.
- **Thành viên A:**
  - Hoàn thiện `evaluate.py` (tính Accuracy, Precision, Recall, F1, FPS, xuất biểu đồ Loss/Accuracy) (**2.2**).
  - Thử nghiệm so sánh các cấu hình tiền xử lý (Raw vs +CLAHE vs +Augmentation) trên cùng 1 kiến trúc chuẩn để lấy dữ liệu cho bảng so sánh preprocessing.
- **Thành viên B:**
  - Chạy hoàn chỉnh **Baseline cổ điển** (SVM/RF) và **Custom CNN** trên `splits.csv` (**2.4**).
  - Huấn luyện **2–3 mô hình Transfer Learning chính** (MobileNetV2, ResNet50, EfficientNetB0) trên Google Colab/Kaggle GPU, lưu checkpoint và log huấn luyện (**1.3**).
- **Thành viên C:**
  - Chụp thu thập **30–60 ảnh rác thực tế** (nhiều điều kiện sáng/nền khác nhau) và gán nhãn chuẩn làm tập `real_world_test`.
  - Nghiên cứu và lập trình thử nghiệm nhánh cải tiến (`improved_model.py`: Weighted Cross-Entropy, Fine-tuning 2 giai đoạn, Grad-CAM) (**1.4**).
- **Mốc đồng bộ cuối Tuần 2:** B bàn giao bảng kết quả bước đầu & trọng số mô hình chính tốt nhất cho A đánh giá và C phát triển cải tiến.

### Tuần 3: Tối ưu Cải tiến, Đánh giá Chuyên sâu & Tích hợp Web Demo
- **Mục tiêu chung:** Hoàn tất mô hình cải tiến vượt trội hơn mô hình gốc, chạy đủ thực nghiệm đánh giá và tích hợp xong Web App chạy thật.
- **Thành viên A:**
  - Chạy bộ đo `evaluate.py` đồng bộ cho toàn bộ mô hình (Classical, Custom CNN, MobileNetV2, ResNet50, EfficientNetB0, Mô hình cải tiến) $\rightarrow$ xuất đầy đủ bảng số liệu & biểu đồ Loss/Acc/FPS chuẩn nét cao (**2.2**).
- **Thành viên B:**
  - Chạy `error_analysis.py`: xuất **Confusion Matrix**, chọn lọc 10–15 ảnh dự đoán đúng & sai tiêu biểu kèm bản đồ nhiệt Grad-CAM, viết phân tích sâu nguyên nhân lỗi (**2.3**).
  - Hoàn thiện 2 bảng so sánh chính: (1) So sánh các mô hình; (2) So sánh các kỹ thuật preprocessing (**2.4**).
- **Thành viên C:**
  - Huấn luyện hoàn chỉnh mô hình cải tiến (**1.4**), chạy **Ablation Study** (tắt từng cải tiến để đo đóng góp) và **Kiểm thử độ bền vững** (sáng/tối, nhiễu, mờ, xoay, giảm phân giải, tập ảnh thực tế) (**2.5**).
  - Tích hợp mô hình tốt nhất + hàm xuất ảnh trung gian + Grad-CAM vào **Web Streamlit**, hoàn thiện **Dashboard thống kê % loại rác** (**1.5**).
- **Mốc đồng bộ cuối Tuần 3:** Chốt đóng băng code & trọng số mô hình (`Model Freeze`); cả nhóm test chéo Web App trên máy nhau.

### Tuần 4: Viết Bản thảo Báo cáo (Đạt ≥ 40 trang)
- **Mục tiêu chung:** Hoàn thành 100% bản thảo 8 chương báo cáo khoa học.
- **Thành viên A:** Viết xong phần Lý thuyết XLA cổ điển (Ch.2), toàn bộ Chương 3 (Bài toán & Dataset), Pipeline & Pseudo-code tiền xử lý (Ch.4), Độ đo & Biểu đồ (Ch.5). Xuất toàn bộ hình/bảng độ phân giải cao (300 DPI) vào `outputs/figures/` (**3.3**).
- **Thành viên B:** Viết xong phần Lý thuyết Học sâu (Ch.2), Kiến trúc mô hình chính & Baseline (Ch.4), Phân tích so sánh & Confusion Matrix/Lỗi (Ch.5), hoàn thiện danh mục Tài liệu tham khảo chuẩn **IEEE** (**3.2, 3.4**).
- **Thành viên C:** Viết Chương 1 (Giới thiệu), phần Cải tiến (Ch.4), Robustness & Ablation (Ch.5), Chương 6 (Demo ứng dụng kèm ảnh chụp màn hình đầy đủ), Chương 7 (Kết luận & Hướng phát triển) (**3.1**).
- **Mốc đồng bộ cuối Tuần 4:** Ghép 3 phần vào 1 file Word duy nhất, kiểm tra tổng số trang (phải ≥ 40 trang không tính phụ lục).

### Tuần 5: Biên tập Báo cáo, Chuẩn hóa Học thuật & Kiểm thử Toàn diện
- **Mục tiêu chung:** Nâng chất lượng báo cáo lên chuẩn khoa học và đảm bảo demo không lỗi khi bảo vệ.
- **Thành viên A:** Rà soát đánh số toàn bộ Hình, Bảng, Thuật toán (Pseudo-code), kiểm tra chú thích nguồn hình ảnh & tính rõ nét (**3.3**).
- **Thành viên B:** Đọc duyệt mạch logic toàn bài (khảo sát $\rightarrow$ xây dựng $\rightarrow$ đánh giá), kiểm tra mọi trích dẫn trong nội dung khớp với Chương 8 chuẩn IEEE, rà soát chống đạo văn (**3.2, 3.4**).
- **Thành viên C:** Căn chỉnh toàn bộ hình thức chuẩn quy định HCMUTE (mục lục tự động, danh mục hình/bảng, canh lề, font, ngắt trang), xuất bản PDF & Word (**3.1, 3.5**); kiểm thử kịch bản demo với 10 ảnh thực tế + camera.

### Tuần 6: Quay Video Vấn đáp, Điền Phiếu điểm & Tổng duyệt Bảo vệ
- **Cả nhóm (A, B, C):**
  - Điền đầy đủ thông tin vào file `Phieu_diem_Xu_ly_anh_cuoi_ky.xlsx` đúng bảng phân công 15 mục.
  - Mỗi thành viên tự quay **video vấn đáp** (hoặc chuẩn bị slide/kịch bản trình bày trực tiếp) cho đúng **5 mục** của mình (mỗi mục 2–4 phút: trình bày ngắn gọn nguyên lý, mở trực tiếp code/biểu đồ/demo chứng minh, không đọc thuộc lòng slide).
  - Làm slide thuyết trình chung (~15–20 slide) và tổng duyệt chạy thử demo trực tiếp (kèm ảnh dự phòng offline phòng trường hợp không có mạng/lỗi camera).

---

## 6. CHECKLIST KIỂM TRA TRƯỚC KHI NỘP ĐỒ ÁN

### A. Kiểm tra theo `YeuCau_DoAn_XuLyAnh.pdf`
- [ ] Có minh chứng hình ảnh của dataset (ảnh mẫu từng lớp + bảng thông số `512×384`, `.jpg`, số lớp, tỷ lệ train/val/test).
- [ ] Có mô tả rõ lý do chọn mô hình, Input–Output, sơ đồ pipeline; có biểu đồ Loss & Accuracy và đầy đủ siêu tham số (`epoch`, `batch_size`, `optimizer`, `learning_rate`).
- [ ] Báo cáo đủ **8 mục bắt buộc**, dài **≥ 40 trang** (không tính phụ lục), có hình minh họa quá trình xử lý, có **pseudo-code**, tài liệu tham khảo đúng chuẩn **IEEE**, không copy không trích dẫn.
- [ ] Ứng dụng Web Streamlit chạy ổn định: nạp được ảnh từ máy & camera, chạy toàn bộ pipeline, hiển thị ảnh trung gian + nhãn + xác suất + gợi ý thùng chứa + **thống kê % từng loại rác**.
- [ ] Có đủ độ đo Classification (`Accuracy`, `Precision`, `Recall`, `F1-score`, `FPS`), có **2 bảng so sánh** (giữa các mô hình & giữa các kỹ thuật preprocessing), phân tích nguyên nhân tốt/xấu, lỗi thường gặp, hạn chế dataset và hướng cải thiện.

### B. Kiểm tra theo `Phieu_diem_Xu_ly_anh_cuoi_ky.xlsx`
- [ ] Đủ cả 15 nội dung (`1.1` → `3.5`), mỗi nội dung gán cho **đúng 1 sinh viên**.
- [ ] Không thành viên nào bị dưới 80 điểm tổng; cả 3 thành viên A, B, C đều có **110 điểm thang** và đạt tối đa **100 điểm** sau trần mục.
- [ ] Mỗi thành viên nắm vững code, công thức và kết quả của đúng 5 mục mình phụ trách để trả lời vấn đáp tự tin (và hiểu tổng quan toàn đồ án để trả lời câu hỏi liên kết).
