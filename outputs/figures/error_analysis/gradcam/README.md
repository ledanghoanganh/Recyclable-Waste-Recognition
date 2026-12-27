# ResNet50 — 12 ví dụ Grad-CAM trên validation

Xem `overview.png` để xem nhanh toàn bộ ví dụ. Các hình riêng xuất ở 300 DPI,
gồm ảnh gốc, ảnh đầu vào sau resize/padding/làm nét và ảnh phủ Grad-CAM.
`examples.json` ghi đường dẫn ảnh, nhãn thật, dự đoán, confidence, lý do chọn
và lớp đích. Các tệp `*_heatmap.npy` lưu heatmap 224 × 224 trước khi phủ màu.

## Chọn mẫu

- 5 ảnh dự đoán đúng: ảnh có confidence cao nhất của từng lớp.
- 3 ảnh glass → plastic, 1 ảnh plastic → glass: ưu tiên confidence cao.
- 3 lỗi khác, mỗi cặp một ảnh: metal → glass, organic → paper, paper → organic.

Đây là bộ minh họa được chọn có chủ đích, không phải mẫu ngẫu nhiên và không
dùng để ước lượng accuracy. Toàn bộ validation có 279/305 ảnh đúng (91,48%).

## Phương pháp và cách đọc

Dùng `pytorch-grad-cam`, lớp đích `model.layer4[-1]` của ResNet50. Gradient được
tính theo **logit của lớp dự đoán**, trước softmax. Bật gradient cho tensor đầu
vào vì backbone đã được freeze. Model ở chế độ eval, không cập nhật trọng số.
Heatmap được phủ lên ảnh đầu vào 224 × 224, giữ đúng vị trí padding.

Đỏ/vàng là vùng có giá trị Grad-CAM cao hơn trong cùng ảnh. Mỗi heatmap được
chuẩn hóa riêng về [0, 1]; không so sánh mức đỏ giữa các ảnh như confidence.
Độ phân giải đặc trưng cuối thấp nên vùng màu có thể lan sang nền/padding.
Heatmap không chứng minh quan hệ nhân quả hay giải thích đầy đủ quyết định.

## Quan sát ban đầu

- #06–#08 (glass → plastic): vùng nóng xuất hiện trên các phần cục bộ của vật
  thể như thân, miệng và vùng nhãn; không phủ đều toàn bộ vật thể. Hình dáng,
  độ trong và phản sáng là các giả thuyết cần kiểm tra thêm.
- #09 (plastic → glass): vùng nóng tập trung trên vật thể nhỏ trong ảnh, trong
  khi phần lớn nền có giá trị thấp hơn. Chưa đủ căn cứ quy lỗi cho nền.
- #10 (metal → glass): vùng nóng nằm dọc thân vật thể hình trụ. Dáng hình trụ
  và bề mặt phản sáng có thể là yếu tố gây nhầm, cần kiểm chứng thêm.
- **Cần kiểm tra nhãn #05 và #11**: nhãn hiện tại là `organic`, nhưng ảnh nhìn
  giống bìa sách/trang in có hình hạt, đậu và chữ. #12 có nhãn `paper` cũng chứa
  hình món ăn trên trang bìa. Có thể tồn tại sự nhập nhằng giữa vật liệu thật
  và nội dung được in trong ảnh. Chưa sửa nhãn; cần đối chiếu nguồn dữ liệu.

Các quan sát trên không đủ để kết luận riêng ảnh hưởng của ánh sáng/góc chụp;
cần thử nghiệm có kiểm soát nếu muốn khẳng định các nguyên nhân đó.

## Chạy lại từ thư mục gốc repo

```powershell
.venv\Scripts\python.exe src/error_analysis.py --gradcam-only
```

Lệnh dùng CSV dự đoán đã có, kiểm tra tập ảnh với manifest và kiểm tra lại nhãn
dự đoán/confidence của 12 ảnh bằng checkpoint hiện tại. Để chạy lại suy luận
toàn bộ validation, confusion matrix và Grad-CAM:

```powershell
.venv\Scripts\python.exe src/error_analysis.py --gradcam
```
