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

## Vì sao mô hình nhận diện sai? — Phân tích từ ảnh

Các giải thích dưới đây đối chiếu đặc điểm nhìn thấy trong ảnh gốc với vùng
Grad-CAM của lớp dự đoán. Đây là những nguyên nhân có thể gây nhầm phù hợp với
ảnh, chưa phải kết luận nhân quả đã được kiểm chứng.

- [#06 (glass → plastic, 62,6%)](06_glass_to_plastic.png): thân vật trong suốt,
  có nhãn dán và nhiều vệt phản sáng, tương tự một chai nhựa trong. Vùng nóng
  tập trung trên thân ngay dưới nhãn, còn phần viền dày phía trên ít nổi bật
  hơn. Mô hình có thể dựa vào bề mặt thân giống nhựa và bỏ sót dấu hiệu ở viền
  giúp phân biệt thủy tinh.
- [#07 (glass → plastic, 60,9%)](07_glass_to_plastic.png): thân vật xám nhạt,
  trơn và mờ, gần màu nền; vật nằm chéo và bị cắt khỏi khung hình một phần.
  Những đặc điểm này làm khó quan sát toàn bộ hình dáng và độ dày của vật.
  Vùng nóng nằm gần mép cong phía trên bên phải, một hình dạng cũng thường gặp
  ở hộp hoặc cốc nhựa. Vì vậy, hình dáng cục bộ giống nhựa là một cách lý giải
  cho dự đoán sai.
- [#08 (glass → plastic, 51,7%)](08_glass_to_plastic.png): chai nằm ngang sát
  đáy ảnh, trong khi nền trống chiếm phần lớn khung hình. Vùng nóng tập trung
  bên phải thân chai, gần đường viền và các vệt phản sáng. Thân trong suốt và
  phản sáng có thể giống chai nhựa; vùng cổ và miệng chai ít nổi bật hơn nên
  mô hình có thể chưa tận dụng được hình dáng tổng thể để phân biệt vật liệu.
- [#09 (plastic → glass, 55,6%)](09_plastic_to_glass.png): vật có thân trong
  suốt, vành cong và dải sáng chạy ngang, đều là các dấu hiệu cũng có thể gặp
  ở cốc thủy tinh. Vùng nóng nằm trên thân gần dải sáng và mép phải, phù hợp
  với khả năng mô hình nhầm các dấu hiệu quang học này với thủy tinh.
- [#10 (metal → glass, 67,5%)](10_metal_to_glass.png): vật kim loại có dạng
  hình trụ và bề mặt sáng với nhiều đường ngang. Vùng nóng nằm dọc thân, mạnh
  ở phần trên và gần đáy. Hình trụ và các vệt sáng cũng xuất hiện ở đồ đựng
  bằng thủy tinh, nên mô hình có thể nhầm khi dựa vào các đặc điểm chung này
  thay vì phân biệt bề mặt kim loại với độ trong của thủy tinh.
- [#11 (organic → paper, 61,2%)](11_organic_to_paper.png): ảnh có các ô hạt,
  đậu xếp thành lưới và nhiều dòng chữ lớn chạy ngang, tạo bố cục giống một
  trang in. Vùng nóng nằm phía phải, phủ cả ô hạt và phần chữ gần đó. Bố cục
  ô chữ nhật kết hợp chữ in có thể khiến mô hình chọn giấy, thay vì nhận ra
  nội dung hạt, đậu gắn với lớp hữu cơ. Heatmap không tách được đóng góp riêng
  của chữ và hạt trong vùng này.
- [#12 (paper → organic, 60,4%)](12_paper_to_organic.png): hình pizza chiếm
  phần lớn mặt hộp giấy. Vùng nóng tập trung rõ trên hình pizza, trong khi
  chữ và mép hộp ít nổi bật hơn. Đây là dấu hiệu cho thấy mô hình có thể dựa
  vào hình thức ăn in trên hộp để chọn hữu cơ, thay vì dựa vào hình dáng và
  vật liệu của hộp để chọn giấy.

Các lỗi trên gợi ý hai kiểu nhầm lẫn: dựa vào hình dáng và phản sáng chung
giữa các vật liệu (#06–#10), hoặc dựa vào nội dung hình ảnh và bố cục in thay
vì vật liệu của vật thể (#11–#12).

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
