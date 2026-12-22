# Tải và sử dụng mô hình đã huấn luyện

Git bỏ qua các thư mục chứa trọng số. Sau khi clone repo, tải bộ tệp của mô hình cần dùng và đặt vào đúng đường dẫn bên dưới. Nếu ZIP đã chứa thư mục mang tên mô hình, giải nén trực tiếp vào `outputs/models/`.

| Mô hình | Nguồn | Thư mục đích | Epoch tốt nhất | Accuracy validation |
|---|---|---|---:|---:|
| [Custom CNN #7](../../docs/issues/W1.7-custom-cnn.md) | [Google Drive](https://drive.google.com/drive/folders/1JvvVnuIt6M63Qtf_lT7GR-DktNN9ZFh-?usp=drive_link) | `outputs/models/custom_cnn/` | 23 | 71,15% |
| [MobileNetV2 #8](../../docs/issues/W1.8-mobilenetv2.md) | [Google Drive](https://drive.google.com/drive/folders/1Do-v5abvBAxdyHq29l5u1e1Q2Y_H6QW5?usp=sharing) | `outputs/models/mobilenetv2/` | 13 | 89,18% |
| [ResNet50 #13](../../docs/issues/W2.1-resnet50.md) | [Google Drive](https://drive.google.com/drive/folders/1bVUWAw6W592Icg1VD9wNjlaFrbBnQ4Pn?usp=sharing) | `outputs/models/resnet50/` | 11 | 91,48% |

## Nội dung mỗi bộ tệp

Giữ các tệp của cùng một lần huấn luyện trong cùng thư mục.

| Tệp | Công dụng |
|---|---|
| `best_model.pth` | Trọng số của checkpoint tốt nhất |
| `config.json` | Kiến trúc mô hình và cấu hình huấn luyện |
| `class_names.json` | Thứ tự nhãn đầu ra |
| `metrics.json` | Kết quả đánh giá |
| `learning_curves.png` | Biểu đồ loss và accuracy |
| `train.log` | Nhật ký từng epoch nếu có |

## Kiểm tra sau khi tải

Chạy từ thư mục gốc repo sau khi cài các thư viện. Thay `custom_cnn` bằng `mobilenetv2` để kiểm tra MobileNetV2.

```bash
python -c "from src.train_models import load_model; print(type(load_model('outputs/models/custom_cnn')).__name__)"
```

Khi huấn luyện lại, CLI ghi kết quả vào thư mục của mô hình tương ứng. Hãy lưu riêng checkpoint cần giữ trước khi chạy lại.
