"""Chạy từ thư mục gốc dự án để tạo resnet50.zip cho Colab."""

if __package__:
    from .pack_mobilenetv2 import pack_dataset
else:
    # Chạy trực tiếp bằng python src/pack_resnet50.py
    from pack_mobilenetv2 import pack_dataset


if __name__ == "__main__":
    pack_dataset("resnet50.zip")
