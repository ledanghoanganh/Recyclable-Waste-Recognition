---
name: Experiment
about: Ghi lại lần train/mô hình lớn (thí nghiệm deep learning)
title: "[EXP] "
labels: ["experiment", "status: needs-review"]
assignees: ""
---

## Mục tiêu
> Huấn luyện mô hình / thí nghiệm nào? (ví dụ: "ResNet50 + CLAHE", "MobileNetV2 + weighted loss")

## Cấu hình (config)
- Backbone: `custom_cnn` / `mobilenetv2` / `resnet50` / `efficientnetb0`
- Epochs:
- Batch size:
- Optimizer / learning rate:
- Preprocessing flags (CLAHE, augmentation, weighted loss…):

## Kết quả
- Accuracy / Precision / Recall / F1 (macro & weighted):
- Per-class metrics (đặc biệt lớp `trash`):
- Confusion matrix (hình ảnh):
- Latency ms/ảnh & FPS:
- Link checkpoint (Google Drive / GitHub Releases):
- `dataset_version` (git commit hash của `data/processed/splits.csv`):

## Ghi chú
- Không commit file `.pth` vào repo. Dán link checkpoint ở trên.
- Nếu thay đổi giao diện predict hoặc schema artifact, cập nhật `docs/interface-contract.md` trong cùng PR.
