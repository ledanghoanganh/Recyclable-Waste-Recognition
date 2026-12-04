# Contributing Guide

Quy trình làm việc chung cho nhóm 3 thành viên (A, B, C) trong đồ án **Recyclable Waste Recognition**.

> Mục tiêu: mỗi thay đổi đều truy vết được (issue → PR → kết quả), không ai giẫm chân ai, và kết quả tái lập được.

---

## 1. Nguyên tắc chung

1. **`main` luôn chạy được.** Không push trực tiếp lên `main`; mọi thay đổi đi qua PR.
2. **1 issue = 1 nhánh = 1 PR.** PR nhỏ, dễ review, dễ revert.
3. **Không commit dữ liệu nặng / checkpoint / file zip.** Đã chặn trong `.gitignore`.
4. **Kết quả phải tái lập:** ghi seed, config, version dataset (git hash của `splits.csv`).
5. **Interface thay đổi thì phải báo:** đọc và cập nhật [`docs/interface-contract.md`](docs/interface-contract.md) trong cùng PR.

---

## 2. Setup môi trường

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

Kiểm tra nhanh:

```bash
python -c "import torch, torchvision, cv2, streamlit; print('OK')"
```

---

## 3. Quy trình issue → branch → PR

### Bước 1 — Nhận issue
- Issue phải có: mục tiêu, acceptance criteria, owner, size, milestone.
- Nếu issue chưa rõ, comment hỏi trước khi code — đừng tự diễn giải rồi làm sai hướng.
- Nếu bị chặn, gắn label `status: blocked` và ghi rõ đang chờ ai/issue nào.

### Bước 2 — Tạo branch từ `main`

```bash
git checkout main
git pull origin main
git checkout -b feat/12-preprocessing-clahe
```

Quy ước tên nhánh:

| Prefix | Dùng cho | Ví dụ |
|---|---|---|
| `feat/` | Tính năng mới | `feat/12-data-prep` |
| `fix/` | Sửa lỗi | `fix/31-app-camera-crash` |
| `exp/` | Thí nghiệm, thử nghiệm | `exp/40-resnet50-lr-sweep` |
| `docs/` | Tài liệu, báo cáo | `docs/52-chapter-3-draft` |
| `chore/` | Cấu hình, hạ tầng | `chore/7-ci-lint` |

Định dạng: `<prefix>/<issue-number>-<slug-ngan>`

### Bước 3 — Commit theo Conventional Commits

```
<type>(<scope>): <mô tả ngắn>
```

| Type | Ý nghĩa |
|---|---|
| `feat` | Thêm tính năng |
| `fix` | Sửa lỗi |
| `docs` | Tài liệu |
| `refactor` | Đổi cấu trúc, không đổi hành vi |
| `test` | Thêm/sửa test |
| `chore` | Cấu hình, dependencies |
| `exp` | Thí nghiệm (kèm metrics trong body) |

Scope gợi ý: `data`, `prep`, `model`, `eval`, `app`, `report`, `infra`.

Ví dụ:

```bash
git commit -m "feat(data): dedupe MD5 và xuất splits.csv stratified"
git commit -m "fix(app): sửa lỗi camera_input trả về None"
git commit -m "exp(model): resnet50 + clahe, f1_macro=0.91"
```

Commit message nên nói **vì sao**, không chỉ **cái gì**. Không commit message kiểu `update`, `fix bug`, `final`.

### Bước 4 — Mở PR

```bash
git push -u origin feat/12-preprocessing-clahe
```

Trên GitHub:
- Điền đầy đủ PR template.
- Ghi `Closes #12` để tự đóng issue khi merge.
- Gán reviewer: dùng `CODEOWNERS` hoặc tag trực tiếp.
- Gắn label `status: needs-review`.

### Bước 5 — Review & merge
- Reviewer phản hồi trong **24h**.
- Tác giả sửa theo comment, không tự merge khi chưa approve.
- Merge bằng **Squash and merge** để giữ lịch sử sạch.
- Xóa branch sau khi merge.

---

## 4. Definition of Done

Một issue chỉ được đóng khi:

- [ ] Code chạy được bằng **một lệnh** ghi trong README hoặc PR.
- [ ] Có artifact đúng thư mục (`outputs/figures`, `outputs/tables`, `outputs/models`…).
- [ ] Có screenshot hoặc bảng số liệu chứng minh kết quả.
- [ ] 1 reviewer approve.
- [ ] CI xanh (nếu đã bật).
- [ ] Không commit dữ liệu/checkpoint nặng.
- [ ] Docs/README/interface-contract cập nhật nếu có thay đổi liên quan.

---

## 5. Quy tắc code

### Python
- Theo PEP 8; ưu tiên **ruff** để lint/format (nếu chưa cài: `pip install ruff`).
- Type hint cho hàm public; docstring ngắn gọn (Google style).
- Không hard-code đường dẫn tuyệt đối; dùng `pathlib.Path` và đường dẫn tương đối từ repo root.
- Không hard-code hyperparameter rải rác; đưa vào `config.json` hoặc argparse.
- Seed mọi thứ: `random`, `numpy`, `torch` (và `torch.backends.cudnn.deterministic` nếu cần).

```bash
ruff check .
ruff format .
```

### Notebook
- Xóa output trước khi commit (`jupyter nbconvert --clear-output --inplace`).
- Notebook chỉ để thử nghiệm; code tái sử dụng phải đưa vào `src/`.
- Không commit dataset/checkpoint trong notebook.

### Hình & bảng cho báo cáo
- Figure xuất **300 DPI**, lưu vào `outputs/figures/`.
- Tên file mô tả nội dung: `class_dist.png`, `cm_mobilenetv2.png`, `gradcam_glass_plastic.png`.
- Bảng số liệu xuất CSV/JSON vào `outputs/tables/`, không chép tay vào Word.

---

## 6. Quy tắc dữ liệu & model

- **Không commit:** `data/raw/`, `data/processed/` (trừ `splits.csv`), ảnh real-world (trừ `labels.csv`), `outputs/models/*.pth`, `*.zip`, `*.sqlite`.
- Checkpoint lớn: upload lên Google Drive/Release và dán link vào issue/PR.
- Mỗi lần train lớn: mở issue template **Experiment**, ghi config + metrics + link checkpoint.
- Luôn ghi **dataset version** = git commit hash của `splits.csv` vào `metrics.json`.
- Không sửa `splits.csv` sau khi B/C đã bắt đầu train — nếu buộc phải sửa, thông báo và train lại.

---

## 7. Review checklist (dành cho reviewer)

- [ ] PR giải quyết đúng issue, không lan sang việc khác.
- [ ] Tên branch/commit đúng quy ước.
- [ ] Code chạy được, không có `print` debug hay code chết.
- [ ] Không commit file nặng / secret / dữ liệu.
- [ ] Kết quả có số liệu hoặc screenshot.
- [ ] Interface không bị phá vỡ (hoặc đã cập nhật contract).
- [ ] Có test/smoke check tối thiểu.

---

## 8. Giao tiếp trong nhóm

- **Daily async:** mỗi người comment ngắn vào issue đang làm: hôm qua làm gì, hôm nay làm gì, có bị chặn không.
- **Weekly sync:** 15–30 phút, review board, chốt mốc tuần.
- **Bị chặn:** gắn `status: blocked` + tag người liên quan ngay, không im lặng.
- **Quyết định kỹ thuật:** dùng issue template `Decision`, ghi rõ phương án + lý do + người chốt.

---

## 9. Branch protection (khuyến nghị bật trên GitHub)

Vào **Settings → Branches → Add rule** cho `main`:

- [x] Require a pull request before merging.
- [x] Require approvals: **1**.
- [x] Dismiss stale approvals when new commits are pushed.
- [x] Require conversation resolution before merging.
- [x] Do not allow force pushes.
- [x] Do not allow deletions.

---

## 10. Cheatsheet

```bash
# Cập nhật main
git checkout main && git pull origin main

# Tạo nhánh mới
git checkout -b feat/<issue>-<slug>

# Commit
git add <files>
git commit -m "feat(scope): mô tả ngắn"

# Push + mở PR
git push -u origin HEAD

# Đồng bộ nhánh với main (khi PR bị lệch)
git fetch origin
git rebase origin/main
```
