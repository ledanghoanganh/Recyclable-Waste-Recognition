## Mô tả
> PR này giải quyết issue #___ (ghi `Closes #___` hoặc `Refs #___`)

## Thay đổi chính
- ...

## Kiểm tra (Definition of Done)
- [ ] Code chạy được bằng một lệnh ghi trong README hoặc PR.
- [ ] Có artifact đúng thư mục (`outputs/figures`, `outputs/tables`, `outputs/models`…).
- [ ] Có screenshot hoặc bảng số liệu chứng minh kết quả.
- [ ] Không commit dữ liệu/checkpoint nặng (`data/raw/`, `*.pth`, `*.zip`, `*.sqlite`).
- [ ] Docs/interface-contract đã cập nhật (nếu thay đổi data schema, model export, hoặc app predict interface).
- [ ] Ruff check & format đã chạy sạch: `ruff check . && ruff format .`.

## Reviewer
- `@A` (nếu đụng data/prep/eval)
- `@B` (nếu đụng model/classical/train)
- `@C` (nếu đụng app/improved/robustness/report)

Theo `docs/interface-contract.md`: thay đổi contract cần duyệt **A + C** (thêm **B** nếu đụng model artifact section 3–4).
