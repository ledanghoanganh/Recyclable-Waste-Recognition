# Real-World Test Set (`data/real_world_test`)

Tập kiểm thử thực địa gồm **15–20 ảnh đầu tiên** (Issue `#12`, mở rộng lên **30–60 ảnh** ở Issue `#19`) dùng để đánh giá độ bền vững của mô hình trên ảnh chụp thực tế ngoài môi trường thật, phục vụ `evaluate.py`, `robustness_ablation.py` và Chương 5 báo cáo.

---

## 1. Bộ nhãn hợp lệ (khớp `docs/interface-contract.md` §1.3)

Chỉ sử dụng đúng **5 lớp** đã chốt của dự án:

| Nhãn (`label`) | Mô tả vật thể hợp lệ | Ví dụ thực tế |
|---|---|---|
| `paper` | Giấy, báo, vở, hộp giấy/túi giấy sạch | Tờ giấy A4 nhàu, hộp giấy, hóa đơn, sách/báo cũ |
| `plastic` | Chai nhựa, ly nhựa, túi nilon, hộp nhựa | Chai nước suối, ly trà sữa, bọc nilon, hộp đựng thức ăn |
| `glass` | Chai/lọ/hũ thủy tinh | Chai bia/nước ngọt thủy tinh, hũ gia vị, ly thủy tinh |
| `metal` | Lon nhôm, hộp thiếc, nắp kim loại | Lon nước ngọt, lon sữa/cá hộp, giấy bạc sạch |
| `organic` | Rác hữu cơ, thực phẩm thừa, vỏ trái cây, lá cây | Vỏ chuối, bã cà phê, rau củ thừa, lá khô |

> **Lưu ý:** Không đưa các vật thể ngoài 5 lớp (ví dụ: quần áo cũ, đồ điện tử, khẩu trang, pin) vào tập test này.

---

## 2. Protocol chụp ảnh

1. **Số lượng mục tiêu:**
   - Giai đoạn 1 (`#12`): tối thiểu **15–20 ảnh** (khuyến nghị **3–4 ảnh/lớp**).
   - Giai đoạn 2 (`#19`): mở rộng lên **30–60 ảnh** (6–12 ảnh/lớp).
2. **Đa dạng điều kiện ánh sáng** (tối thiểu 3 điều kiện):
   - Sáng tự nhiên ban ngày (ngoài trời / gần cửa sổ).
   - Ánh sáng đèn trong nhà (đèn trắng / đèn vàng).
   - Thiếu sáng / có bóng đổ / ngược sáng nhẹ.
3. **Đa dạng bối cảnh & góc chụp:**
   - Nền khác nhau: mặt bàn gỗ, nền gạch, thảm cỏ/đất, nền xi măng, cầm trên tay.
   - Góc chụp khác nhau: chụp thẳng từ trên xuống, chụp nghiêng 30–45°, chụp ngang.
4. **Quy tắc chất lượng ảnh:**
   - Mỗi ảnh chỉ có **1 vật thể rác chính** nằm rõ trong khung hình.
   - Không dùng filter làm đẹp quá mức; giữ ảnh gốc `.jpg` / `.jpeg` / `.png` / `.webp`.
   - Có thể resize cạnh dài về `<= 1280px` để nhẹ nhưng vẫn giữ tỷ lệ khung hình tự nhiên.

---

## 3. Quy ước lưu file & gán nhãn (`labels.csv`)

- Đặt ảnh vào thư mục `data/real_world_test/images/` (thư mục này bị `.gitignore` chặn, **không commit ảnh nặng lên Git**).
- Đặt tên file theo mẫu: `<label>_<stt>.jpg` (ví dụ: `plastic_01.jpg`, `paper_02.jpg`, `organic_03.jpg`).
- Khai báo đầy đủ trong `data/real_world_test/labels.csv` theo đúng 2 cột:

```csv
filepath,label
data/real_world_test/images/paper_01.jpg,paper
data/real_world_test/images/plastic_01.jpg,plastic
```

**Quy tắc bắt buộc cho `labels.csv`:**
- `filepath` là đường dẫn **tương đối từ repo root**, dùng dấu `/`.
- Không có dòng trống, không thiếu nhãn, không trùng `filepath`.
- Mọi giá trị `label` phải nằm trong `{"paper", "plastic", "glass", "metal", "organic"}`.

---

## 4. Thông tin thiết bị, bối cảnh & Link lưu trữ ảnh

- **Thiết bị chụp:** *(điền tên điện thoại / webcam, ví dụ: iPhone 13 / Webcam laptop)*
- **Người thu thập & gán nhãn:** Thành viên C (`@ledanghoanganh`)
- **Link Google Drive (chứa thư mục `images/`):** *(dán link Drive chia sẻ cho nhóm sau khi upload)*

| Lớp | Số ảnh hiện có | Ghi chú bối cảnh / ánh sáng |
|---|---:|---|
| `paper` | 0 | *(cập nhật sau khi chụp)* |
| `plastic` | 0 | *(cập nhật sau khi chụp)* |
| `glass` | 0 | *(cập nhật sau khi chụp)* |
| `metal` | 0 | *(cập nhật sau khi chụp)* |
| `organic` | 0 | *(cập nhật sau khi chụp)* |
| **Tổng** | **0** | Mục tiêu `#12`: ≥ 15 ảnh |

---

## 5. Lệnh kiểm tra nhanh `labels.csv` trước khi commit

Chạy từ thư mục gốc của repo để đảm bảo mọi dòng trong `labels.csv` đều hợp lệ và ảnh tồn tại:

```powershell
.venv\Scripts\python.exe -c "import csv, pathlib; from PIL import Image; valid={'paper','plastic','glass','metal','organic'}; rows=list(csv.DictReader(open('data/real_world_test/labels.csv', encoding='utf-8'))); assert rows, 'labels.csv dang rong'; [Image.open(r['filepath']).verify() for r in rows]; assert all(r['label'] in valid for r in rows), 'Co nhan khong hop le'; print(f'OK: {len(rows)} anh hop le')"
```
