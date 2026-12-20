# Hệ thống Điều khiển Máy tính bằng Cử chỉ Bàn tay — Nhóm 12

Đồ án môn **Xử lý ảnh số**: điều khiển chuột, chuyển slide PowerPoint, chỉnh âm lượng Windows và vẽ trực tiếp lên màn hình (đè lên PowerPoint/Desktop) bằng webcam theo **Chế độ thống nhất** (không cần chuyển chế độ thủ công).

## Yêu cầu môi trường
- **Hệ điều hành:** Windows 10 / 11 (64-bit)
- **Python:** **3.9 – 3.12 (64-bit)** *(khuyên dùng Python 3.11 hoặc 3.12; `mediapipe 0.10.x` chưa hỗ trợ Python 3.13+)*
- **Thiết bị:** Webcam laptop hoặc webcam rời

## Cài đặt & Chạy nhanh

```powershell
git clone https://github.com/ledamnguyen01/hand_gesture_control.git
cd hand_gesture_control

# Tạo môi trường ảo và cài thư viện
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Chạy ứng dụng
.\.venv\Scripts\python.exe app_gui.py
```

Chạy kiểm thử tự động (không cần webcam):
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Bảng cử chỉ thống nhất

| Cử chỉ | Chức năng |
| :--- | :--- |
| Nắm tay (5 ngón gập) | Khóa toàn bộ lệnh ngay lập tức |
| Giơ 1 ngón trỏ | Di chuyển con trỏ chuột (lọc mượt EMA + dead-zone) |
| Chụm ngón cái + trỏ | Click trái (`< 0.35s`) / Kéo thả (`>= 0.35s`) |
| Giơ 2 ngón (trỏ + giữa) | Cuộn trang lên / xuống |
| Giơ 3 ngón | Chuyển slide kế tiếp (`Right`) |
| Giơ 4 ngón (trừ ngón cái) | Quay lại slide trước (`Left`) |
| Ngón cái hướng lên / xuống | Tăng / giảm âm lượng Windows (`±5%`) |
| Giơ ngón trỏ + ngón út *(nháy 1 nhịp)* / **`F8`** | **Bật / Tắt Chế độ Bút vẽ**: khi bật, **1 ngón trỏ = Vẽ trực tiếp lên màn hình**, **2 ngón = Nhấc bút căn vị trí** |
| Xòe cả 5 ngón (giữ `0.8s`) | Xóa toàn bộ nét vẽ trên màn hình |
| Phím **`F9`** *(toàn cục)* | Khóa / mở tạm dừng khẩn cấp ngay cả khi PowerPoint đang Full-Screen |

## Tài liệu chi tiết & Ôn vấn đáp
Xem cấu trúc các module và giải thích từng thuật toán xử lý ảnh tại [README_VANDAP.md](README_VANDAP.md).
