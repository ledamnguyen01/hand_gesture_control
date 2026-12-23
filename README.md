# Hệ thống Điều khiển Máy tính bằng Cử chỉ Bàn tay — Nhóm 12

Đồ án môn **Xử lý ảnh số**: điều khiển chuột, chuyển slide PowerPoint, chỉnh âm lượng Windows, chiếu tia Laser tự tan và vẽ trực tiếp lên màn hình thật (đè lên PowerPoint/Desktop) bằng webcam theo **Chế độ thống nhất** với giao diện **Dark Frosted Glass HUD** và **Mini Floating Bar**.

## Yêu cầu môi trường
- **Hệ điều hành:** Windows 10 / 11 (64-bit)
- **Python:** **3.9 – 3.13+** *(khuyên dùng Python 3.11 hoặc 3.12; trên Python 3.13+ ứng dụng tự động chuyển sang MediaPipe Tasks API và tự tải model `models/hand_landmarker.task`)*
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

## Tính năng chính
- **Tiền xử lý ảnh tự động (Chương 2):** `AutoPreprocessSelector` đo độ sáng, độ tương phản, ngược sáng (có hysteresis vào/thoát) và ước lượng nhiễu trên vùng phẳng (lọc biên Sobel để không kích nhầm trên nền kẻ sọc/chữ) rồi tự chọn `Ảnh gốc`, `Gaussian`, `Median`, `Gamma (tối/cháy sáng)` hoặc `CLAHE (kênh Y của YCrCb)`. Hỗ trợ chuyển sang chế độ thủ công để đối chứng.
- **2 Profile theo ngữ cảnh:** `Đầy đủ` (Chuột + Slide + Loa + Vẽ/Laser) và `Thuyết trình` (khóa click/di chuyển chuột tránh bấm nhầm, chỉ giữ chuyển slide + âm lượng + bút vẽ/Laser).
- **Vẽ trực tiếp & Laser Pointer tự tan trên màn hình thật:** `ScreenOverlay` trong suốt xuyên chuột (`WS_EX_LAYERED | WS_EX_TRANSPARENT`) đè lên PowerPoint Full-Screen, có 4 màu bút, Laser tự tan sau `0.6s`, Tẩy, Hoàn tác (`Undo`) từng nét, Xóa toàn bộ và Lưu ảnh màn hình.
- **Fullscreen Dark Frosted Glass HUD mượt mà:** Thu webcam chuẩn `640×480` ở `30 FPS` ổn định (tránh tụt về 10 FPS YUY2 ở 720p), giữ trọn 4 góc khung ROI khi cắt 16:9 và vẽ tràn màn hình bằng Win32 GDI `StretchDIBits` (`~2–3 ms/khung`).
- **Mini Floating Bar không cướp focus:** Gắn cờ Win32 `WS_EX_NOACTIVATE` để đổi màu/Laser/Tẩy/Undo ngay trên slide PowerPoint mà không mất focus bàn phím; tự hiện Floating Desktop HUD khi thu gọn và ẩn khi mở cửa sổ chính.

## Bảng cử chỉ thống nhất

| Cử chỉ | Nhãn mã | Chức năng |
| :--- | :--- | :--- |
| Nắm tay (giữ `1.2s`) / **`F10`** | `FIST` | **Thu gọn sang Mini Bar / Mở rộng** lại giao diện chính *(ngắt kéo thả & nét vẽ ngay từ khung đầu khi nắm)* |
| Giơ 1 ngón trỏ | `ONE_FINGER` | Di chuyển con trỏ chuột (hoặc **Vẽ / Chiếu Laser** khi bật Bút vẽ) |
| Chụm cái + trỏ *(hoặc chạm cạnh đốt 2–3 ngón trỏ)* | `PINCH` | Click trái (`< 0.35s`) / Kéo thả (`>= 0.35s`) |
| Giơ 2 ngón (trỏ + giữa) | `TWO_FINGERS` | Cuộn trang lên / xuống (hoặc **Nhấc bút** căn vị trí khi bật Bút vẽ) |
| Giơ 3 ngón | `THREE_FINGERS` | Chuyển slide kế tiếp (`Right`) |
| Giơ 4 ngón (trừ ngón cái) | `FOUR_FINGERS` | Quay lại slide trước (`Left`) |
| Ngón cái hướng lên / xuống | `THUMB_UP` / `THUMB_DOWN` | Tăng / giảm âm lượng Windows (`±5%` kèm thanh OSD Windows) |
| Giơ ngón trỏ + ngón út *(giữ `1.2s`)* / **`F8`** | `DRAW_SIGN` | **Bật / Tắt Chế độ Bút vẽ / Laser** |
| Giơ ngón út *(khi đang bật Bút vẽ)* | `UNDO_SIGN` | Hoàn tác (`Undo`) nét vẽ gần nhất |
| Xòe cả 5 ngón *(giữ `1.0s`)* | `OPEN_PALM` | Xóa toàn bộ nét vẽ trên màn hình |

## Phím tắt toàn cục
- **`F8`**: Bật / Tắt chế độ Bút vẽ & Laser ngay lập tức
- **`F9`**: Tạm dừng / Tiếp tục nhận diện khẩn cấp ngay cả khi PowerPoint đang Full-Screen
- **`F10`**: Thu gọn sang Mini Floating Bar / Mở rộng lại cửa sổ chính
- **`F11` / `Esc`**: Chuyển đổi / thoát chế độ toàn màn hình (khi cửa sổ chính đang mở)

## Tài liệu chi tiết & Ôn vấn đáp
Xem cấu trúc các module, pipeline thuật toán xử lý ảnh số và bảng câu hỏi vấn đáp tại [README_VANDAP.md](README_VANDAP.md).
