# Hướng dẫn Chạy & Ôn Vấn đáp — Nhóm 12 (Xử lý ảnh số)

## 1. Cấu trúc mã nguồn hoàn chỉnh (Chế độ thống nhất + Vẽ toàn màn hình)

```text
hand_gesture_control/
├── config.py                   # Tập trung toàn bộ tham số (640x480, ksize, gamma, CLAHE, EMA, cooldown, 0.8s clear)
├── preprocess.py               # (C1 & C2) Lật gương, GaussianBlur/medianBlur, Gamma/CLAHE trên kênh Y
├── hand_tracker.py             # MediaPipe Hands + quy đổi 21 điểm mốc sang pixel (x*W, y*H) + vẽ ROI
├── gesture_logic.py            # (C6 & C7) Công thức (3.1), 5 bit ngón, 10 cử chỉ không xung đột & Lưu đồ Hình 3.2
├── screen_overlay.py           # Lớp phủ vẽ toàn màn hình trong suốt, xuyên chuột (Win32 WS_EX_LAYERED | WS_EX_TRANSPARENT)
├── ar_hud.py                   # Hiệu ứng AR HUD kính mờ (Alpha Blending), dây cong Bezier bậc 2 & vòng đếm ngược xóa nét
├── controllers.py              # (Bước 6) Chuột EMA, PowerPoint, Âm lượng Pycaw, Vẽ màn hình + UnifiedController
├── app_gui.py                  # Giao diện Light Mode CustomTkinter (root.after) + Mini Bar trình chiếu PowerPoint
├── evaluate.py                 # Công cụ đo thực nghiệm FPS, ms, độ lệch chuẩn rung con trỏ (Bảng 4.1–4.2)
├── demo_core.py                # Script test riêng 3 module lõi trên webcam (Chặng 1)
└── tests/
    ├── test_gesture_logic.py   # Unit test tiền xử lý, bất biến tỉ lệ/xoay, 10 cử chỉ & tách luồng lọc
    └── test_controllers.py     # Unit test 4 bộ điều khiển & UnifiedController (MockGUI / MockAudio / MockOverlay)
```

## 2. Bảng cử chỉ thống nhất (không cần chọn chế độ)

| Cử chỉ | Nhãn mã | Chức năng thực thi |
| :--- | :--- | :--- |
| Nắm tay (5 ngón gập) | `FIST` | Khóa toàn bộ lệnh ngay lập tức, reset EMA & ngắt nét vẽ |
| Giơ 1 ngón trỏ | `ONE_FINGER` | Di chuyển con trỏ chuột (EMA + dead-zone + đóng băng khi sắp chụm) |
| Chụm ngón cái + trỏ | `PINCH` | Click trái (nhấn thả `< 0.35s`) / Kéo thả (giữ `≥ 0.35s`) |
| Giơ 2 ngón (trỏ + giữa) | `TWO_FINGERS` | Cuộn trang lên / xuống theo độ lệch dọc `Δy` |
| Giơ 3 ngón (trỏ + giữa + áp út) | `THREE_FINGERS` | Chuyển slide kế tiếp (`Right`) |
| Giơ 4 ngón (trừ ngón cái) | `FOUR_FINGERS` | Quay lại slide trước (`Left`) |
| Ngón cái hướng lên / xuống | `THUMB_UP` / `THUMB_DOWN` | Tăng / giảm âm lượng Windows (`+5%` / `-5%` qua Pycaw) |
| Giơ ngón trỏ + ngón út 🤘 | `DRAW_SIGN` | Vẽ trực tiếp lên màn hình thật (đè lên PowerPoint / desktop) |
| Xòe cả 5 ngón (giữ `0.8s`) | `OPEN_PALM` | Xóa toàn bộ nét vẽ trên màn hình |

## 3. Cách chạy nhanh

```powershell
cd d:\xulianhhhh\hand_gesture_control

# 1. Chạy toàn bộ unit test tự động (không cần webcam)
python -m unittest discover -s tests -v

# 2. Chạy ứng dụng hoàn chỉnh (Chế độ thống nhất + Vẽ trực tiếp lên màn hình)
python app_gui.py

# 3. Đo số liệu thực nghiệm điền vào Bảng 4.2 & độ rung chuột (xuất CSV vào outputs/)
python evaluate.py --mode preprocess --frames 100
python evaluate.py --mode jitter --seconds 5
```

## 4. Phân công & Bảng ôn nhanh câu hỏi vấn đáp

| Câu hỏi thầy hay hỏi | File & Hàm tương ứng | Cách trả lời ngắn gọn, đúng trọng tâm |
| :--- | :--- | :--- |
| Tại sao phải đổi tọa độ `[0, 1]` của MediaPipe sang pixel `(x*W, y*H)`? | `hand_tracker.py` → `HandTracker.detect()` | Vì khung hình 4:3 hoặc 16:9 có chiều ngang dài hơn chiều dọc; nếu tính khoảng cách trực tiếp trên `[0, 1]` thì xoay cổ tay 90° sẽ làm méo $S$ và $d_{\text{norm}}$. |
| Tại sao áp Gamma / CLAHE trên kênh `Y` của `YCrCb` mà không áp thẳng lên `RGB`? | `preprocess.py` → `apply_lighting()` | Áp thẳng lên `RGB` làm đổi tỉ lệ 3 kênh màu và gây lệch màu da; tách kênh độ sáng `Y` trong `YCrCb` chỉ tăng sáng/tương phản mà vẫn giữ nguyên sắc độ `Cr, Cb`. |
| Khác nhau giữa `GaussianBlur` và `medianBlur` là gì? | `preprocess.py` → `apply_denoise()` | `GaussianBlur` là lọc tuyến tính trung bình có trọng số theo phân phối chuẩn (mịn nhiễu cảm biến); `medianBlur` là lọc phi tuyến lấy trung vị cửa sổ $k \times k$ (khử nhiễu hạt muối tiêu tốt, ít mờ biên). |
| Làm sao chạy đồng thời Chuột, Slide, Loa, Vẽ mà không xung đột cử chỉ? | `gesture_logic.py` & `controllers.py` (`UnifiedController`) | Mỗi chức năng ánh xạ sang một tổ hợp 5 bit ngón tay riêng biệt (`1/2/3/4 ngón`, `chụm`, `ngón cái lên/xuống`, `trỏ+út`, `xòe 5 ngón`, `nắm tay khóa`) nên không cần đổi chế độ thủ công. |
| Làm sao vẽ đè lên PowerPoint mà vẫn click được slide bên dưới? | `screen_overlay.py` → `ScreenOverlay._enable_click_through()` | Tạo cửa sổ `Tkinter Toplevel` toàn màn hình không viền, luôn nổi (`-topmost`), khóa màu nền trong suốt (`-transparentcolor "#010101"`) và gắn cờ Win32 `WS_EX_LAYERED \| WS_EX_TRANSPARENT` để mọi cú click đi xuyên xuống PowerPoint. |
| Vì sao rê chuột / vẽ nét không bị giật từng nấc do `cooldown`? | `gesture_logic.py` → `GestureStabilizer.update()` | Lưu đồ tách 2 nhánh: cử chỉ liên tục (`ONE_FINGER`, `PINCH`, `TWO_FINGERS`, `DRAW_SIGN`, `OPEN_PALM`) chạy ngay mỗi khung; chỉ lệnh rời rạc (`THREE_FINGERS`, `FOUR_FINGERS`, `THUMB_UP/DOWN`) mới kiểm tra ổn định `STABILITY_FRAMES` khung và `COOLDOWN_SEC`. |
| 4 bước ghép mặt nạ `bitwise` (Chương 4) hoạt động thế nào? | `controllers.py` → `AirCanvasController.overlay_on_frame()` | (1) Đổi `canvas` sang ảnh xám → (2) `cv2.threshold` tạo `mask` → (3) Lọc nền `bg` bằng `bitwise_not` + `bitwise_and` và lọc riêng nét vẽ `fg` bằng `bitwise_and(mask)` (tránh viền mờ `LINE_AA` làm sai màu nền) → (4) `bitwise_or(bg, fg)` ghép lại; tẩy là vẽ màu nền và luôn reset `prev_point = None` khi ngắt nét hoặc `PENDING`. |
| Tại sao `PyAutoGUI` không làm tụt FPS và vòng lặp webcam không làm treo `Tkinter`? | `controllers.py` & `app_gui.py` | Đặt `pyautogui.PAUSE = 0`, kẹp biên an toàn cách mép `5 px` chống crash `FAILSAFE`; trong `app_gui.py` dùng `tk.Label + ImageTk.PhotoImage` kết hợp `root.after(max(1, 16 - latency_ms), ...)` (nhanh gấp ~4 lần `CTkImage`), gắn Win32 `WS_EX_NOACTIVATE` cho Mini Bar để không cướp focus PowerPoint và phím toàn cục `F9` khóa khẩn cấp. |
