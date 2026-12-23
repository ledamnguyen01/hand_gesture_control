# Hướng dẫn Chạy & Ôn Vấn đáp — Nhóm 12 (Xử lý ảnh số)

## 1. Cấu trúc mã nguồn hoàn chỉnh

```text
hand_gesture_control/
├── config.py                   # Tập trung tham số (640x480, ROI, ngưỡng Pinch/Side Pinch, EMA, hold, cooldown)
├── preprocess.py               # (C1 & C2) Lật gương, GaussianBlur/medianBlur, Gamma/CLAHE (YCrCb) + AutoPreprocessSelector
├── hand_tracker.py             # MediaPipe Hands (Solutions & Tasks API), quy đổi 21 mốc pixel (x*W, y*H) + vẽ ROI
├── gesture_logic.py            # (C6 & C7) Công thức (3.1), 5 bit ngón, Side Pinch, 11 nhãn cử chỉ & Lưu đồ Hình 3.2
├── screen_overlay.py           # Lớp phủ vẽ/Laser tự tan toàn màn hình xuyên chuột (WS_EX_LAYERED | WS_EX_TRANSPARENT) + Desktop HUD
├── ar_hud.py                   # Khung ROI 4 góc, khung xương bạc tối giản, vòng tiến độ giữ lệnh & log trên khung hình
├── controllers.py              # Chuột SetCursorPos+EMA, PowerPoint, Âm lượng Pycaw+OSD, AirCanvas bitwise (C4) & UnifiedController
├── app_gui.py                  # Fullscreen Dark Frosted Glass HUD (GDI StretchDIBits), LatestFrameCamera, Mini Bar, F8/F9/F10
├── evaluate.py                 # Công cụ đo thực nghiệm FPS, ms, độ lệch chuẩn rung con trỏ (Bảng 4.1–4.2)
├── demo_core.py                # Script kiểm thử nhanh pipeline lõi trên webcam
└── tests/
    ├── test_gesture_logic.py   # Unit test tiền xử lý, AutoPreprocess, bất biến tỉ lệ/xoay, Side Pinch & lưu đồ lọc
    └── test_controllers.py     # Unit test 4 bộ điều khiển, Laser, bitwise mask C4 & UnifiedController (Mock backend)
```

## 2. Bảng cử chỉ thống nhất & Phím tắt

| Cử chỉ / Phím | Nhãn mã | Chức năng thực thi |
| :--- | :--- | :--- |
| Nắm tay (giữ `1.2s`) / **`F10`** | `FIST` | Thu gọn sang Mini Bar / Mở rộng cửa sổ chính *(ngắt kéo thả & nét vẽ ngay khi nắm)* |
| Giơ 1 ngón trỏ | `ONE_FINGER` | Di chuyển con trỏ chuột (hoặc **Vẽ nét / Chiếu Laser** khi bật Bút vẽ) |
| Chụm đầu cái + trỏ *(hoặc chạm cạnh đốt 2–3 ngón trỏ)* | `PINCH` | Click trái (`< 0.35s`) / Kéo thả (`≥ 0.35s`), có đóng băng tọa độ chống trượt click |
| Giơ 2 ngón (trỏ + giữa) | `TWO_FINGERS` | Cuộn trang lên / xuống theo `Δy` (hoặc **Nhấc bút** căn vị trí khi bật Bút vẽ) |
| Giơ 3 ngón (trỏ + giữa + áp út) | `THREE_FINGERS` | Chuyển slide kế tiếp (`Right`) |
| Giơ 4 ngón (trừ ngón cái) | `FOUR_FINGERS` | Quay lại slide trước (`Left`) |
| Ngón cái hướng lên / xuống | `THUMB_UP` / `THUMB_DOWN` | Tăng / giảm âm lượng Windows (`±5%` bằng Pycaw + hiện thanh OSD hệ thống) |
| Giơ ngón trỏ + ngón út *(giữ `1.2s`)* / **`F8`** | `DRAW_SIGN` | Bật / Tắt chế độ Bút vẽ & Laser trên màn hình thật |
| Giơ ngón út *(khi đang bật Bút vẽ)* | `UNDO_SIGN` | Hoàn tác (`Undo`) từng nét vẽ |
| Xòe cả 5 ngón *(giữ `1.0s`)* | `OPEN_PALM` | Xóa toàn bộ nét vẽ trên màn hình |
| **`F9`** / **`F10`** | Phím toàn cục | `F9`: Tạm dừng/Tiếp tục khẩn cấp; `F10`: Thu gọn Mini Bar / Mở rộng cửa sổ chính |

## 3. Cách chạy nhanh

```powershell
# 1. Chạy toàn bộ unit test tự động (không cần webcam)
python -m unittest discover -s tests -v

# 2. Chạy ứng dụng hoàn chỉnh
python app_gui.py

# 3. Đo số liệu thực nghiệm điền vào Bảng 4.2 & độ rung chuột (xuất CSV vào outputs/)
python evaluate.py --mode preprocess --frames 100
python evaluate.py --mode jitter --seconds 5
```

## 4. Bảng ôn nhanh câu hỏi vấn đáp (khớp đúng mã nguồn hiện tại)

| Câu hỏi thầy hay hỏi | File & Hàm tương ứng | Cách trả lời ngắn gọn, đúng trọng tâm |
| :--- | :--- | :--- |
| Tại sao phải đổi tọa độ `[0, 1]` của MediaPipe sang pixel `(x*W, y*H)`? | `hand_tracker.py` → `HandTracker.detect()` | Vì khung hình 4:3 hoặc 16:9 có chiều ngang dài hơn chiều dọc; nếu tính khoảng cách trực tiếp trên `[0, 1]` thì xoay cổ tay 90° sẽ làm méo $S = \|P_0 - P_9\|_2$ và $d_{\text{norm}}$. |
| Tại sao áp Gamma / CLAHE trên kênh `Y` của `YCrCb` mà không áp thẳng lên `RGB`? | `preprocess.py` → `apply_lighting()` | Áp thẳng lên `RGB` làm đổi tỉ lệ 3 kênh màu và gây lệch màu da; tách kênh độ sáng `Y` trong `YCrCb` chỉ tăng sáng/tương phản mà vẫn giữ nguyên sắc độ `Cr, Cb`. |
| `AutoPreprocessSelector` nhận biết tối/ngược sáng/nhiễu như thế nào và tránh bật nhầm `medianBlur` ra sao? | `preprocess.py` → `AutoPreprocessSelector.select()` | Đo `mean_y`, `std_y`, tỉ lệ vùng tối/chói (`backlit` có hysteresis vào/thoát riêng để khỏi giật) và tính sai phân `absdiff(Y, medianBlur(Y, 3))` **chỉ trên vùng phẳng** (lọc biên bằng gradient Sobel `< 35`) để không nhầm áo kẻ sọc hay chữ trên bảng thành nhiễu hạt. |
| Khác nhau giữa `GaussianBlur` và `medianBlur` là gì? | `preprocess.py` → `apply_denoise()` | `GaussianBlur` là lọc tuyến tính trung bình có trọng số theo phân phối chuẩn (mịn nhiễu cảm biến); `medianBlur` là lọc phi tuyến lấy trung vị cửa sổ $k \times k$ (khử nhiễu muối tiêu tốt, ít mờ biên nhưng nặng CPU hơn nên chỉ bật khi thật sự có nhiễu xung). |
| Cơ chế Side Pinch hoạt động thế nào và sao không xung đột với cuộn 2 ngón? | `gesture_logic.py` → `_point_to_segment_dist()`, `classify_raw_gesture()` | Tính khoảng cách hình học từ đầu ngón cái $P_4$ đến đoạn thẳng nối khớp đốt 2–3 ngón trỏ ($P_6P_7$), chuẩn hóa theo $S$, và chỉ kích hoạt khi ngón giữa đang gập (`fingers[2] == 0`) với ngưỡng chặt `0.22` kèm hysteresis `0.28` nên không đè lên `TWO_FINGERS`. |
| Làm sao hiển thị camera Fullscreen 1920×1080 mượt 30 FPS mà không bị tụt FPS hay cắt mất khung ROI? | `hand_tracker.py`, `app_gui.py` → `Win32VideoBlitter.blit()`, `_crop_to_aspect()` | Thu webcam ở chuẩn `640×480` để đạt đủ `30 FPS` phần cứng (tránh các webcam laptop rơi về `10 FPS YUY2` ở 720p), đặt `ROI_MARGIN` 70 px trên/dưới nên crop 16:9 vẫn giữ trọn 4 góc ROI; dùng Win32 GDI `StretchDIBits` vẽ thẳng BGR24 lên cửa sổ chỉ tốn ~2–3 ms thay vì ~57 ms của `ImageTk.PhotoImage`. |
| Làm sao vẽ đè lên PowerPoint mà vẫn click được slide bên dưới, và tia Laser tự tan thế nào? | `screen_overlay.py` → `_enable_click_through()`, `draw_laser_segment()`, `tick_laser()` | Tạo cửa sổ `Tkinter Toplevel` toàn màn hình không viền (`-topmost`, `-transparentcolor "#010101"`), gắn cờ Win32 `WS_EX_LAYERED \| WS_EX_TRANSPARENT` (có fail-safe tự ẩn nếu gắn cờ lỗi). Tia Laser lưu kèm mốc thời gian tạo và `tick_laser(0.6)` tự làm nhạt màu rồi xóa sau `0.6s`. |
| 4 bước ghép mặt nạ `bitwise` (Chương 4) hoạt động thế nào? | `controllers.py` → `AirCanvasController.overlay_on_frame()` | (1) Đổi `canvas` sang ảnh xám → (2) `cv2.threshold` tạo `mask` → (3) Lọc nền `bg` bằng `bitwise_not` + `bitwise_and` và lọc riêng nét vẽ `fg` bằng `bitwise_and(mask)` (tránh viền mờ `LINE_AA` làm sai màu nền) → (4) `bitwise_or(bg, fg)` ghép lại; tẩy là vẽ màu `(0,0,0)` và luôn reset `prev_point = None` khi ngắt nét hoặc `PENDING`. |
| Vì sao rê chuột mượt, không treo GUI và Mini Bar không làm mất focus PowerPoint? | `controllers.py` & `app_gui.py` | Dùng `LatestFrameCamera` đọc webcam trên luồng nền (chỉ giữ khung mới nhất, tránh dồn hàng đợi), di chuột bằng Win32 `SetCursorPos` (kẹp biên `5 px` chống `FAILSAFE`), lịch vòng lặp GUI `root.after()` tính bù thời gian xử lý, và gắn cờ Win32 `WS_EX_NOACTIVATE` cho Mini Floating Bar để bấm nút đổi màu/Laser/Tẩy/Undo mà không cướp focus PowerPoint. |
