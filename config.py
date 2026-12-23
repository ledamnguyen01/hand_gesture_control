"""
config.py — Tập trung toàn bộ hằng số và tham số khởi điểm của hệ thống.
Khớp với các dải tham số trình bày trong báo cáo (Phần 2 & Phần 3).
"""

# 1. Cấu hình khung hình webcam (Chương 1)
CAMERA_INDEX = 0
CAMERA_CAPTURE_WIDTH = 1280  # Ưu tiên mở webcam HD 16:9 cho màn hình Fullscreen sắc nét
CAMERA_CAPTURE_HEIGHT = 720
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Vùng quan tâm (ROI) co lề: (trái, trên, phải, dưới) theo pixel cho khung 640x480
# Lề trên/dưới 70 px đảm bảo kể cả khi crop 4:3 -> 16:9 (y in [60, 420]) vẫn thấy trọn 4 góc ROI
ROI_MARGIN = (48, 70, 48, 70)

# 2. Tham số tiền xử lý miền không gian (Chương 2)
DENOISE_KSIZE = 5            # Kích thước cửa sổ lọc Gaussian / Median (số lẻ: 3 hoặc 5)
GAMMA_VALUE = 0.6            # γ < 1 để kéo sáng vùng tối (s = c * r^γ)
GAMMA_OVEREXPOSED = 1.6      # γ > 1 để kéo dịu vùng quá sáng / cháy sáng
CLAHE_CLIP_LIMIT = 1.3       # Ngưỡng giới hạn tương phản dịu tự nhiên cho CLAHE trên kênh sáng Y
CLAHE_TILE_GRID = (8, 8)     # Kích thước lưới ô cục bộ của CLAHE

# 3. Tham số phát hiện bàn tay (MediaPipe Hands)
MP_MAX_HANDS = 1
MP_MIN_DETECTION_CONF = 0.65
MP_MIN_TRACKING_CONF = 0.50

# 4. Tham số trích xuất đặc trưng & phân loại cử chỉ (Chương 6 & 7)
FINGER_EXTEND_RATIO = 1.1         # Biên 1.1: dist(TIP, P0) > 1.1 * dist(PIP, P0) tránh nhấp nháy 0/1
PINCH_THRESHOLD = 0.38            # Ngưỡng vào chụm đầu ngón cái–trỏ: d_norm(P4, P8) < 0.38
PINCH_RELEASE_THRESHOLD = 0.43    # Ngưỡng nhả chụm đầu ngón (hysteresis): chống nhấp nháy khi kéo thả
PINCH_FREEZE_THRESHOLD = 0.46     # Vùng sắp chụm đầu ngón: đóng băng tọa độ chuột tránh trượt điểm click
SIDE_PINCH_THRESHOLD = 0.22       # Chạm ngón cái vào cạnh đốt 2–3 ngón trỏ (chỉ kích hoạt khi ngón giữa gập)
SIDE_PINCH_RELEASE_THRESHOLD = 0.28
SIDE_PINCH_FREEZE_THRESHOLD = 0.30

# 5. Tham số tách luồng chống nhiễu (Hình 3.2)
STABILITY_FRAMES = 4              # Số khung liên tiếp tối thiểu khi hold_sec = 0
HOLD_DURATION_SEC = 0.4           # Thời gian giữ lệnh rời rạc mặc định (slide / loa / undo)
PENDING_GRACE_FRAMES = 5          # Số khung đệm bỏ qua nhiễu thoáng qua trước khi xả kéo thả / ngắt nét
COOLDOWN_SEC = 0.55               # Thời gian chờ giữa 2 lệnh rời rạc
CLEAR_HOLD_SEC = 1.0              # Giữ xòe 5 ngón 1.0s để xóa sạch nét vẽ trên màn hình (tách riêng slider)
DRAW_TOGGLE_HOLD_SEC = 1.2        # Giữ ký hiệu Trỏ + Út đủ 1.2s để Bật / Tắt chế độ Bút vẽ
MINI_TOGGLE_HOLD_SEC = 1.2        # Giữ Nắm tay đủ 1.2s để Thu gọn / Mở rộng cửa sổ (vẫn ngắt chuột/bút ngay khi nắm)
DRAG_HOLD_SEC = 0.35              # Giữ chụm > 0.35s để chuyển từ Click sang Kéo thả

# 6. Tham số làm mượt con trỏ chuột (EMA + Dead-zone)
EMA_ALPHA = 0.38                  # Hệ số làm mượt EMA cho chuột (cân bằng giữa mượt và độ nhạy)
DRAW_EMA_ALPHA = 0.55             # Hệ số EMA nhạy hơn cho bút vẽ để bám kịp nét khi di chuyển nhanh
DEAD_ZONE_PX = 4.0                # Bỏ qua rung nhỏ dưới 3–5 pixel
