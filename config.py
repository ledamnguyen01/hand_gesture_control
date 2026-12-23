"""
config.py — Tập trung toàn bộ hằng số và tham số khởi điểm của hệ thống.
Khớp với các dải tham số trình bày trong báo cáo (Phần 2 & Phần 3).
"""

# 1. Cấu hình khung hình webcam (Chương 1)
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Vùng quan tâm (ROI) co lề: (trái, trên, phải, dưới) theo pixel
# Lề thoáng (~78% khung hình) giúp di tay thoải mái mà vẫn chạm sát được 4 góc màn hình
ROI_MARGIN = (45, 35, 45, 55)

# 2. Tham số tiền xử lý miền không gian (Chương 2)
DENOISE_KSIZE = 5            # Kích thước cửa sổ lọc Gaussian / Median (số lẻ: 3 hoặc 5)
GAMMA_VALUE = 0.6            # γ < 1 để kéo sáng vùng tối (s = c * r^γ)
GAMMA_OVEREXPOSED = 1.6      # γ > 1 để kéo dịu vùng quá sáng / cháy sáng
CLAHE_CLIP_LIMIT = 1.3       # Ngưỡng giới hạn tương phản dịu tự nhiên cho CLAHE trên kênh sáng Y
CLAHE_TILE_GRID = (8, 8)     # Kích thước lưới ô cục bộ của CLAHE

# 3. Tham số phát hiện bàn tay (MediaPipe Hands)
MP_MAX_HANDS = 1
MP_MIN_DETECTION_CONF = 0.65
MP_MIN_TRACKING_CONF = 0.45  # Hạ nhẹ để giữ bám tay ổn định khi di chuyển / vẽ nhanh

# 4. Tham số trích xuất đặc trưng & phân loại cử chỉ (Chương 6 & 7)
FINGER_EXTEND_RATIO = 1.1      # Biên 1.1: dist(TIP, P0) > 1.1 * dist(PIP, P0) tránh nhấp nháy 0/1
PINCH_THRESHOLD = 0.40         # Ngưỡng vào chụm đầu ngón cái–trỏ: d_norm(P4, P8) < 0.40
PINCH_RELEASE_THRESHOLD = 0.44 # Ngưỡng nhả chụm đầu ngón (hysteresis): chống nhấp nháy khi kéo thả
PINCH_FREEZE_THRESHOLD = 0.48  # Vùng sắp chụm đầu ngón: đóng băng tọa độ chuột tránh trượt điểm click
SIDE_PINCH_THRESHOLD = 0.28         # Chạm ngón cái dọc từ đốt 2 đến đầu ngón trỏ (đoạn P6–P7–P8)
SIDE_PINCH_RELEASE_THRESHOLD = 0.34 # Ngưỡng nhả chạm cạnh ngón trỏ (hysteresis)
SIDE_PINCH_FREEZE_THRESHOLD = 0.36  # Đóng băng chuột khi ngón cái sắp chạm cạnh đốt 2–3 ngón trỏ

# 5. Tham số tách luồng chống nhiễu (Hình 3.2)
STABILITY_FRAMES = 4           # Số khung liên tiếp tối thiểu khi hold_sec = 0
HOLD_DURATION_SEC = 0.8        # Thời gian giữ lệnh rời rạc (giây) trước khi kích hoạt (0.4–2.0s)
PENDING_GRACE_FRAMES = 5       # Số khung đệm bỏ qua nhiễu thoáng qua trước khi xả kéo thả / ngắt nét (~150 ms)
COOLDOWN_SEC = 0.6             # Thời gian chờ giữa 2 lệnh rời rạc (0.5–0.8 giây)
ESC_HOLD_SEC = 0.9             # Tham số dự phòng (không dùng trong chế độ thống nhất)
CLEAR_HOLD_SEC = 1.0           # Giữ xòe 5 ngón ~1.0s để xóa sạch nét vẽ trên màn hình
DRAW_TOGGLE_HOLD_SEC = 3.0     # Giữ ký hiệu Trỏ + Út đủ 3.0s để Bật / Tắt chế độ Bút vẽ
MINI_TOGGLE_HOLD_SEC = 1.2     # Giữ nắm tay (FIST) đủ 1.2s để Thu gọn / Mở rộng giao diện
DRAG_HOLD_SEC = 0.35         # Giữ chụm > 0.35s để chuyển từ Click sang Kéo thả

# 6. Tham số làm mượt con trỏ chuột (EMA + Dead-zone)
EMA_ALPHA = 0.42             # Hệ số làm mượt EMA cho chuột (nhạy, bám tay mượt không bị trễ)
DRAW_EMA_ALPHA = 0.58        # Hệ số EMA nhạy hơn cho bút vẽ để bám kịp nét khi di chuyển nhanh
DEAD_ZONE_PX = 4.0           # Bỏ qua rung nhỏ dưới 3–5 pixel
