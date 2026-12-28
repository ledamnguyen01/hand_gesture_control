"""
config.py — Tập trung toàn bộ hằng số và tham số khởi điểm của hệ thống.
Khớp với các dải tham số trình bày trong báo cáo (Phần 2 & Phần 3).
"""

# 1. Cấu hình khung hình webcam (Chương 1)
# Dùng chuẩn 640x480 để đảm bảo 30 FPS ổn định trên mọi webcam laptop (tránh tụt về 10 FPS YUY2 ở 720p)
CAMERA_INDEX = 0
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
PINCH_FREEZE_THRESHOLD = 0.45     # Vùng sắp chụm đầu ngón: đóng băng sát lúc chạm, tránh khóa nhầm khi rê tay
SIDE_PINCH_THRESHOLD = 0.22       # Chạm ngón cái vào cạnh đốt 2–3 ngón trỏ (chỉ kích hoạt khi ngón giữa gập)
SIDE_PINCH_RELEASE_THRESHOLD = 0.28
SIDE_PINCH_FREEZE_THRESHOLD = 0.28

# 5. Tham số tách luồng chống nhiễu (Hình 3.2)
STABILITY_FRAMES = 4              # Số khung liên tiếp tối thiểu khi hold_sec = 0
HOLD_DURATION_SEC = 0.4           # Thời gian giữ lệnh rời rạc mặc định (slide / loa / undo)
HOLD_GRACE_FRAMES = 2             # Bỏ qua tối đa 2 khung UNKNOWN thoáng qua khi đang giữ lệnh để không tụt tiến độ
PENDING_GRACE_FRAMES = 5          # Số khung đệm bỏ qua nhiễu thoáng qua trước khi xả kéo thả / ngắt nét
COOLDOWN_SEC = 0.55               # Thời gian chờ giữa 2 lệnh rời rạc
CLEAR_HOLD_SEC = 1.0              # Giữ xòe 5 ngón 1.0s để xóa sạch nét vẽ trên màn hình (tách riêng slider)
DRAW_TOGGLE_HOLD_SEC = 1.2        # Giữ ký hiệu Trỏ + Út đủ 1.2s để Bật / Tắt chế độ Bút vẽ
MINI_TOGGLE_HOLD_SEC = 1.2        # Giữ Nắm tay đủ 1.2s để Thu gọn / Mở rộng cửa sổ (vẫn ngắt chuột/bút ngay khi nắm)
DRAG_HOLD_SEC = 0.35              # Giữ chụm > 0.35s để chuyển từ Click sang Kéo thả

# 6. Tham số làm mượt con trỏ chuột (Adaptive EMA theo vận tốc + Dead-zone hình tròn)
EMA_ALPHA = 0.42                  # Hệ số EMA tham chiếu mặc định
EMA_ALPHA_MIN = 0.32              # Rê chậm nhắm nút nhỏ -> α = 0.32 vừa đầm tay vừa phản hồi ngay không trơ
EMA_ALPHA_MAX = 0.85              # Vẩy tay nhanh qua màn hình -> α = 0.85 bám sát tức thì, không lê đuôi
EMA_SPEED_LOW_PX = 4.0            # Biên vận tốc thấp (px/khung) bắt đầu tăng α
EMA_SPEED_HIGH_PX = 40.0          # Biên vận tốc cao (px/khung) đạt α tối đa
DRAW_EMA_ALPHA = 0.58             # Hệ số EMA nhạy hơn cho bút vẽ để bám kịp nét khi di chuyển nhanh
DEAD_ZONE_PX = 2.0                # Bỏ qua rung cực nhỏ dưới 2 pixel
