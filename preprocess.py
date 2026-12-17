"""
preprocess.py — Thu nhận và tiền xử lý ảnh số (Chương 1 & Chương 2).
Phụ trách: Lê Đàm Nguyên.

Các bước hỗ trợ bật/tắt độc lập để đối chứng thực nghiệm với ảnh gốc (Bảng 4.2):
  1. Chuẩn hóa kích thước 640x480 và lật gương (cv2.flip).
  2. Lọc nhiễu miền không gian: GaussianBlur / medianBlur.
  3. Cải thiện sáng & tương phản: Biến đổi Gamma (LUT) / CLAHE trên kênh sáng Y của YCrCb.
  4. Chuyển hệ màu BGR -> RGB cho MediaPipe Hands.
"""

import cv2
import numpy as np

import config

# Khởi tạo sẵn bảng tra (Lookup Table) cho biến đổi Gamma để chạy nhanh thời gian thực
_GAMMA_LUT_CACHE = {}

# Khởi tạo sẵn đối tượng CLAHE dùng lại qua từng khung hình
_CLAHE = cv2.createCLAHE(
    clipLimit=config.CLAHE_CLIP_LIMIT,
    tileGridSize=config.CLAHE_TILE_GRID,
)


def _get_gamma_lut(gamma: float) -> np.ndarray:
    """Tạo bảng tra 256 mức xám cho công thức s = 255 * (r / 255)^gamma (Chương 2)."""
    if gamma not in _GAMMA_LUT_CACHE:
        r = np.arange(256, dtype=np.float32) / 255.0
        s = np.clip((r ** gamma) * 255.0, 0, 255).astype(np.uint8)
        _GAMMA_LUT_CACHE[gamma] = s
    return _GAMMA_LUT_CACHE[gamma]


def prepare_frame(
    frame_bgr: np.ndarray,
    width: int = config.FRAME_WIDTH,
    height: int = config.FRAME_HEIGHT,
) -> np.ndarray:
    """Chuẩn hóa kích thước khung hình và lật gương theo trục ngang (Chương 1)."""
    if frame_bgr.shape[1] != width or frame_bgr.shape[0] != height:
        frame_bgr = cv2.resize(frame_bgr, (width, height))
    return cv2.flip(frame_bgr, 1)


def apply_denoise(
    frame_bgr: np.ndarray,
    method: str = "none",
    ksize: int = config.DENOISE_KSIZE,
) -> np.ndarray:
    """
    Lọc làm trơn khử nhiễu miền không gian (Chương 2):
      - "none": giữ nguyên ảnh gốc.
      - "gaussian": lọc tuyến tính theo phân phối Gaussian (mịn nhiễu tự nhiên).
      - "median": lọc phi tuyến trung vị (khử nhiễu hạt muối tiêu tốt, ít mờ biên).
    """
    if method == "gaussian":
        return cv2.GaussianBlur(frame_bgr, (ksize, ksize), 0)
    if method == "median":
        return cv2.medianBlur(frame_bgr, ksize)
    return frame_bgr


def apply_lighting(
    frame_bgr: np.ndarray,
    method: str = "none",
    gamma: float = config.GAMMA_VALUE,
) -> np.ndarray:
    """
    Cải thiện độ sáng và tương phản khi phòng thiếu sáng (Chương 2):
      - "none": giữ nguyên ảnh gốc.
      - "gamma": kéo sáng vùng tối trên kênh độ sáng Y (YCrCb) để không lệch màu da.
      - "clahe": cân bằng lược đồ xám cục bộ trên kênh độ sáng Y (YCrCb).
    """
    if method == "none":
        return frame_bgr

    # Tách kênh độ sáng Y trong không gian YCrCb để giữ nguyên sắc độ Cr, Cb của màu da
    ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
    y_ch, cr_ch, cb_ch = cv2.split(ycrcb)

    if method == "gamma":
        y_ch = cv2.LUT(y_ch, _get_gamma_lut(gamma))
    elif method == "clahe":
        y_ch = _CLAHE.apply(y_ch)

    merged = cv2.merge((y_ch, cr_ch, cb_ch))
    return cv2.cvtColor(merged, cv2.COLOR_YCrCb2BGR)


def preprocess_pipeline(
    frame_bgr: np.ndarray,
    denoise_mode: str = "none",
    light_mode: str = "none",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Chạy đầy đủ luồng tiền xử lý và trả về cặp (processed_bgr, processed_rgb).
    - processed_bgr: dùng để vẽ overlay / hiển thị trên OpenCV hoặc Tkinter.
    - processed_rgb: đầu vào chuẩn màu RGB cho MediaPipe Hands.
    """
    img = prepare_frame(frame_bgr)
    img = apply_denoise(img, method=denoise_mode)
    img = apply_lighting(img, method=light_mode)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img, img_rgb
