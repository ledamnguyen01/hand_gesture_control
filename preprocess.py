"""
preprocess.py — Thu nhận và tiền xử lý ảnh số (Chương 1 & Chương 2).
Phụ trách: Lê Đàm Nguyên.

Các bước hỗ trợ bật/tắt độc lập để đối chứng thực nghiệm với ảnh gốc (Bảng 4.2):
  1. Chuẩn hóa kích thước 640x480 và lật gương (cv2.flip).
  2. Lọc nhiễu miền không gian: GaussianBlur / medianBlur.
  3. Cải thiện sáng & tương phản: Biến đổi Gamma (LUT) / CLAHE trên kênh sáng Y của YCrCb.
  4. Chuyển hệ màu BGR -> RGB cho MediaPipe Hands.
"""

import time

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
    elif method == "gamma_dark":
        y_ch = cv2.LUT(y_ch, _get_gamma_lut(config.GAMMA_OVEREXPOSED))
    elif method == "clahe":
        y_ch = _CLAHE.apply(y_ch)

    merged = cv2.merge((y_ch, cr_ch, cb_ch))
    return cv2.cvtColor(merged, cv2.COLOR_YCrCb2BGR)


def preprocess_pipeline(
    frame_bgr: np.ndarray,
    denoise_mode: str = "none",
    light_mode: str = "none",
    target_size: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Chạy đầy đủ luồng tiền xử lý và trả về cặp (processed_bgr, processed_rgb).
    - target_size: kích thước (width, height) mục tiêu; mặc định dùng (FRAME_WIDTH, FRAME_HEIGHT).
    - processed_bgr: dùng để vẽ overlay / hiển thị trên OpenCV hoặc Tkinter.
    - processed_rgb: đầu vào chuẩn màu RGB cho MediaPipe Hands.
    """
    if target_size is None:
        w, h = config.FRAME_WIDTH, config.FRAME_HEIGHT
    else:
        w, h = target_size
    img = prepare_frame(frame_bgr, width=w, height=h)
    img = apply_denoise(img, method=denoise_mode)
    img = apply_lighting(img, method=light_mode)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img, img_rgb


class AutoPreprocessSelector:
    """
    Tự động phân tích chất lượng khung hình webcam định kỳ (mỗi ~0.6s trên ảnh thu nhỏ 160×120)
    để chọn đúng bộ lọc Chương 2 cần thiết (Gaussian / Median / Gamma / CLAHE) kèm ngưỡng trễ
    (hysteresis) chống bật/tắt nhấp nháy ở vùng biên ánh sáng.
    """

    def __init__(self, check_interval_sec: float = 0.6):
        self.check_interval_sec = max(0.1, float(check_interval_sec))
        self._last_check_ts: float = -1e9
        self.denoise_mode: str = "none"
        self.light_mode: str = "none"
        self.label: str = "Ảnh gốc (Ánh sáng tốt)"
        self.metrics: dict[str, float] = {}

    def reset(self) -> None:
        self._last_check_ts = -1e9
        self.denoise_mode = "none"
        self.light_mode = "none"
        self.label = "Ảnh gốc (Ánh sáng tốt)"
        self.metrics = {}

    @staticmethod
    def _format_label(denoise_mode: str, light_mode: str, reason_light: str, reason_noise: str) -> str:
        names = []
        reasons = []
        if denoise_mode == "median":
            names.append("Median")
            reasons.append(reason_noise or "nhiễu hạt")
        elif denoise_mode == "gaussian":
            names.append("Gaussian")
            reasons.append(reason_noise or "nhiễu mịn")

        if light_mode == "gamma":
            names.append("Gamma")
            reasons.append(reason_light or "thiếu sáng")
        elif light_mode == "gamma_dark":
            names.append(f"Gamma γ={config.GAMMA_OVEREXPOSED}")
            reasons.append(reason_light or "cháy sáng")
        elif light_mode == "clahe":
            names.append("CLAHE")
            reasons.append(reason_light or "ngược sáng")

        if not names:
            return "Ảnh gốc (Ánh sáng tốt)"
        return f"{' + '.join(names)} ({', '.join(reasons)})"

    def select(
        self,
        frame_bgr: np.ndarray,
        now: float | None = None,
        force: bool = False,
    ) -> tuple[str, str, str]:
        """
        Đánh giá khung hình gốc và trả về (denoise_mode, light_mode, nhãn hiển thị tiếng Việt).
        Chỉ tính toán lại sau mỗi check_interval_sec để không ảnh hưởng FPS.
        """
        now = time.monotonic() if now is None else now
        if not force and (now - self._last_check_ts) < self.check_interval_sec:
            return self.denoise_mode, self.light_mode, self.label

        self._last_check_ts = now

        # Thu nhỏ về 160x120 để đo độ sáng & tương phản (~< 0.5 ms trên CPU)
        small = cv2.resize(frame_bgr, (160, 120), interpolation=cv2.INTER_AREA)
        y_small = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)[:, :, 0]

        mean_y = float(np.mean(y_small))
        std_y = float(np.std(y_small))
        dark_ratio = float(np.mean(y_small < 60))
        bright_ratio = float(np.mean(y_small > 210))
        backlit_enter = (dark_ratio > 0.14) and (bright_ratio > 0.10)
        backlit_exit = (dark_ratio > 0.09) and (bright_ratio > 0.06)
        is_overexposed = (mean_y > 180.0) or (bright_ratio > 0.45 and dark_ratio < 0.05)

        # Cắt vùng 160x120 ở trung tâm ảnh GỐC và chỉ đo nhiễu trên VÙNG PHẲNG (gradient Sobel nhỏ)
        # để tránh nhận nhầm áo kẻ sọc / văn bản / cạnh ngón tay sắc nét thành nhiễu hạt
        h, w = frame_bgr.shape[:2]
        cw, ch = min(160, w), min(120, h)
        cx1, cy1 = (w - cw) // 2, (h - ch) // 2
        crop = frame_bgr[cy1 : cy1 + ch, cx1 : cx1 + cw]
        y_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb)[:, :, 0]
        med = cv2.medianBlur(y_crop, 3)
        diff = cv2.absdiff(y_crop, med)

        gx = cv2.Sobel(med, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(med, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.abs(gx) + np.abs(gy)
        flat_mask = grad_mag < 35.0
        if int(np.count_nonzero(flat_mask)) >= 200:
            flat_diff = diff[flat_mask]
            noise_score = float(np.mean(flat_diff))
            impulse_ratio = float(np.mean(flat_diff > 25))
        else:
            # Nếu toàn khung là họa tiết dày đặc không có vùng phẳng -> không kích hoạt lọc làm mờ
            noise_score = 0.0
            impulse_ratio = 0.0

        self.metrics = {
            "mean_y": mean_y,
            "std_y": std_y,
            "noise_score": noise_score,
            "impulse_ratio": impulse_ratio,
        }

        # 1) Chọn lọc sáng (có hysteresis đầy đủ cho cả Gamma, Gamma hạ sáng và CLAHE ngược sáng)
        reason_light = ""
        if self.light_mode == "gamma":
            if backlit_enter:
                new_light = "clahe"
                reason_light = "ngược sáng"
            elif is_overexposed:
                new_light = "gamma_dark"
                reason_light = "cháy sáng"
            elif mean_y <= 108.0:
                new_light = "gamma"
                reason_light = "thiếu sáng"
            elif std_y < 28.0:
                new_light = "clahe"
                reason_light = "tương phản thấp"
            else:
                new_light = "none"
        elif self.light_mode == "gamma_dark":
            if backlit_enter:
                new_light = "clahe"
                reason_light = "ngược sáng"
            elif mean_y >= 165.0 or bright_ratio > 0.35:
                new_light = "gamma_dark"
                reason_light = "cháy sáng"
            elif mean_y < 95.0:
                new_light = "gamma"
                reason_light = "thiếu sáng"
            else:
                new_light = "none"
        elif self.light_mode == "clahe":
            if backlit_exit:
                new_light = "clahe"
                reason_light = "ngược sáng"
            elif is_overexposed:
                new_light = "gamma_dark"
                reason_light = "cháy sáng"
            elif std_y < 34.0:
                new_light = "clahe"
                reason_light = "tương phản thấp"
            elif mean_y < 95.0:
                new_light = "gamma"
                reason_light = "thiếu sáng"
            else:
                new_light = "none"
        else:
            if backlit_enter:
                new_light = "clahe"
                reason_light = "ngược sáng"
            elif is_overexposed:
                new_light = "gamma_dark"
                reason_light = "cháy sáng"
            elif mean_y < 95.0:
                new_light = "gamma"
                reason_light = "thiếu sáng"
            elif std_y < 28.0:
                new_light = "clahe"
                reason_light = "tương phản thấp"
            else:
                new_light = "none"

        # 2) Chọn lọc khử nhiễu (có hysteresis)
        reason_noise = ""
        if self.denoise_mode == "median":
            if impulse_ratio >= 0.004:
                new_denoise = "median"
                reason_noise = "nhiễu hạt"
            elif noise_score >= 3.8:
                new_denoise = "gaussian"
                reason_noise = "nhiễu mịn"
            else:
                new_denoise = "none"
        elif self.denoise_mode == "gaussian":
            if impulse_ratio >= 0.008:
                new_denoise = "median"
                reason_noise = "nhiễu hạt"
            elif noise_score >= 2.8:
                new_denoise = "gaussian"
                reason_noise = "nhiễu mịn"
            else:
                new_denoise = "none"
        else:
            if impulse_ratio >= 0.008:
                new_denoise = "median"
                reason_noise = "nhiễu hạt"
            elif noise_score >= 3.8:
                new_denoise = "gaussian"
                reason_noise = "nhiễu mịn"
            else:
                new_denoise = "none"

        self.denoise_mode = new_denoise
        self.light_mode = new_light
        self.label = self._format_label(new_denoise, new_light, reason_light, reason_noise)
        return self.denoise_mode, self.light_mode, self.label
