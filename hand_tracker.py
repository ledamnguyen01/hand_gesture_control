"""
hand_tracker.py — Phát hiện bàn tay và quy đổi 21 điểm mốc sang tọa độ pixel.
Phụ trách: Lê Đàm Nguyên.

Lưu ý quan trọng: MediaPipe trả về tọa độ chuẩn hóa trong [0, 1].
Module này quy đổi ngay sang tọa độ pixel (x_i, y_i) = (x_norm * W, y_norm * H)
để tránh méo tỉ lệ 4:3 hoặc 16:9 khi xoay cổ tay ở công thức (3.1).
"""

import os
import time
import urllib.request

import cv2
import mediapipe as mp
import numpy as np

import config

# Đường dẫn model MediaPipe Tasks (dùng khi cài mediapipe >= 0.10.30 / 1.x trên Python 3.13+)
HAND_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "models", "hand_landmarker.task"
)

# Các cặp chỉ số khớp tay nối thành khung xương (21 đoạn của MediaPipe Hands)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),         # Ngón cái
    (0, 5), (5, 6), (6, 7), (7, 8),         # Ngón trỏ
    (5, 9), (9, 10), (10, 11), (11, 12),    # Ngón giữa
    (9, 13), (13, 14), (14, 15), (15, 16),  # Ngón áp út
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # Ngón út & lòng bàn tay
]

FINGERTIP_IDS = {0, 4, 8, 12, 16, 20}


def _ensure_model_file(model_path: str = DEFAULT_MODEL_PATH) -> str:
    """Đảm bảo tệp hand_landmarker.task tồn tại (tự động tải nếu chưa có)."""
    if os.path.isfile(model_path) and os.path.getsize(model_path) > 0:
        return model_path
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    urllib.request.urlretrieve(HAND_LANDMARKER_MODEL_URL, model_path)
    return model_path


class HandTracker:
    """Bọc gọn MediaPipe Hands (tương thích cả API cũ mp.solutions lẫn API mới mp.tasks)."""

    def __init__(
        self,
        max_hands: int = config.MP_MAX_HANDS,
        min_det_conf: float = config.MP_MIN_DETECTION_CONF,
        min_track_conf: float = config.MP_MIN_TRACKING_CONF,
        model_path: str = DEFAULT_MODEL_PATH,
    ):
        self._use_tasks = not hasattr(mp, "solutions")
        self._last_timestamp_ms = 0

        if not self._use_tasks:
            self._mp_hands = mp.solutions.hands
            self._hands = self._mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=max_hands,
                model_complexity=0,
                min_detection_confidence=min_det_conf,
                min_tracking_confidence=min_track_conf,
            )
            self._landmarker = None
        else:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            resolved_model = _ensure_model_file(model_path)
            options = mp_vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=resolved_model),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_hands=max_hands,
                min_hand_detection_confidence=min_det_conf,
                min_hand_presence_confidence=min_det_conf,
                min_tracking_confidence=min_track_conf,
            )
            self._hands = None
            self._landmarker = mp_vision.HandLandmarker.create_from_options(options)

    def detect(self, frame_rgb: np.ndarray) -> list[tuple[float, float]] | None:
        """
        Phát hiện bàn tay trên ảnh RGB (giữ nguyên độ phân giải 640×480 để bắt tốt bàn tay ở xa)
        và trả về 21 tọa độ pixel [(x0, y0), ..., (x20, y20)]. Trả về None nếu không thấy tay.
        """
        if frame_rgb is None or frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3:
            return None
        h, w, _ = frame_rgb.shape

        if not self._use_tasks:
            results = self._hands.process(frame_rgb)
            if not results.multi_hand_landmarks:
                return None
            hand_lms = results.multi_hand_landmarks[0].landmark
        else:
            rgb_contig = np.ascontiguousarray(frame_rgb, dtype=np.uint8)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_contig)
            ts_ms = max(int(time.monotonic() * 1000), self._last_timestamp_ms + 1)
            self._last_timestamp_ms = ts_ms
            results = self._landmarker.detect_for_video(mp_image, ts_ms)
            if not results.hand_landmarks:
                return None
            hand_lms = results.hand_landmarks[0]

        # Quy đổi [0, 1] -> pixel (x*W, y*H) để giữ đúng tỉ lệ khoảng cách 2 chiều
        landmarks_px = [(lm.x * w, lm.y * h) for lm in hand_lms]
        return landmarks_px

    @staticmethod
    def get_roi_rect(width: int = config.FRAME_WIDTH, height: int = config.FRAME_HEIGHT) -> tuple[int, int, int, int]:
        """Trả về tọa độ (x1, y1, x2, y2) của vùng quan tâm ROI đã co lề (tương thích cả 4:3 và 16:9)."""
        if width == config.FRAME_WIDTH and height == config.FRAME_HEIGHT:
            ml, mt, mr, mb = config.ROI_MARGIN
            return (ml, mt, width - mr, height - mb)
        ml = max(24, int(width * 0.075))
        mr = max(24, int(width * 0.075))
        mt = max(20, int(height * 0.08))
        mb = max(24, int(height * 0.09))
        return (ml, mt, width - mr, height - mb)

    def draw_overlay(
        self,
        frame_bgr: np.ndarray,
        landmarks_px: list[tuple[float, float]] | None,
        draw_roi: bool = True,
    ) -> np.ndarray:
        """Vẽ khung ROI và khung xương 21 điểm mốc trực tiếp lên ảnh hiển thị."""
        h, w, _ = frame_bgr.shape
        if draw_roi:
            x1, y1, x2, y2 = self.get_roi_rect(w, h)
            cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (180, 180, 180), 1)

        if landmarks_px is None:
            return frame_bgr

        # Vẽ các đoạn nối xương bàn tay
        for a, b in HAND_CONNECTIONS:
            pa = (int(landmarks_px[a][0]), int(landmarks_px[a][1]))
            pb = (int(landmarks_px[b][0]), int(landmarks_px[b][1]))
            cv2.line(frame_bgr, pa, pb, (60, 60, 60), 2)

        # Vẽ 21 điểm mốc (đánh dấu đậm hơn ở cổ tay và 5 đầu ngón tay)
        for idx, (x, y) in enumerate(landmarks_px):
            pt = (int(x), int(y))
            if idx in FINGERTIP_IDS:
                cv2.circle(frame_bgr, pt, 5, (0, 140, 255), -1)
            else:
                cv2.circle(frame_bgr, pt, 3, (255, 255, 255), -1)
                cv2.circle(frame_bgr, pt, 3, (40, 40, 40), 1)

        return frame_bgr

    def close(self) -> None:
        """Giải phóng tài nguyên MediaPipe khi đóng ứng dụng."""
        if self._hands is not None:
            self._hands.close()
        if self._landmarker is not None:
            self._landmarker.close()
