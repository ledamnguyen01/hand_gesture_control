"""
tests/test_gesture_logic.py — Unit test tự động cho Chặng 1 (không cần webcam).
Kiểm chứng:
  1. Các phép tiền xử lý ảnh trong preprocess.py (giữ nguyên shape & uint8).
  2. Bất biến tỉ lệ và bất biến xoay 90° của công thức chuẩn hóa (3.1) trên tọa độ pixel.
  3. Phân loại chính xác đủ 8 cử chỉ (FIST, PINCH, ONE/TWO/THREE_FINGERS, THUMB_UP/DOWN, OPEN_PALM).
  4. Lưu đồ tách luồng Hình 3.2 (khóa Nắm tay reset, thao tác liên tục không cooldown, rời rạc không reset khi PENDING).
"""

import math
import unittest
import numpy as np

import config
from preprocess import preprocess_pipeline
from gesture_logic import (
    compute_features,
    classify_raw_gesture,
    GestureStabilizer,
)


def make_synthetic_hand(
    fingers_state=(1, 1, 1, 1, 1),
    pinch=False,
    thumb_dir="up",
    scale=1.0,
    angle_deg=0.0,
):
    """Tạo bộ 21 điểm mốc pixel giả lập theo cấu trúc giải phẫu bàn tay."""
    # Khung gốc tại cổ tay (0, 0), bàn tay hướng lên trên (trục y âm)
    pts = {
        0: (0.0, 0.0),
        1: (-30.0, -25.0),
        2: (-52.0, -55.0),
        3: (-72.0, -82.0),
        4: (-92.0, -108.0),
        5: (-32.0, -95.0),
        6: (-36.0, -135.0),
        7: (-38.0, -165.0),
        8: (-40.0, -195.0),
        9: (0.0, -100.0),      # S = ||P0 - P9|| = 100
        10: (0.0, -145.0),
        11: (0.0, -178.0),
        12: (0.0, -210.0),
        13: (30.0, -95.0),
        14: (34.0, -135.0),
        15: (36.0, -165.0),
        16: (38.0, -195.0),
        17: (58.0, -78.0),
        18: (68.0, -110.0),
        19: (74.0, -135.0),
        20: (80.0, -160.0),
    }

    # Gập các ngón có bit = 0 (đưa đầu ngón về gần lòng bàn tay hơn khớp PIP)
    if fingers_state[0] == 0:
        pts[3] = (-20.0, -72.0)
        pts[4] = (15.0, -75.0)  # Gần P17 hơn P3 -> gập ngón cái
    elif thumb_dir == "down":
        # Ngón cái duỗi chúc xuống (y4 > y2)
        pts[2] = (-45.0, -15.0)
        pts[3] = (-68.0, 20.0)
        pts[4] = (-85.0, 58.0)

    four_configs = [
        (1, 6, 7, 8, (-28.0, -78.0)),
        (2, 10, 11, 12, (0.0, -82.0)),
        (3, 14, 15, 16, (25.0, -78.0)),
        (4, 18, 19, 20, (48.0, -68.0)),
    ]
    for f_idx, pip, dip, tip, folded_pos in four_configs:
        if fingers_state[f_idx] == 0:
            pts[dip] = (folded_pos[0], folded_pos[1] - 6.0)
            pts[tip] = folded_pos

    if pinch:
        # Kéo đầu ngón cái P4 và đầu ngón trỏ P8 lại gần nhau (d_norm ~ 0.12 < 0.30)
        pts[4] = (-46.0, -142.0)
        pts[8] = (-38.0, -150.0)

    # Áp dụng phép tỉ lệ (scale) + xoay 2D (rotation) + dịch tâm vào giữa ảnh (320, 340)
    rad = math.radians(angle_deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    out = []
    for i in range(21):
        x, y = pts[i][0] * scale, pts[i][1] * scale
        xr = x * cos_a - y * sin_a + 320.0
        yr = x * sin_a + y * cos_a + 340.0
        out.append((xr, yr))
    return out


class TestPreprocess(unittest.TestCase):
    def test_all_preprocess_combinations_preserve_shape_and_dtype(self):
        dummy = np.random.randint(0, 256, size=(720, 1280, 3), dtype=np.uint8)
        for denoise in ("none", "gaussian", "median"):
            for light in ("none", "gamma", "clahe"):
                bgr, rgb = preprocess_pipeline(dummy, denoise_mode=denoise, light_mode=light)
                self.assertEqual(bgr.shape, (config.FRAME_HEIGHT, config.FRAME_WIDTH, 3))
                self.assertEqual(rgb.shape, (config.FRAME_HEIGHT, config.FRAME_WIDTH, 3))
                self.assertEqual(bgr.dtype, np.uint8)
                self.assertEqual(rgb.dtype, np.uint8)


class TestFeatureAndGesture(unittest.TestCase):
    def test_scale_and_rotation_invariance_in_pixel_space(self):
        h_base = make_synthetic_hand((1, 1, 1, 1, 1), scale=1.0, angle_deg=0.0)
        h_scaled_rot = make_synthetic_hand((1, 1, 1, 1, 1), scale=1.8, angle_deg=90.0)
        f1 = compute_features(h_base)
        f2 = compute_features(h_scaled_rot)
        self.assertAlmostEqual(f1["pinch_dist"], f2["pinch_dist"], places=5)
        self.assertEqual(f1["fingers"], f2["fingers"])

    def test_classify_all_core_gestures(self):
        cases = [
            ("FIST", make_synthetic_hand((0, 0, 0, 0, 0))),
            ("PINCH", make_synthetic_hand((1, 1, 0, 0, 0), pinch=True)),
            ("ONE_FINGER", make_synthetic_hand((0, 1, 0, 0, 0))),
            ("TWO_FINGERS", make_synthetic_hand((0, 1, 1, 0, 0))),
            ("THREE_FINGERS", make_synthetic_hand((0, 1, 1, 1, 0))),
            ("FOUR_FINGERS", make_synthetic_hand((0, 1, 1, 1, 1))),
            ("DRAW_SIGN", make_synthetic_hand((0, 1, 0, 0, 1))),
            ("THUMB_UP", make_synthetic_hand((1, 0, 0, 0, 0), thumb_dir="up")),
            ("THUMB_DOWN", make_synthetic_hand((1, 0, 0, 0, 0), thumb_dir="down")),
            ("OPEN_PALM", make_synthetic_hand((1, 1, 1, 1, 1))),
        ]
        for expected, lms in cases:
            feats = compute_features(lms)
            self.assertEqual(classify_raw_gesture(feats), expected, f"Failed for {expected}: {feats}")

    def test_neutral_horizontal_thumb_returns_unknown(self):
        lms = make_synthetic_hand((1, 0, 0, 0, 0), thumb_dir="up")
        # Đặt đầu ngón cái P4 ngang bằng khớp P2 -> thumb_dir == "neutral" -> không được tự tăng âm lượng
        p2x, p2y = lms[2]
        lms[3] = (p2x - 25.0, p2y)
        lms[4] = (p2x - 52.0, p2y + 2.0)
        feats = compute_features(lms)
        self.assertEqual(feats["thumb_dir"], "neutral")
        self.assertEqual(classify_raw_gesture(feats), "UNKNOWN")

    def test_pinch_hysteresis_prevents_fist_swallow_while_dragging(self):
        # Đang chụm giữ (was_pinching=True), ngón trỏ hơi cong xuống khiến fingers=[0,0,0,0,0] và d_norm=0.39 < 0.42
        feats = {"fingers": [0, 0, 0, 0, 0], "pinch_dist": 0.39, "thumb_dir": "neutral"}
        self.assertEqual(classify_raw_gesture(feats, was_pinching=True), "PINCH")
        # Khi mở rộng >= 0.42 -> thoát PINCH bình thường
        feats_open = {"fingers": [0, 0, 0, 0, 0], "pinch_dist": 0.45, "thumb_dir": "neutral"}
        self.assertEqual(classify_raw_gesture(feats_open, was_pinching=True), "FIST")


class TestGestureStabilizer(unittest.TestCase):
    def test_fist_and_pause_lock_and_reset(self):
        st = GestureStabilizer(stability_frames=3, cooldown_sec=0.5)
        r1 = st.update("FIST", now=1.0)
        self.assertEqual(r1.status, "LOCKED")
        self.assertTrue(r1.should_reset)

        r2 = st.update("ONE_FINGER", is_paused=True, now=1.1)
        self.assertEqual(r2.status, "LOCKED")
        self.assertTrue(r2.should_reset)

    def test_continuous_gesture_bypasses_cooldown(self):
        st = GestureStabilizer(stability_frames=4, cooldown_sec=0.6)
        for i in range(5):
            r = st.update("ONE_FINGER", continuous_gestures={"ONE_FINGER"}, now=1.0 + i * 0.03)
            self.assertEqual(r.status, "CONTINUOUS")
            self.assertFalse(r.should_reset)

    def test_discrete_requires_stability_and_cooldown_without_resetting(self):
        st = GestureStabilizer(stability_frames=3, cooldown_sec=0.5)
        # 2 khung đầu: PENDING và KHÔNG reset trạng thái
        r1 = st.update("TWO_FINGERS", now=1.00)
        r2 = st.update("TWO_FINGERS", now=1.03)
        self.assertEqual(r1.status, "PENDING")
        self.assertFalse(r1.should_reset)
        self.assertEqual(r2.status, "PENDING")
        self.assertFalse(r2.should_reset)

        # Khung thứ 3: kích hoạt TRIGGERED
        r3 = st.update("TWO_FINGERS", now=1.06)
        self.assertEqual(r3.status, "TRIGGERED")

        # Trong thời gian cooldown (< 0.5s): không kích hoạt lại
        for dt in (0.10, 0.13, 0.16):
            r_cd = st.update("TWO_FINGERS", now=1.06 + dt)
            self.assertEqual(r_cd.status, "PENDING")
            self.assertFalse(r_cd.should_reset)

        # Sau khi hết cooldown (>= 0.5s) và giữ đủ 3 khung mới: kích hoạt lại
        st.update("TWO_FINGERS", now=1.60)
        st.update("TWO_FINGERS", now=1.63)
        r_ok = st.update("TWO_FINGERS", now=1.66)
        self.assertEqual(r_ok.status, "TRIGGERED")

    def test_discrete_hold_duration_progress_and_trigger(self):
        st = GestureStabilizer(stability_frames=3, cooldown_sec=0.5, hold_sec=1.0)
        r1 = st.update("THREE_FINGERS", now=10.0)
        r2 = st.update("THREE_FINGERS", now=10.3)
        r3 = st.update("THREE_FINGERS", now=10.6)
        # Dù đã đủ 3 khung nhưng mới giữ 0.6s < 1.0s -> vẫn PENDING và báo hold_progress = 0.6
        self.assertEqual(r3.status, "PENDING")
        self.assertAlmostEqual(r3.hold_progress, 0.6, places=2)
        # Giữ đủ 1.0s -> TRIGGERED
        r4 = st.update("THREE_FINGERS", now=11.05)
        self.assertEqual(r4.status, "TRIGGERED")
        self.assertEqual(r4.hold_progress, 1.0)


if __name__ == "__main__":
    unittest.main()
