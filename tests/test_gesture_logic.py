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
from preprocess import preprocess_pipeline, AutoPreprocessSelector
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

    def test_auto_preprocess_selector_detects_dark_backlit_and_noisy_frames(self):
        sel = AutoPreprocessSelector(check_interval_sec=0.5)

        # 1) Ảnh tối đều (mean_y ~ 40) -> tự chọn Gamma
        dark = np.full((240, 320, 3), 40, dtype=np.uint8)
        d, l, lbl = sel.select(dark, now=1.0)
        self.assertEqual(l, "gamma")
        self.assertIn("Gamma", lbl)

        # 2) Ảnh ngược sáng (nửa rất tối < 30, nửa rất chói > 235) -> tự chọn CLAHE
        backlit = np.zeros((240, 320, 3), dtype=np.uint8)
        backlit[:, :160] = 20
        backlit[:, 160:] = 240
        d, l, lbl = sel.select(backlit, now=2.0)
        self.assertEqual(l, "clahe")
        self.assertIn("CLAHE", lbl)

        # 3) Ảnh có nhiễu hạt muối tiêu mạnh -> tự chọn Median
        rng = np.random.default_rng(42)
        noisy = np.full((240, 320, 3), 140, dtype=np.uint8)
        # Tạo gradient nhẹ để tương phản bình thường
        noisy[:, :160] = 95
        noisy[:, 160:] = 185
        salt = rng.random((240, 320)) < 0.04
        pepper = rng.random((240, 320)) < 0.04
        noisy[salt] = 255
        noisy[pepper] = 0
        d, l, lbl = sel.select(noisy, now=3.0)
        self.assertEqual(d, "median")
        self.assertIn("Median", lbl)

        # 4) Ảnh quá sáng / cháy sáng (mean_y ~ 225) -> tự chọn Gamma hạ sáng (gamma_dark)
        over = np.full((240, 320, 3), 225, dtype=np.uint8)
        d, l, lbl = sel.select(over, now=4.0)
        self.assertEqual(l, "gamma_dark")
        self.assertIn("cháy sáng", lbl)

        # 5) Ảnh sạch, ánh sáng và tương phản tốt -> Ảnh gốc (none, none)
        clean = np.zeros((240, 320, 3), dtype=np.uint8)
        clean[:, :160] = 95
        clean[:, 160:] = 185
        d, l, lbl = sel.select(clean, now=5.0)
        self.assertEqual((d, l), ("none", "none"))
        self.assertIn("Ảnh gốc", lbl)

    def test_auto_preprocess_ignores_clean_striped_texture(self):
        """Ảnh sạch có sọc mảnh 2 px (như áo kẻ sọc/chữ bảng) KHÔNG được kích hoạt nhầm Median/Gaussian."""
        sel = AutoPreprocessSelector(check_interval_sec=0.5)
        striped = np.full((240, 320, 3), 100, dtype=np.uint8)
        for col in range(0, 320, 4):
            striped[:, col : col + 2] = 180
        d, l, _ = sel.select(striped, now=1.0, force=True)
        self.assertEqual(d, "none")
        self.assertEqual(l, "none")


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
            ("UNDO_SIGN", make_synthetic_hand((0, 0, 0, 0, 1))),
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
        # Đang chụm giữ (was_pinching=True), ngón trỏ hơi cong xuống khiến fingers=[0,0,0,0,0] và d_norm=0.39 < 0.44
        feats = {"fingers": [0, 0, 0, 0, 0], "pinch_dist": 0.39, "thumb_dir": "neutral"}
        self.assertEqual(classify_raw_gesture(feats, was_pinching=True), "PINCH")
        # Khi mở rộng >= 0.44 -> thoát PINCH bình thường
        feats_open = {"fingers": [0, 0, 0, 0, 0], "pinch_dist": 0.45, "thumb_dir": "neutral"}
        self.assertEqual(classify_raw_gesture(feats_open, was_pinching=True), "FIST")

    def test_pinch_tolerates_relaxed_middle_finger(self):
        # Khi chụm cái–trỏ tự nhiên, ngón giữa hơi nhếch lên (fingers[2]=1) nhưng d_norm < PINCH_THRESHOLD vẫn nhận PINCH
        feats = {"fingers": [1, 1, 1, 0, 0], "pinch_dist": 0.35, "thumb_dir": "up"}
        self.assertEqual(classify_raw_gesture(feats, was_pinching=False), "PINCH")
        # Nhưng nếu giơ 2 ngón bình thường (d_norm lớn) vẫn nhận TWO_FINGERS
        feats_two = {"fingers": [0, 1, 1, 0, 0], "pinch_dist": 0.85, "thumb_dir": "neutral"}
        self.assertEqual(classify_raw_gesture(feats_two, was_pinching=False), "TWO_FINGERS")

    def test_thumb_touching_index_second_joint_triggers_pinch(self):
        # Giơ thẳng ngón trỏ (ONE_FINGER) nhưng đầu ngón cái P4 chạm vào đốt thứ 2 (giữa P6 và P7)
        lms = make_synthetic_hand((1, 1, 0, 0, 0))
        p6, p7 = lms[6], lms[7]
        # Đặt đầu ngón cái P4 ngay sát cạnh đốt 2–3 ngón trỏ (cách đầu ngón P8 khá xa)
        lms[4] = ((p6[0] + p7[0]) * 0.5 - 10.0, (p6[1] + p7[1]) * 0.5)
        feats = compute_features(lms)
        self.assertGreater(feats["pinch_dist"], config.PINCH_THRESHOLD)
        self.assertLess(feats["side_pinch_dist"], config.SIDE_PINCH_THRESHOLD)
        self.assertEqual(classify_raw_gesture(feats, was_pinching=False), "PINCH")

        # Nếu đầu ngón cái P4 tụt xuống dưới đốt 2 (gần khớp gốc P5) -> KHÔNG được nhận PINCH
        p5 = lms[5]
        lms[4] = (p5[0] - 8.0, p5[1] + 5.0)
        feats_below = compute_features(lms)
        self.assertEqual(classify_raw_gesture(feats_below, was_pinching=False), "ONE_FINGER")

        # Khi đang nắm tay (ngón trỏ gập fingers[1]=0, ngón cái sát ngón trỏ) -> KHÔNG nhận nhầm PINCH
        feats_closing_fist = {
            "fingers": [1, 0, 0, 0, 0],
            "pinch_dist": 0.25,
            "side_pinch_dist": 0.15,
            "thumb_dir": "neutral",
        }
        self.assertNotEqual(classify_raw_gesture(feats_closing_fist, was_pinching=False), "PINCH")

    def test_side_pinch_does_not_conflict_with_two_finger_scroll(self):
        """Khi giơ 2 ngón cuộn (fingers[2]=1) mà ngón cái khép cạnh đốt 2 ngón trỏ -> phải nhận TWO_FINGERS, không nhận PINCH."""
        feats_scroll = {
            "fingers": [0, 1, 1, 0, 0],
            "pinch_dist": 0.65,
            "side_pinch_dist": 0.12,
            "thumb_dir": "neutral",
        }
        self.assertEqual(classify_raw_gesture(feats_scroll, was_pinching=False), "TWO_FINGERS")

    def test_fist_as_discrete_toggle_when_lock_disabled(self):
        st = GestureStabilizer(
            stability_frames=3,
            cooldown_sec=0.5,
            hold_sec=0.0,
            gesture_hold_secs={"FIST": 1.2},
            lock_on_fist=False,
        )
        st.update("FIST", now=10.0)
        st.update("FIST", now=10.4)
        r_mid = st.update("FIST", now=10.6)
        self.assertEqual(r_mid.status, "PENDING")
        self.assertAlmostEqual(r_mid.hold_progress, 0.5, places=2)
        r_done = st.update("FIST", now=11.25)
        self.assertEqual(r_done.status, "TRIGGERED")
        self.assertEqual(r_done.gesture, "FIST")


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

    def test_unknown_grace_frames_preserve_hold_progress(self):
        st = GestureStabilizer(
            stability_frames=3,
            cooldown_sec=0.5,
            hold_sec=0.4,
            hold_grace_frames=2,
        )
        st.update("THREE_FINGERS", now=10.00)
        st.update("THREE_FINGERS", now=10.15)
        # 2 khung UNKNOWN thoáng qua -> vẫn giữ nguyên tiến độ, KHÔNG tụt về 0%
        r_g1 = st.update("UNKNOWN", now=10.20)
        r_g2 = st.update("UNKNOWN", now=10.25)
        self.assertEqual(r_g1.status, "PENDING")
        self.assertEqual(r_g1.gesture, "THREE_FINGERS")
        self.assertGreater(r_g2.hold_progress, 0.5)
        # Quay lại cử chỉ đúng và đủ thời gian -> kích hoạt mượt mà
        r_trig = st.update("THREE_FINGERS", now=10.45)
        self.assertEqual(r_trig.status, "TRIGGERED")
        # Nếu mất dấu quá 2 khung UNKNOWN liên tiếp -> reset bình thường
        st.update("THREE_FINGERS", now=12.00)
        st.update("UNKNOWN", now=12.05)
        st.update("UNKNOWN", now=12.10)
        r_drop = st.update("UNKNOWN", now=12.15)
        self.assertEqual(r_drop.gesture, "UNKNOWN")
        self.assertEqual(r_drop.hold_progress, 0.0)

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

    def test_per_gesture_hold_duration_for_draw_sign(self):
        st = GestureStabilizer(
            stability_frames=3,
            cooldown_sec=0.5,
            hold_sec=0.0,
            gesture_hold_secs={"DRAW_SIGN": 3.0},
        )
        # DRAW_SIGN phải giữ đủ 3.0s mới kích hoạt
        st.update("DRAW_SIGN", now=10.0)
        st.update("DRAW_SIGN", now=11.0)
        r_mid = st.update("DRAW_SIGN", now=11.5)
        self.assertEqual(r_mid.status, "PENDING")
        self.assertAlmostEqual(r_mid.hold_progress, 0.5, places=2)
        r_done = st.update("DRAW_SIGN", now=13.05)
        self.assertEqual(r_done.status, "TRIGGERED")
        self.assertEqual(r_done.hold_progress, 1.0)

        # Các lệnh rời rạc khác vẫn giữ theo hold_sec mặc định (0.0s, đủ 3 khung sau cooldown)
        st.update("THREE_FINGERS", now=14.00)
        st.update("THREE_FINGERS", now=14.03)
        r_slide = st.update("THREE_FINGERS", now=14.06)
        self.assertEqual(r_slide.status, "TRIGGERED")


if __name__ == "__main__":
    unittest.main()
