"""
tests/test_controllers.py — Unit test tự động cho các bộ điều khiển & UnifiedController.
Dùng giả lập backend (MockGUI / MockAudio / MockOverlay) nên không tác động chuột, loa hay màn hình thật.
Bao phủ cả các test biên: PENDING không kẹt drag/kẻ vệt rác/xóa nhầm/nuốt click, biên ROI an toàn FAILSAFE,
mặt nạ bitwise_or Chương 4 với viền LINE_AA, và Undo từng nét vẽ.
"""

import unittest
import cv2
import numpy as np

from controllers import (
    MouseController,
    PowerPointController,
    VolumeController,
    AirCanvasController,
    UnifiedController,
    SAFE_MARGIN_PX,
)


class MockGUI:
    def __init__(self):
        self.events = []

    def size(self):
        return (1920, 1080)

    def moveTo(self, x, y):
        self.events.append(("moveTo", x, y))

    def click(self):
        self.events.append(("click",))

    def mouseDown(self):
        self.events.append(("mouseDown",))

    def mouseUp(self):
        self.events.append(("mouseUp",))

    def scroll(self, amount):
        self.events.append(("scroll", amount))

    def press(self, key):
        self.events.append(("press", key))


class MockAudioEndpoint:
    def __init__(self, level=0.5):
        self.level = level

    def GetMasterVolumeLevelScalar(self):
        return self.level

    def SetMasterVolumeLevelScalar(self, val, _ctx):
        self.level = val


class MockOverlay:
    def __init__(self, screen_w=1920, screen_h=1080):
        self.screen_w = screen_w
        self.screen_h = screen_h
        self.segments = []
        self.laser_segments = []
        self.strokes = []
        self._current_stroke = None
        self.indicators = []
        self.cleared = 0
        self.saved = 0
        self.topmost_calls = 0

    def bring_to_top(self):
        self.topmost_calls += 1

    def begin_stroke(self):
        self._current_stroke = []
        self.strokes.append(self._current_stroke)

    def end_stroke(self):
        self._current_stroke = None

    def draw_segment(self, x1, y1, x2, y2, color_hex, width):
        seg = (x1, y1, x2, y2, color_hex, width)
        self.segments.append(seg)
        if self._current_stroke is None:
            self.begin_stroke()
        self._current_stroke.append(seg)

    def draw_laser_segment(self, x1, y1, x2, y2, width=8):
        self.laser_segments.append((x1, y1, x2, y2, width))

    def undo_last_stroke(self):
        self._current_stroke = None
        if self.strokes:
            self.strokes.pop()
            return True
        return False

    def update_pen_indicator(self, x, y, color_hex="#FF0000"):
        self.indicators.append((x, y, color_hex))

    def clear(self):
        self.cleared += 1
        self.strokes.clear()
        self._current_stroke = None

    def save_screenshot(self, output_dir="outputs"):
        self.saved += 1
        return f"{output_dir}/mock_screen.png"


class TestMouseController(unittest.TestCase):
    def test_freeze_near_pinch_and_click_vs_drag(self):
        gui = MockGUI()
        mc = MouseController(screen_size=(1920, 1080), gui_backend=gui)

        # Rê chuột bình thường (d_norm lớn) -> gọi moveTo
        mc.handle({"index_tip": (320.0, 240.0), "pinch_dist": 0.70}, "ONE_FINGER", now=1.0)
        self.assertEqual(gui.events[-1][0], "moveTo")
        count_after_move = len(gui.events)

        # Đưa vào vùng sắp chụm (< 0.42) -> đóng băng con trỏ (không gọi moveTo mới)
        mc.handle({"index_tip": (335.0, 255.0), "pinch_dist": 0.36}, "ONE_FINGER", now=1.03)
        self.assertEqual(len(gui.events), count_after_move)

        # Chụm nhanh (< 0.35s) rồi thả -> phát 1 click
        mc.handle({"index_tip": (335.0, 255.0), "pinch_dist": 0.20}, "PINCH", now=1.10)
        mc.handle({"index_tip": (335.0, 255.0), "pinch_dist": 0.70}, "ONE_FINGER", now=1.25)
        self.assertIn(("click",), gui.events)

        # Chụm giữ >= 0.35s -> mouseDown, thả ra -> mouseUp
        gui.events.clear()
        mc.handle({"index_tip": (320.0, 240.0), "pinch_dist": 0.20}, "PINCH", now=2.00)
        mc.handle({"index_tip": (350.0, 240.0), "pinch_dist": 0.20}, "PINCH", now=2.45)
        self.assertIn(("mouseDown",), gui.events)
        mc.reset()
        self.assertIn(("mouseUp",), gui.events)

    def test_roi_corners_clamped_away_from_failsafe_origin(self):
        gui = MockGUI()
        mc = MouseController(screen_size=(1920, 1080), gui_backend=gui)

        # Góc trên-trái ngoài ROI -> phải kẹp >= SAFE_MARGIN_PX (không bao giờ ra (0, 0))
        mc.handle({"index_tip": (0.0, 0.0), "pinch_dist": 0.80}, "ONE_FINGER", now=1.0)
        _, x_min, y_min = gui.events[-1]
        self.assertGreaterEqual(x_min, SAFE_MARGIN_PX)
        self.assertGreaterEqual(y_min, SAFE_MARGIN_PX)

        # Góc dưới-phải ngoài ROI -> phải kẹp <= screen - 1 - SAFE_MARGIN_PX
        mc.reset()
        mc.handle({"index_tip": (640.0, 480.0), "pinch_dist": 0.80}, "ONE_FINGER", now=2.0)
        _, x_max, y_max = gui.events[-1]
        self.assertLessEqual(x_max, 1920 - 1 - SAFE_MARGIN_PX)
        self.assertLessEqual(y_max, 1080 - 1 - SAFE_MARGIN_PX)

    def test_scroll_up_and_down(self):
        gui = MockGUI()
        mc = MouseController(screen_size=(1920, 1080), gui_backend=gui)
        mc.handle({"index_tip": (320.0, 240.0), "pinch_dist": 0.70}, "TWO_FINGERS", now=1.0)
        mc.handle({"index_tip": (320.0, 210.0), "pinch_dist": 0.70}, "TWO_FINGERS", now=1.1)
        self.assertEqual(gui.events[-1][0], "scroll")
        self.assertGreater(gui.events[-1][1], 0)
        mc.handle({"index_tip": (320.0, 245.0), "pinch_dist": 0.70}, "TWO_FINGERS", now=1.2)
        self.assertEqual(gui.events[-1][0], "scroll")
        self.assertLess(gui.events[-1][1], 0)

    def test_adaptive_ema_precision_vs_fast_sweep(self):
        gui = MockGUI()
        mc = MouseController(screen_size=(1920, 1080), gui_backend=gui)
        # Đặt vị trí ban đầu tại tâm ROI
        mc.handle({"index_tip": (320.0, 240.0), "pinch_dist": 0.80}, "ONE_FINGER", now=1.0)
        x0 = mc.ema_x
        # Di chậm 1.5 px trên ảnh (~5.3 px trên màn hình) -> α thấp (~0.34), dịch chuyển êm nhưng vẫn bám ngay
        mc.handle({"index_tip": (321.5, 240.0), "pinch_dist": 0.80}, "ONE_FINGER", now=1.03)
        slow_step = mc.ema_x - x0
        self.assertGreater(slow_step, 1.0)
        self.assertLess(slow_step, 3.0)

        # Vẩy nhanh 120 px trên ảnh (~420 px trên màn hình) -> α cao (0.85), bám sát tức thì
        x1 = mc.ema_x
        mc.handle({"index_tip": (441.5, 240.0), "pinch_dist": 0.80}, "ONE_FINGER", now=1.06)
        fast_step = mc.ema_x - x1
        self.assertGreater(fast_step, 300.0)

    def test_wider_pinch_freeze_locks_cursor_early(self):
        gui = MockGUI()
        mc = MouseController(screen_size=(1920, 1080), gui_backend=gui)
        mc.handle({"index_tip": (320.0, 240.0), "pinch_dist": 0.80, "side_pinch_dist": 0.80}, "ONE_FINGER", now=1.0)
        cnt = len(gui.events)
        # Vùng sắp chụm (0.43 < 0.45) và side pinch (0.26 < 0.28) đóng băng con trỏ sát nút
        mc.handle({"index_tip": (340.0, 250.0), "pinch_dist": 0.43, "side_pinch_dist": 0.60}, "ONE_FINGER", now=1.03)
        mc.handle({"index_tip": (345.0, 255.0), "pinch_dist": 0.70, "side_pinch_dist": 0.26}, "ONE_FINGER", now=1.06)
        self.assertEqual(len(gui.events), cnt)


class TestPowerPointController(unittest.TestCase):
    def test_three_and_four_fingers_slide_keys(self):
        gui = MockGUI()
        ppt = PowerPointController(gui_backend=gui)
        ppt.handle_discrete("THREE_FINGERS")
        ppt.handle_discrete("FOUR_FINGERS")
        self.assertEqual(gui.events, [("press", "right"), ("press", "left")])


class TestVolumeController(unittest.TestCase):
    def test_volume_step_and_clamping(self):
        ep = MockAudioEndpoint(level=0.98)
        vc = VolumeController(step=0.05, endpoint=ep)
        vc.handle_discrete("THUMB_UP")
        self.assertAlmostEqual(ep.level, 1.0)
        vc.handle_discrete("THUMB_DOWN")
        self.assertAlmostEqual(ep.level, 0.95)


class TestAirCanvasController(unittest.TestCase):
    def test_draw_on_screen_reset_stroke_undo_eraser_and_bitwise_overlay(self):
        ov = MockOverlay()
        ac = AirCanvasController(width=160, height=120, overlay=ov, screen_size=(1920, 1080))
        ac.set_color("Do")
        ac.set_thickness(9)
        self.assertEqual(ac.brush_thickness, 9)
        ac.set_thickness(50)  # Chặn trần 14 px
        self.assertEqual(ac.brush_thickness, 14)
        ac.set_thickness(5)

        # Vẽ 1 đoạn chéo để kiểm tra cả viền LINE_AA ở mặt nạ bitwise Chương 4
        ac.draw_on_screen({"index_tip": (20.0, 20.0)})
        ac.draw_on_screen({"index_tip": (80.0, 60.0)})
        self.assertEqual(len(ov.segments), 1)
        self.assertEqual(ov.topmost_calls, 1)
        self.assertEqual(ov.segments[0][4], "#FF1E1E")

        # Ngắt nét -> reset prev_point & prev_screen_point = None để không kẻ vệt rác
        ac.reset_stroke()
        self.assertIsNone(ac.prev_point)
        self.assertIsNone(ac.prev_screen_point)
        ac.draw_on_screen({"index_tip": (120.0, 90.0)})
        self.assertEqual(len(ov.segments), 1)

        # Ghép lên ảnh webcam bằng 4 bước bitwise: mọi pixel ngoài mask phải giữ đúng nền (100,100,100)
        frame = np.full((120, 160, 3), 100, dtype=np.uint8)
        blended = ac.overlay_on_frame(frame)
        gray = cv2.cvtColor(ac.canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
        bg_pixels = blended[mask == 0]
        self.assertTrue(np.all(bg_pixels == 100))

        # Undo xóa đúng nét vẽ gần nhất trên overlay
        self.assertTrue(ac.undo())

        # Tẩy trên màn hình gửi mã màu "ERASE" và vẽ (0,0,0) lên canvas
        ac.set_color("Tay")
        ac.reset_stroke()
        ac.draw_on_screen({"index_tip": (20.0, 20.0)})
        ac.draw_on_screen({"index_tip": (80.0, 60.0)})
        self.assertEqual(ov.segments[-1][4], "ERASE")
        self.assertEqual(int(ac.canvas[40, 50, 2]), 0)

        # Chế độ Laser gọi draw_laser_segment (tự tan trên ScreenOverlay) chứ không vẽ vĩnh viễn
        ac.set_color("Laser")
        ac.reset_stroke()
        ac.draw_on_screen({"index_tip": (30.0, 30.0)})
        ac.draw_on_screen({"index_tip": (90.0, 70.0)})
        self.assertEqual(len(ov.laser_segments), 1)


class TestUnifiedController(unittest.TestCase):
    def test_unified_non_conflicting_workflow(self):
        gui = MockGUI()
        ep = MockAudioEndpoint(level=0.50)
        ov = MockOverlay()
        uc = UnifiedController(overlay=ov, screen_size=(1920, 1080), gui_backend=gui, audio_endpoint=ep)

        # 1. Rê chuột bằng 1 ngón
        uc.handle_continuous({"index_tip": (300.0, 240.0), "pinch_dist": 0.70}, "ONE_FINGER", now=1.0)
        self.assertEqual(gui.events[-1][0], "moveTo")

        # 2. Nháy DRAW_SIGN (lệnh rời rạc) để BẬT Chế độ Bút vẽ -> dùng 1 ngón vẽ, 2 ngón nhấc bút
        uc.handle_discrete("DRAW_SIGN")
        self.assertTrue(uc.draw_mode)
        uc.handle_continuous({"index_tip": (250.0, 200.0), "pinch_dist": 0.70}, "ONE_FINGER", now=1.1)
        uc.handle_continuous({"index_tip": (350.0, 220.0), "pinch_dist": 0.70}, "ONE_FINGER", now=1.2)
        self.assertEqual(len(ov.segments), 1)
        # Giơ 2 ngón -> nhấc bút (ngắt nét, không kẻ thêm segment), sau đó vẽ thêm nét thứ 2
        uc.handle_continuous({"index_tip": (420.0, 260.0), "pinch_dist": 0.70}, "TWO_FINGERS", now=1.3)
        self.assertIsNone(uc.canvas_ctrl.prev_screen_point)
        uc.handle_continuous({"index_tip": (150.0, 150.0), "pinch_dist": 0.70}, "ONE_FINGER", now=1.32)
        uc.handle_continuous({"index_tip": (200.0, 180.0), "pinch_dist": 0.70}, "ONE_FINGER", now=1.34)
        self.assertEqual(len(ov.strokes), 2)
        # Giơ ngón út (UNDO_SIGN) lặp lại -> quay lui liên tiếp nhiều nét vẽ
        uc.handle_discrete("UNDO_SIGN")
        self.assertEqual(len(ov.strokes), 1)
        uc.handle_discrete("UNDO_SIGN")
        self.assertEqual(len(ov.strokes), 0)
        # Nháy DRAW_SIGN lần nữa -> TẮT Chế độ Bút vẽ (ẩn đầu bút & quay về chuột ngay)
        uc.handle_discrete("DRAW_SIGN")
        self.assertFalse(uc.draw_mode)
        self.assertEqual(ov.indicators[-1][:2], (None, None))
        gui.events.clear()
        uc.handle_continuous({"index_tip": (320.0, 240.0), "pinch_dist": 0.70}, "ONE_FINGER", now=1.4)
        self.assertEqual(gui.events[-1][0], "moveTo")

        # 3. Chuyển slide 3 ngón / 4 ngón và chỉnh âm lượng ngón cái
        uc.handle_discrete("THREE_FINGERS")
        uc.handle_discrete("FOUR_FINGERS")
        self.assertIn(("press", "right"), gui.events)
        self.assertIn(("press", "left"), gui.events)

        uc.handle_discrete("THUMB_UP")
        self.assertAlmostEqual(ep.level, 0.55)
        uc.handle_discrete("THUMB_DOWN")
        self.assertAlmostEqual(ep.level, 0.50)

        # 4. Xòe 5 ngón giữ đủ 1.0s -> có tiến độ đếm ngược và xóa toàn bộ nét vẽ đúng 1 lần
        uc.handle_continuous({"index_tip": (320.0, 240.0), "pinch_dist": 0.80}, "OPEN_PALM", now=5.0)
        uc.handle_continuous({"index_tip": (320.0, 240.0), "pinch_dist": 0.80}, "OPEN_PALM", now=5.5)
        self.assertEqual(ov.cleared, 0)
        self.assertIn("0.5/1.0s", uc.clear_progress_text)
        uc.handle_continuous({"index_tip": (320.0, 240.0), "pinch_dist": 0.80}, "OPEN_PALM", now=6.1)
        uc.handle_continuous({"index_tip": (320.0, 240.0), "pinch_dist": 0.80}, "OPEN_PALM", now=6.4)
        self.assertEqual(ov.cleared, 1)

    def test_on_pending_prevents_stuck_drag_stray_line_false_clear_and_dropped_click(self):
        gui = MockGUI()
        ov = MockOverlay()
        uc = UnifiedController(overlay=ov, screen_size=(1920, 1080), gui_backend=gui, audio_endpoint=MockAudioEndpoint())

        # Probe A1: Đang kéo thả -> PENDING phải gọi mouseUp ngay (không kẹt kéo thả)
        uc.handle_continuous({"index_tip": (320.0, 240.0), "pinch_dist": 0.20}, "PINCH", now=1.00)
        uc.handle_continuous({"index_tip": (330.0, 240.0), "pinch_dist": 0.20}, "PINCH", now=1.45)
        self.assertIn(("mouseDown",), gui.events)
        uc.on_pending(now=1.50)
        self.assertIn(("mouseUp",), gui.events)
        self.assertFalse(uc.mouse_ctrl._is_dragging)

        # Probe E: Chụm nhanh rồi rơi qua PENDING (< 0.35s) -> phát click ngay, không nuốt click
        gui.events.clear()
        uc.handle_continuous({"index_tip": (320.0, 240.0), "pinch_dist": 0.20}, "PINCH", now=2.00)
        uc.on_pending(now=2.12)
        self.assertIn(("click",), gui.events)

        # Probe A2: Đang vẽ bằng 1 ngón trong draw_mode -> PENDING -> vẽ chỗ khác -> KHÔNG kẻ vệt nối rác
        uc.handle_discrete("DRAW_SIGN")
        uc.handle_continuous({"index_tip": (120.0, 100.0), "pinch_dist": 0.80}, "ONE_FINGER", now=3.00)
        uc.on_pending(now=3.05)
        self.assertIsNone(uc.canvas_ctrl.prev_screen_point)
        uc.handle_continuous({"index_tip": (500.0, 350.0), "pinch_dist": 0.80}, "ONE_FINGER", now=3.20)
        self.assertEqual(len(ov.segments), 0)
        uc.handle_discrete("DRAW_SIGN")

        # Probe A3: OPEN_PALM 1 khung -> PENDING -> 0.9s sau OPEN_PALM lại -> KHÔNG xóa nhầm bảng
        uc.handle_continuous({"index_tip": (320.0, 240.0), "pinch_dist": 0.80}, "OPEN_PALM", now=10.0)
        uc.on_pending(now=10.05)
        uc.handle_continuous({"index_tip": (320.0, 240.0), "pinch_dist": 0.80}, "OPEN_PALM", now=10.95)
        self.assertEqual(ov.cleared, 0)

    def test_presentation_profile_locks_mouse_but_keeps_slide_and_draw(self):
        gui = MockGUI()
        ov = MockOverlay()
        uc = UnifiedController(overlay=ov, screen_size=(1920, 1080), gui_backend=gui, audio_endpoint=MockAudioEndpoint())

        uc.set_profile("present")
        # Ở profile Thuyết trình (khi chưa bật bút vẽ): rê chuột, pinch, cuộn phải bị khóa hoàn toàn
        uc.handle_continuous({"index_tip": (320.0, 240.0), "pinch_dist": 0.70}, "ONE_FINGER", now=1.0)
        uc.handle_continuous({"index_tip": (320.0, 240.0), "pinch_dist": 0.20}, "PINCH", now=1.1)
        uc.handle_continuous({"index_tip": (320.0, 200.0), "pinch_dist": 0.70}, "TWO_FINGERS", now=1.2)
        self.assertEqual(gui.events, [])

        # Chuyển slide vẫn hoạt động bình thường
        uc.handle_discrete("THREE_FINGERS")
        self.assertEqual(gui.events, [("press", "right")])

        # Bật bút vẽ -> vẽ được bằng 1 ngón ngay trong profile Thuyết trình
        uc.handle_discrete("DRAW_SIGN")
        self.assertTrue(uc.draw_mode)
        uc.handle_continuous({"index_tip": (200.0, 200.0), "pinch_dist": 0.70}, "ONE_FINGER", now=2.0)
        uc.handle_continuous({"index_tip": (300.0, 220.0), "pinch_dist": 0.70}, "ONE_FINGER", now=2.1)
        self.assertEqual(len(ov.segments), 1)


if __name__ == "__main__":
    unittest.main()
