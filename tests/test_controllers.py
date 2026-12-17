"""
tests/test_controllers.py — Unit test tự động cho các bộ điều khiển & UnifiedController.
Dùng giả lập backend (MockGUI / MockAudio / MockOverlay) nên không tác động chuột, loa hay màn hình thật.
"""

import unittest
import numpy as np

from controllers import (
    MouseController,
    PowerPointController,
    VolumeController,
    AirCanvasController,
    UnifiedController,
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
        self.indicators = []
        self.cleared = 0
        self.saved = 0

    def draw_segment(self, x1, y1, x2, y2, color_hex, width):
        self.segments.append((x1, y1, x2, y2, color_hex, width))

    def update_pen_indicator(self, x, y, color_hex="#FF0000"):
        self.indicators.append((x, y, color_hex))

    def clear(self):
        self.cleared += 1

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

    def test_scroll_up_and_down(self):
        gui = MockGUI()
        mc = MouseController(screen_size=(1920, 1080), gui_backend=gui)
        mc.handle({"index_tip": (320.0, 240.0), "pinch_dist": 0.70}, "TWO_FINGERS", now=1.0)
        mc.handle({"index_tip": (320.0, 210.0), "pinch_dist": 0.70}, "TWO_FINGERS", now=1.1)
        self.assertEqual(gui.events[-1], ("scroll", 120))
        mc.handle({"index_tip": (320.0, 245.0), "pinch_dist": 0.70}, "TWO_FINGERS", now=1.2)
        self.assertEqual(gui.events[-1], ("scroll", -120))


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
    def test_draw_on_screen_reset_stroke_eraser_and_bitwise_overlay(self):
        ov = MockOverlay()
        ac = AirCanvasController(width=160, height=120, overlay=ov, screen_size=(1920, 1080))
        ac.set_color("Do")
        ac.set_thickness(9)
        self.assertEqual(ac.brush_thickness, 9)
        ac.set_thickness(50)  # Chặn trần 14 px
        self.assertEqual(ac.brush_thickness, 14)
        ac.set_thickness(5)

        # Vẽ 1 đoạn thẳng từ (20, 20) -> (60, 20)
        ac.draw_on_screen({"index_tip": (20.0, 20.0)})
        ac.draw_on_screen({"index_tip": (60.0, 20.0)})
        self.assertEqual(len(ov.segments), 1)
        self.assertEqual(ov.segments[0][4], "#FF1E1E")
        self.assertGreater(int(ac.canvas[20, 40, 2]), 200)

        # Ngắt nét -> reset prev_point & prev_screen_point = None để không kẻ vệt rác
        ac.reset_stroke()
        self.assertIsNone(ac.prev_point)
        self.assertIsNone(ac.prev_screen_point)
        ac.draw_on_screen({"index_tip": (120.0, 90.0)})
        self.assertEqual(len(ov.segments), 1)  # Chưa có điểm thứ 2 nên không kẻ vệt nối rác
        self.assertEqual(int(ac.canvas[55, 90, 2]), 0)

        # Ghép lên ảnh webcam bằng 4 bước bitwise: nền giữ nguyên, nét đỏ hiện đè lên
        frame = np.full((120, 160, 3), 100, dtype=np.uint8)
        blended = ac.overlay_on_frame(frame)
        self.assertEqual(tuple(blended[10, 10]), (100, 100, 100))
        self.assertGreater(int(blended[20, 40, 2]), 200)

        # Tẩy trên màn hình gửi mã màu "ERASE" và vẽ (0,0,0) lên canvas
        ac.set_color("Tay")
        ac.reset_stroke()
        ac.draw_on_screen({"index_tip": (20.0, 20.0)})
        ac.draw_on_screen({"index_tip": (60.0, 20.0)})
        self.assertEqual(ov.segments[-1][4], "ERASE")
        self.assertEqual(int(ac.canvas[20, 40, 2]), 0)


class TestUnifiedController(unittest.TestCase):
    def test_unified_non_conflicting_workflow(self):
        gui = MockGUI()
        ep = MockAudioEndpoint(level=0.50)
        ov = MockOverlay()
        uc = UnifiedController(overlay=ov, screen_size=(1920, 1080), gui_backend=gui, audio_endpoint=ep)

        # 1. Rê chuột bằng 1 ngón
        uc.handle_continuous({"index_tip": (300.0, 240.0), "pinch_dist": 0.70}, "ONE_FINGER", now=1.0)
        self.assertEqual(gui.events[-1][0], "moveTo")

        # 2. Chuyển sang vẽ màn hình bằng DRAW_SIGN (trỏ + út) không cần đổi chế độ
        uc.handle_continuous({"index_tip": (250.0, 200.0), "pinch_dist": 0.70}, "DRAW_SIGN", now=1.1)
        uc.handle_continuous({"index_tip": (350.0, 220.0), "pinch_dist": 0.70}, "DRAW_SIGN", now=1.2)
        self.assertEqual(len(ov.segments), 1)

        # 3. Chuyển slide 3 ngón / 4 ngón và chỉnh âm lượng ngón cái
        uc.handle_discrete("THREE_FINGERS")
        uc.handle_discrete("FOUR_FINGERS")
        self.assertIn(("press", "right"), gui.events)
        self.assertIn(("press", "left"), gui.events)

        uc.handle_discrete("THUMB_UP")
        self.assertAlmostEqual(ep.level, 0.55)
        uc.handle_discrete("THUMB_DOWN")
        self.assertAlmostEqual(ep.level, 0.50)

        # 4. Xòe 5 ngón giữ đủ 0.8s -> xóa toàn bộ nét vẽ trên màn hình đúng 1 lần
        uc.handle_continuous({"index_tip": (320.0, 240.0), "pinch_dist": 0.80}, "OPEN_PALM", now=5.0)
        uc.handle_continuous({"index_tip": (320.0, 240.0), "pinch_dist": 0.80}, "OPEN_PALM", now=5.5)
        self.assertEqual(ov.cleared, 0)
        uc.handle_continuous({"index_tip": (320.0, 240.0), "pinch_dist": 0.80}, "OPEN_PALM", now=5.9)
        uc.handle_continuous({"index_tip": (320.0, 240.0), "pinch_dist": 0.80}, "OPEN_PALM", now=6.2)
        self.assertEqual(ov.cleared, 1)


if __name__ == "__main__":
    unittest.main()
