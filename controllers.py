"""
controllers.py — Thực thi điều khiển máy tính theo chế độ thống nhất (không cần chuyển chế độ).
Phụ trách: Phan Thế Quân.

Gồm 4 bộ điều khiển chuyên biệt và 1 bộ điều phối thống nhất (UnifiedController):
  1. MouseController      : Chuột (nội suy ROI kẹp biên an toàn, lọc EMA + dead-zone, đóng băng khi chụm, click/kéo thả, cuộn Δy).
  2. PowerPointController : Chuyển slide PowerPoint (3 ngón -> Right, 4 ngón -> Left).
  3. VolumeController     : Âm lượng Windows theo bước bằng Pycaw (ngón cái lên/xuống).
  4. AirCanvasController  : Vẽ trực tiếp lên màn hình thật (ScreenOverlay + Undo) + mặt nạ bitwise OpenCV chuẩn Chương 4.
  5. UnifiedController    : Kết hợp cả 4 bộ trên thành 1 bộ cử chỉ không xung đột (1 cử chỉ = 1 lệnh), xử lý an toàn cả nhánh PENDING.
"""

import ctypes
import os
import sys
import time
from datetime import datetime

import cv2
import numpy as np
import pyautogui

import config
from hand_tracker import HandTracker

# Tắt độ trễ mặc định 0.1s của PyAutoGUI để chế độ Chuột đạt tốc độ khung hình cao
pyautogui.PAUSE = 0
pyautogui.FAILSAFE = True

# Lề an toàn 5 px tránh con trỏ chạm đúng góc (0, 0) kích hoạt pyautogui.FAILSAFE
SAFE_MARGIN_PX = 5


class MouseController:
    """Điều khiển chuột bằng bàn tay (EMA + dead-zone + đóng băng điểm click)."""

    CONTINUOUS_GESTURES = {"ONE_FINGER", "PINCH", "TWO_FINGERS"}

    def __init__(self, screen_size: tuple[int, int] | None = None, gui_backend=pyautogui):
        self._gui = gui_backend
        self._use_win32_move = (gui_backend is pyautogui) and (sys.platform == "win32")
        if screen_size is None:
            self.screen_w, self.screen_h = self._gui.size()
        else:
            self.screen_w, self.screen_h = screen_size

        self.ema_x: float | None = None
        self.ema_y: float | None = None
        self._pinch_start: float | None = None
        self._is_dragging: bool = False
        self._prev_scroll_y: float | None = None

    @property
    def is_pinching(self) -> bool:
        """Trả về True khi đang giữ trạng thái chụm (để bật hysteresis chống mất click/kéo thả)."""
        return self._pinch_start is not None

    def reset(self) -> None:
        """Reset trạng thái EMA, thả kéo thả nếu đang giữ (gọi khi mất tay, khóa Nắm tay hoặc đổi cử chỉ)."""
        if self._is_dragging:
            self._gui.mouseUp()
        self.ema_x = None
        self.ema_y = None
        self._pinch_start = None
        self._is_dragging = False
        self._prev_scroll_y = None

    def release_on_pending(self, now: float | None = None) -> str | None:
        """
        Xử lý an toàn khi cử chỉ tạm rơi sang PENDING (UNKNOWN hoặc đang chờ ổn định):
          - Nếu đang kéo thả -> nhả chuột trái ngay để không bao giờ kẹt mouseDown.
          - Nếu vừa chụm nhanh (< DRAG_HOLD_SEC) rồi buông qua UNKNOWN -> phát click ngay để không nuốt click.
        """
        now = time.monotonic() if now is None else now
        self._prev_scroll_y = None
        if self._is_dragging:
            self._gui.mouseUp()
            self._is_dragging = False
            self._pinch_start = None
            return "Tha keo tha"
        if self._pinch_start is not None:
            held = now - self._pinch_start
            self._pinch_start = None
            if held < config.DRAG_HOLD_SEC:
                self._gui.click()
                return "Click trai"
        return None

    def _map_and_smooth(
        self, index_tip: tuple[float, float], frame_size: tuple[int, int] | None = None
    ) -> tuple[float, float]:
        """Nội suy tọa độ P8 từ vùng ROI ra độ phân giải màn hình (kẹp biên an toàn) và lọc mượt EMA + dead-zone."""
        if frame_size is not None:
            x1, y1, x2, y2 = HandTracker.get_roi_rect(frame_size[0], frame_size[1])
        else:
            x1, y1, x2, y2 = HandTracker.get_roi_rect()
        min_x = SAFE_MARGIN_PX
        max_x = max(min_x, self.screen_w - 1 - SAFE_MARGIN_PX)
        min_y = SAFE_MARGIN_PX
        max_y = max(min_y, self.screen_h - 1 - SAFE_MARGIN_PX)

        raw_x = float(np.interp(index_tip[0], [x1, x2], [min_x, max_x]))
        raw_y = float(np.interp(index_tip[1], [y1, y2], [min_y, max_y]))

        if self.ema_x is None or self.ema_y is None:
            self.ema_x, self.ema_y = raw_x, raw_y
            return self.ema_x, self.ema_y

        # Dead-zone hình tròn: bỏ qua rung nhỏ dưới DEAD_ZONE_PX pixel
        dist = float(np.hypot(raw_x - self.ema_x, raw_y - self.ema_y))
        if dist < config.DEAD_ZONE_PX:
            return self.ema_x, self.ema_y

        # Adaptive EMA theo vận tốc: đi chậm -> α thấp (đầm tay), vẩy nhanh -> α cao (ít trễ)
        speed_span = max(config.EMA_SPEED_HIGH_PX - config.EMA_SPEED_LOW_PX, 1.0)
        t = max(0.0, min(1.0, (dist - config.EMA_SPEED_LOW_PX) / speed_span))
        alpha = config.EMA_ALPHA_MIN + t * (config.EMA_ALPHA_MAX - config.EMA_ALPHA_MIN)
        self.ema_x = alpha * raw_x + (1.0 - alpha) * self.ema_x
        self.ema_y = alpha * raw_y + (1.0 - alpha) * self.ema_y
        return self.ema_x, self.ema_y

    def handle(self, features: dict, gesture: str, now: float | None = None) -> str:
        now = time.monotonic() if now is None else now
        index_tip = features["index_tip"]
        pinch_dist = features["pinch_dist"]

        # 1. Xử lý khi vừa thả cử chỉ chụm (phân biệt Click nhanh vs thả Kéo thả)
        if gesture != "PINCH" and self._pinch_start is not None:
            if self._is_dragging:
                self._gui.mouseUp()
                self._is_dragging = False
                self._pinch_start = None
                return "Tha keo tha"
            held = now - self._pinch_start
            self._pinch_start = None
            if held < config.DRAG_HOLD_SEC:
                self._gui.click()
                return "Click trai"

        # 2. Cuộn trang mượt tỉ lệ theo vận tốc dọc Δy khi giơ 2 ngón
        if gesture == "TWO_FINGERS":
            cur_y = index_tip[1]
            if self._prev_scroll_y is None:
                self._prev_scroll_y = cur_y
                return "San sang cuon"
            dy = cur_y - self._prev_scroll_y
            if abs(dy) > 4.0:
                # Đưa tay lên (dy < 0) -> cuộn lên (+); đưa tay xuống (dy > 0) -> cuộn xuống (-)
                scroll_amount = int(max(-360, min(360, -dy * 16.0)))
                if scroll_amount == 0:
                    scroll_amount = 60 if dy < 0 else -60
                self._scroll_wheel(scroll_amount)
                self._prev_scroll_y = cur_y
                return "Cuon len" if scroll_amount > 0 else "Cuon xuong"
            return "Giu 2 ngon"
        self._prev_scroll_y = None

        # 3. Chụm ngón cái–trỏ: giữ < 0.35s để click khi thả, giữ >= 0.35s chuyển sang kéo thả
        if gesture == "PINCH":
            if self._pinch_start is None:
                self._pinch_start = now
                return "Chum (cho click/keo)"
            if not self._is_dragging and (now - self._pinch_start) >= config.DRAG_HOLD_SEC:
                self._gui.mouseDown()
                self._is_dragging = True
                return "Bat dau keo tha"
            if self._is_dragging:
                sx, sy = self._map_and_smooth(index_tip, features.get("frame_size"))
                self._move_cursor(int(sx), int(sy))
                return "Dang keo tha"
            return "Chum (dong bang)"

        # 4. Rê con trỏ bằng ngón trỏ (đóng băng tọa độ khi ngón cái sắp chạm đầu hoặc đốt 2–3 ngón trỏ)
        if gesture == "ONE_FINGER":
            side_pinch_dist = features.get("side_pinch_dist", pinch_dist)
            if (
                pinch_dist < config.PINCH_FREEZE_THRESHOLD
                or side_pinch_dist < config.SIDE_PINCH_FREEZE_THRESHOLD
            ):
                return "Sap chum (dong bang con tro)"
            sx, sy = self._map_and_smooth(index_tip, features.get("frame_size"))
            self._move_cursor(int(sx), int(sy))
            return f"Re chuot ({int(sx)}, {int(sy)})"

        return "Cho thao tac"

    def _move_cursor(self, x: int, y: int) -> None:
        """Di chuyển con trỏ chuột siêu nhanh bằng Win32 SetCursorPos (tránh overhead của PyAutoGUI)."""
        if self._use_win32_move:
            ctypes.windll.user32.SetCursorPos(x, y)
        else:
            self._gui.moveTo(x, y)

    def _scroll_wheel(self, amount: int) -> None:
        """Cuộn chuột trực tiếp qua Win32 mouse_event(MOUSEEVENTF_WHEEL) để mượt ở ngoài app."""
        if self._use_win32_move:
            ctypes.windll.user32.mouse_event(0x0800, 0, 0, int(amount), 0)
        else:
            self._gui.scroll(int(amount))


class PowerPointController:
    """Điều khiển PowerPoint bằng phím tắt chuẩn (3 ngón -> Slide kế, 4 ngón -> Slide trước)."""

    def __init__(self, gui_backend=pyautogui):
        self._gui = gui_backend

    def handle_discrete(self, gesture: str) -> str:
        """Xử lý lệnh chuyển slide sau khi đã qua lọc ổn định khung hình & cooldown."""
        if gesture == "THREE_FINGERS":
            self._gui.press("right")
            return "Slide ke tiep (Right)"
        if gesture == "FOUR_FINGERS":
            self._gui.press("left")
            return "Slide truoc (Left)"
        return "Khong co lenh"


class VolumeController:
    """Điều chỉnh âm lượng Windows theo bước bằng Pycaw + kích hoạt thanh OSD gốc Windows."""

    VK_VOLUME_DOWN = 0xAE
    VK_VOLUME_UP = 0xAF
    KEYEVENTF_KEYUP = 0x0002

    def __init__(self, step: float = 0.05, endpoint=None, show_os_osd: bool | None = None):
        self.step = step
        self._custom_endpoint = endpoint is not None
        self._show_os_osd = (not self._custom_endpoint) if show_os_osd is None else show_os_osd
        self._endpoint = endpoint
        if self._endpoint is None:
            self._endpoint = self._init_windows_audio()
        self.last_volume_percent: int = self.get_level_percent()
        self.last_volume_dir: str = ""

    @staticmethod
    def _trigger_windows_volume_key(vk_code: int) -> None:
        """Gửi phím cứng âm lượng Win32 để hiện khung thanh âm lượng hệ thống của Windows."""
        if sys.platform != "win32":
            return
        try:
            ctypes.windll.user32.keybd_event(vk_code, 0, 0, 0)
            ctypes.windll.user32.keybd_event(vk_code, 0, VolumeController.KEYEVENTF_KEYUP, 0)
        except Exception:
            pass

    @staticmethod
    def _init_windows_audio():
        """Kết nối Windows Core Audio API thông qua Pycaw (hỗ trợ cả bản mới và bản cũ)."""
        try:
            from pycaw.pycaw import AudioUtilities

            speakers = AudioUtilities.GetSpeakers()
            if hasattr(speakers, "EndpointVolume"):
                return speakers.EndpointVolume
            from comtypes import CLSCTX_ALL
            from pycaw.pycaw import IAudioEndpointVolume
            from ctypes import cast, POINTER

            interface = speakers.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
            return cast(interface, POINTER(IAudioEndpointVolume))
        except Exception:
            return None

    def _ensure_endpoint(self):
        if self._endpoint is None and not self._custom_endpoint:
            self._endpoint = self._init_windows_audio()
        return self._endpoint

    def get_level_percent(self) -> int:
        ep = self._ensure_endpoint()
        if ep is None:
            return -1
        try:
            return int(round(ep.GetMasterVolumeLevelScalar() * 100))
        except Exception:
            if not self._custom_endpoint:
                self._endpoint = self._init_windows_audio()
                if self._endpoint is not None:
                    try:
                        return int(round(self._endpoint.GetMasterVolumeLevelScalar() * 100))
                    except Exception:
                        pass
            return -1

    def handle_discrete(self, gesture: str) -> str:
        ep = self._ensure_endpoint()
        if ep is None:
            return "Khong ket noi duoc am thanh Windows"

        try:
            cur = float(ep.GetMasterVolumeLevelScalar())
        except Exception:
            if self._custom_endpoint:
                return "Khong ket noi duoc am thanh Windows"
            ep = self._init_windows_audio()
            self._endpoint = ep
            if ep is None:
                return "Khong ket noi duoc am thanh Windows"
            cur = float(ep.GetMasterVolumeLevelScalar())

        if gesture == "THUMB_UP":
            target_val = min(1.0, cur + self.step)
            if self._show_os_osd:
                # Đặt trước +3% bằng Pycaw rồi nhấn 1 phím cứng (+2%) -> tổng đúng +5% & hiện OSD Windows
                pre_val = min(1.0, cur + max(0.0, self.step - 0.02))
                ep.SetMasterVolumeLevelScalar(pre_val, None)
                self._trigger_windows_volume_key(self.VK_VOLUME_UP)
            else:
                ep.SetMasterVolumeLevelScalar(target_val, None)
            pct = int(round(target_val * 100))
            self.last_volume_percent = pct
            self.last_volume_dir = "up"
            return f"Tang am luong -> {pct}%"

        if gesture == "THUMB_DOWN":
            target_val = max(0.0, cur - self.step)
            if self._show_os_osd:
                pre_val = max(0.0, cur - max(0.0, self.step - 0.02))
                ep.SetMasterVolumeLevelScalar(pre_val, None)
                self._trigger_windows_volume_key(self.VK_VOLUME_DOWN)
            else:
                ep.SetMasterVolumeLevelScalar(target_val, None)
            pct = int(round(target_val * 100))
            self.last_volume_percent = pct
            self.last_volume_dir = "down"
            return f"Giam am luong -> {pct}%"

        return "Cho thao tac"


class AirCanvasController:
    """
    Vẽ ghi chú trực tiếp lên màn hình desktop/PowerPoint (ScreenOverlay),
    hỗ trợ Undo từng nét, đồng thời duy trì bộ đệm canvas OpenCV + 4 bước mặt nạ bitwise (Chương 4).
    """

    COLORS = {
        "Do": (0, 0, 255),
        "Xanh duong": (255, 100, 0),
        "Xanh la": (0, 200, 0),
        "Vang": (0, 220, 255),
        "Laser": (30, 30, 255),
        "Tay": (0, 0, 0),  # Tẩy bằng nét màu đen trùng nền canvas
    }

    HEX_COLORS = {
        "Do": "#FF1E1E",
        "Xanh duong": "#0078FF",
        "Xanh la": "#00C850",
        "Vang": "#FFD200",
        "Laser": "#FF2E2E",
        "Tay": "ERASE",
    }

    def __init__(
        self,
        width: int = config.FRAME_WIDTH,
        height: int = config.FRAME_HEIGHT,
        overlay=None,
        screen_size: tuple[int, int] | None = None,
    ):
        self.width = width
        self.height = height
        self.overlay = overlay

        if screen_size is not None:
            self.screen_w, self.screen_h = screen_size
        elif overlay is not None and hasattr(overlay, "screen_w") and hasattr(overlay, "screen_h"):
            self.screen_w, self.screen_h = overlay.screen_w, overlay.screen_h
        else:
            self.screen_w, self.screen_h = pyautogui.size()

        self.canvas = np.zeros((height, width, 3), dtype=np.uint8)
        self.color_name = "Do"
        self.brush_color = self.COLORS["Do"]
        self.brush_thickness = 5
        self.eraser_thickness = 28

        self.prev_point: tuple[int, int] | None = None
        self.prev_screen_point: tuple[float, float] | None = None
        self.ema_x: float | None = None
        self.ema_y: float | None = None

    def set_color(self, name: str) -> None:
        if name in self.COLORS:
            self.color_name = name
            self.brush_color = self.COLORS[name]

    def set_thickness(self, thickness: int) -> None:
        """Cập nhật độ dày nét bút vẽ (giới hạn an toàn trong 2–14 px)."""
        self.brush_thickness = max(2, min(14, int(thickness)))

    def reset_stroke(self) -> None:
        """Reset điểm trước = None khi thả ngón / mất tay / PENDING để tránh kẻ đường thẳng rác."""
        self.prev_point = None
        self.prev_screen_point = None
        self.ema_x = None
        self.ema_y = None
        if self.overlay is not None:
            if hasattr(self.overlay, "end_stroke"):
                self.overlay.end_stroke()
            self.overlay.update_pen_indicator(None, None)

    def undo(self) -> bool:
        """Hoàn tác nét vẽ gần nhất trên màn hình (trả về True nếu đã xóa 1 nét)."""
        self.reset_stroke()
        if self.overlay is not None and hasattr(self.overlay, "undo_last_stroke"):
            return bool(self.overlay.undo_last_stroke())
        return False

    def clear(self) -> None:
        """Xóa toàn bộ nét vẽ trên cả lớp phủ màn hình thật lẫn canvas OpenCV."""
        self.canvas[:] = 0
        self.reset_stroke()
        if self.overlay is not None:
            self.overlay.clear()

    def save_image(self, frame_bgr: np.ndarray | None = None, output_dir: str = "outputs") -> str:
        """Lưu ảnh chụp toàn màn hình (slide + nét vẽ) nếu có ScreenOverlay, ngược lại lưu canvas."""
        if self.overlay is not None:
            return self.overlay.save_screenshot(output_dir=output_dir)
        os.makedirs(output_dir, exist_ok=True)
        fname = f"air_canvas_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        out_path = os.path.join(output_dir, fname)
        img_to_save = self.overlay_on_frame(frame_bgr) if frame_bgr is not None else self.canvas
        cv2.imwrite(out_path, img_to_save)
        return out_path

    def _map_to_screen(
        self, index_tip: tuple[float, float], frame_size: tuple[int, int] | None = None
    ) -> tuple[float, float]:
        """Nội suy P8 từ ROI sang tọa độ màn hình thật và lọc mượt EMA."""
        if frame_size is not None:
            x1, y1, x2, y2 = HandTracker.get_roi_rect(frame_size[0], frame_size[1])
        else:
            x1, y1, x2, y2 = HandTracker.get_roi_rect()
        raw_x = float(np.interp(index_tip[0], [x1, x2], [0, self.screen_w - 1]))
        raw_y = float(np.interp(index_tip[1], [y1, y2], [0, self.screen_h - 1]))
        if self.ema_x is None or self.ema_y is None:
            self.ema_x, self.ema_y = raw_x, raw_y
        else:
            alpha = getattr(config, "DRAW_EMA_ALPHA", config.EMA_ALPHA)
            self.ema_x = alpha * raw_x + (1.0 - alpha) * self.ema_x
            self.ema_y = alpha * raw_y + (1.0 - alpha) * self.ema_y
        return self.ema_x, self.ema_y

    def hover_on_screen(self, features: dict) -> str:
        """Nhấc bút (ngắt nét) nhưng vẫn di chuyển chấm tròn đầu bút trên màn hình để căn vị trí vẽ."""
        self.prev_point = None
        self.prev_screen_point = None
        if self.overlay is not None and hasattr(self.overlay, "end_stroke"):
            self.overlay.end_stroke()

        sx, sy = self._map_to_screen(features["index_tip"], features.get("frame_size"))
        hex_color = self.HEX_COLORS[self.color_name]
        if self.overlay is not None:
            self.overlay.update_pen_indicator(sx, sy, hex_color)
        return f"Nhac but — can vi tri ({self.color_name})"

    def draw_on_screen(self, features: dict) -> str:
        """Vẽ nét trực tiếp (hoặc rọi tia Laser tự tan) lên màn hình thật bằng 1 ngón trỏ."""
        index_tip = features["index_tip"]
        frame_size = features.get("frame_size")
        sx, sy = self._map_to_screen(index_tip, frame_size)
        hex_color = self.HEX_COLORS[self.color_name]
        thickness = self.eraser_thickness if self.color_name == "Tay" else self.brush_thickness

        if self.color_name == "Laser":
            if self.overlay is not None:
                if self.prev_screen_point is None and hasattr(self.overlay, "bring_to_top"):
                    self.overlay.bring_to_top()
                if self.prev_screen_point is not None and hasattr(self.overlay, "draw_laser_segment"):
                    self.overlay.draw_laser_segment(
                        self.prev_screen_point[0], self.prev_screen_point[1], sx, sy, width=max(5, thickness)
                    )
                self.overlay.update_pen_indicator(sx, sy, hex_color)
            self.prev_screen_point = (sx, sy)
            return "Laser chi tro (tu tan 0.6s)"

        if self.overlay is not None:
            if self.prev_screen_point is None:
                # Khi bắt đầu 1 nét mới: đẩy lớp phủ nổi trên PowerPoint Full-Screen & mở tag nét cho Undo
                if hasattr(self.overlay, "bring_to_top"):
                    self.overlay.bring_to_top()
                if hasattr(self.overlay, "begin_stroke"):
                    self.overlay.begin_stroke()
            else:
                self.overlay.draw_segment(
                    self.prev_screen_point[0],
                    self.prev_screen_point[1],
                    sx,
                    sy,
                    hex_color,
                    thickness,
                )
            self.overlay.update_pen_indicator(sx, sy, hex_color)
        self.prev_screen_point = (sx, sy)

        # Vẽ song song lên canvas OpenCV (640x480) để phục vụ lưu dự phòng / minh họa bitwise C4
        if frame_size is not None and frame_size[0] > 0 and frame_size[1] > 0:
            cx = int(index_tip[0] * self.width / frame_size[0])
            cy = int(index_tip[1] * self.height / frame_size[1])
            pt = (max(0, min(self.width - 1, cx)), max(0, min(self.height - 1, cy)))
        else:
            pt = (int(index_tip[0]), int(index_tip[1]))
        if self.prev_point is not None:
            cv2.line(self.canvas, self.prev_point, pt, self.brush_color, thickness, cv2.LINE_AA)
        self.prev_point = pt

        action = "Dang tay tren man hinh" if self.color_name == "Tay" else f"Dang ve man hinh ({self.color_name})"
        return action

    def overlay_on_frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        """
        Ghép lớp nét vẽ canvas lên khung hình webcam bằng đúng 4 bước mặt nạ bitwise (Chương 4):
          1. Chuyển canvas sang ảnh xám.
          2. Tạo mặt nạ nhị phân mask bằng cv2.threshold.
          3. Lọc nền bg bằng bitwise_not + bitwise_and và lọc riêng nét vẽ fg bằng bitwise_and(mask)
             (tránh pixel viền mờ LINE_AA làm sai màu nền tại vùng mask == 0).
          4. Cộng nền và nét vẽ bằng bitwise_or(bg, fg).
        """
        gray = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
        mask_inv = cv2.bitwise_not(mask)
        bg = cv2.bitwise_and(frame_bgr, frame_bgr, mask=mask_inv)
        fg = cv2.bitwise_and(self.canvas, self.canvas, mask=mask)
        return cv2.bitwise_or(bg, fg)


class UnifiedController:
    """
    Bộ điều khiển thống nhất — mọi chức năng hoạt động đồng thời:
      • FIST         : Khóa lệnh (xử lý ở GestureStabilizer -> gọi reset()).
      • DRAW_SIGN    : Nháy Trỏ + Út (hoặc phím F8) để Bật / Tắt Chế độ Bút vẽ (lệnh rời rạc).
      • Khi TẮT Bút vẽ (mặc định):
          - ONE_FINGER : Rê chuột (EMA + dead-zone + đóng băng sắp chụm).
          - PINCH      : Click trái (< 0.35s) / Kéo thả (>= 0.35s).
          - TWO_FINGERS: Cuộn trang lên / xuống theo Δy.
      • Khi BẬT Bút vẽ (Kiểu 1A — vẽ bằng 1 ngón cực mượt):
          - ONE_FINGER : Vẽ nét trực tiếp lên màn hình thật.
          - TWO_FINGERS: Nhấc bút & di chuyển chấm tròn căn vị trí (không vẽ).
      • Luôn hoạt động ở cả 2 trạng thái:
          - THREE_FINGERS / FOUR_FINGERS: Chuyển slide kế / trước (Right / Left).
          - THUMB_UP / THUMB_DOWN       : Tăng / giảm âm lượng Windows (+5% / -5%).
          - OPEN_PALM (giữ 0.8s)        : Xóa toàn bộ nét vẽ trên màn hình.
    """

    CONTINUOUS_GESTURES = {"ONE_FINGER", "PINCH", "TWO_FINGERS", "OPEN_PALM"}

    def __init__(
        self,
        overlay=None,
        screen_size: tuple[int, int] | None = None,
        gui_backend=pyautogui,
        audio_endpoint=None,
    ):
        self.mouse_ctrl = MouseController(screen_size=screen_size, gui_backend=gui_backend)
        self.ppt_ctrl = PowerPointController(gui_backend=gui_backend)
        self.vol_ctrl = VolumeController(endpoint=audio_endpoint)
        self.canvas_ctrl = AirCanvasController(overlay=overlay, screen_size=screen_size)

        self.draw_mode: bool = False
        self.profile: str = "free"  # "free" (Tự do) | "present" (Thuyết trình: khóa chuột/click/cuộn)
        self.clear_hold_sec: float = config.CLEAR_HOLD_SEC
        self._clear_hold_start: float | None = None
        self._clear_fired: bool = False
        self.clear_progress_text: str | None = None
        self.clear_progress_ratio: float = 0.0

    def set_profile(self, profile: str) -> None:
        """Đặt profile ngữ cảnh ('free' hoặc 'present') và reset trạng thái tạm."""
        if profile in ("free", "present"):
            self.profile = profile
            self.reset()

    def toggle_draw_mode(self) -> bool:
        """Bật / tắt Chế độ Bút vẽ (1 ngón vẽ, 2 ngón nhấc bút) và reset trạng thái tạm."""
        self.draw_mode = not self.draw_mode
        self.reset()
        return self.draw_mode

    def _reset_clear_hold(self) -> None:
        self._clear_hold_start = None
        self._clear_fired = False
        self.clear_progress_text = None
        self.clear_progress_ratio = 0.0

    def reset(self) -> None:
        """Reset toàn bộ trạng thái tạm (EMA chuột, kéo thả, nét vẽ, bộ đếm xóa màn hình)."""
        self.mouse_ctrl.reset()
        self.canvas_ctrl.reset_stroke()
        self._reset_clear_hold()

    def on_pending(self, now: float | None = None) -> str:
        """
        Gọi khi GestureStabilizer trả về PENDING kéo dài:
          - Ngắt nét vẽ ngay (chống kẻ đường thẳng rác).
          - Reset bộ đếm giữ 5 ngón xóa màn hình (chống xóa nhầm).
          - Nhả kéo thả / hoàn tất click nhanh nếu đang chụm (chống kẹt chuột & nuốt click).
        """
        self.canvas_ctrl.reset_stroke()
        self._reset_clear_hold()
        mouse_msg = self.mouse_ctrl.release_on_pending(now=now)
        return mouse_msg or "Dang cho on dinh..."

    def handle_continuous(self, features: dict, gesture: str, now: float | None = None) -> str:
        """Xử lý các thao tác liên tục (không qua cooldown)."""
        now = time.monotonic() if now is None else now

        # Nếu đang BẬT Chế độ Bút vẽ: 1 ngón = vẽ, 2 ngón = nhấc bút căn vị trí
        if self.draw_mode and gesture in ("ONE_FINGER", "TWO_FINGERS", "PINCH"):
            self.mouse_ctrl.reset()
            self._reset_clear_hold()
            if gesture == "ONE_FINGER":
                return self.canvas_ctrl.draw_on_screen(features)
            if gesture == "TWO_FINGERS":
                return self.canvas_ctrl.hover_on_screen(features)
            self.canvas_ctrl.reset_stroke()
            return "Nhac but (dang o che do ve)"

        if gesture in ("ONE_FINGER", "PINCH", "TWO_FINGERS"):
            self.canvas_ctrl.reset_stroke()
            self._reset_clear_hold()
            if self.profile == "present":
                self.mouse_ctrl.reset()
                return "Che do Thuyet trinh (da khoa chuot)"
            return self.mouse_ctrl.handle(features, gesture, now=now)

        if gesture == "OPEN_PALM":
            self.mouse_ctrl.reset()
            self.canvas_ctrl.reset_stroke()
            if self._clear_hold_start is None:
                self._clear_hold_start = now
                self._clear_fired = False
                self.clear_progress_ratio = 0.01
                self.clear_progress_text = f"Xóa nét: 0.0/{self.clear_hold_sec:.1f}s"
                return "Dang giu 5 ngon de xoa net..."
            held = now - self._clear_hold_start
            self.clear_progress_ratio = min(1.0, max(0.0, held / max(0.1, self.clear_hold_sec)))
            if not self._clear_fired and held >= self.clear_hold_sec:
                self.canvas_ctrl.clear()
                self._clear_fired = True
                self.clear_progress_ratio = 1.0
                self.clear_progress_text = "Đã xóa toàn bộ nét"
                return "Da xoa toan bo net ve"
            if self._clear_fired:
                self.clear_progress_ratio = 1.0
                self.clear_progress_text = "Đã xóa toàn bộ nét"
                return "Da xoa toan bo net ve"
            self.clear_progress_text = f"Xóa nét: {held:.1f}/{self.clear_hold_sec:.1f}s"
            return f"Giu xoa net ({held:.1f}/{self.clear_hold_sec:.1f}s)"

        return "Cho thao tac"

    def handle_discrete(self, gesture: str) -> str:
        """Xử lý các lệnh rời rạc sau khi đã qua lọc ổn định khung hình & cooldown."""
        self.mouse_ctrl.reset()
        self.canvas_ctrl.reset_stroke()
        self._reset_clear_hold()

        if gesture == "DRAW_SIGN":
            enabled = self.toggle_draw_mode()
            return "DA BAT CHE DO BUT VE (1 ngon ve)" if enabled else "Da tat but ve (quay ve Chuot)"
        if gesture == "UNDO_SIGN":
            if not self.draw_mode:
                return "Bat che do ve de quay lui net"
            undone = self.canvas_ctrl.undo()
            return "Da quay lui 1 net ve (Undo)" if undone else "Khong con net de quay lui"
        if gesture in ("THREE_FINGERS", "FOUR_FINGERS"):
            return self.ppt_ctrl.handle_discrete(gesture)
        if gesture in ("THUMB_UP", "THUMB_DOWN"):
            return self.vol_ctrl.handle_discrete(gesture)
        return "Khong co lenh"
