"""
controllers.py — Thực thi điều khiển máy tính theo chế độ thống nhất (không cần chuyển chế độ).
Phụ trách: Phan Thế Quân.

Gồm 4 bộ điều khiển chuyên biệt và 1 bộ điều phối thống nhất (UnifiedController):
  1. MouseController      : Chuột (nội suy ROI, lọc EMA + dead-zone, đóng băng khi chụm, click/kéo thả, cuộn Δy).
  2. PowerPointController : Chuyển slide PowerPoint (3 ngón -> Right, 4 ngón -> Left).
  3. VolumeController     : Âm lượng Windows theo bước bằng Pycaw (ngón cái lên/xuống).
  4. AirCanvasController  : Vẽ trực tiếp lên màn hình thật (ScreenOverlay) + giữ mặt nạ bitwise OpenCV (Chương 4).
  5. UnifiedController    : Kết hợp cả 4 bộ trên thành 1 bộ cử chỉ không xung đột (1 cử chỉ = 1 lệnh).
"""

import os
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


class MouseController:
    """Điều khiển chuột bằng bàn tay (EMA + dead-zone + đóng băng điểm click)."""

    CONTINUOUS_GESTURES = {"ONE_FINGER", "PINCH", "TWO_FINGERS"}

    def __init__(self, screen_size: tuple[int, int] | None = None, gui_backend=pyautogui):
        self._gui = gui_backend
        if screen_size is None:
            self.screen_w, self.screen_h = self._gui.size()
        else:
            self.screen_w, self.screen_h = screen_size

        self.ema_x: float | None = None
        self.ema_y: float | None = None
        self._pinch_start: float | None = None
        self._is_dragging: bool = False
        self._prev_scroll_y: float | None = None

    def reset(self) -> None:
        """Reset trạng thái EMA, thả kéo thả nếu đang giữ (gọi khi mất tay, khóa Nắm tay hoặc đổi cử chỉ)."""
        if self._is_dragging:
            self._gui.mouseUp()
        self.ema_x = None
        self.ema_y = None
        self._pinch_start = None
        self._is_dragging = False
        self._prev_scroll_y = None

    def _map_and_smooth(self, index_tip: tuple[float, float]) -> tuple[float, float]:
        """Nội suy tọa độ P8 từ vùng ROI ra độ phân giải màn hình và lọc mượt EMA + dead-zone."""
        x1, y1, x2, y2 = HandTracker.get_roi_rect()
        raw_x = float(np.interp(index_tip[0], [x1, x2], [0, self.screen_w - 1]))
        raw_y = float(np.interp(index_tip[1], [y1, y2], [0, self.screen_h - 1]))

        if self.ema_x is None or self.ema_y is None:
            self.ema_x, self.ema_y = raw_x, raw_y
            return self.ema_x, self.ema_y

        # Dead-zone: bỏ qua dao động rất nhỏ dưới 3–5 pixel
        if abs(raw_x - self.ema_x) < config.DEAD_ZONE_PX and abs(raw_y - self.ema_y) < config.DEAD_ZONE_PX:
            return self.ema_x, self.ema_y

        # Công thức EMA: x_mượt = alpha * x_đo + (1 - alpha) * x_trước
        alpha = config.EMA_ALPHA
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

        # 2. Cuộn trang lên/xuống theo dấu độ lệch dọc Δy khi giơ 2 ngón
        if gesture == "TWO_FINGERS":
            cur_y = index_tip[1]
            if self._prev_scroll_y is None:
                self._prev_scroll_y = cur_y
                return "San sang cuon"
            dy = cur_y - self._prev_scroll_y
            if abs(dy) > 10.0:
                # Đưa tay lên (dy < 0) -> cuộn lên (+); đưa tay xuống (dy > 0) -> cuộn xuống (-)
                scroll_amount = 120 if dy < 0 else -120
                self._gui.scroll(scroll_amount)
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
                sx, sy = self._map_and_smooth(index_tip)
                self._gui.moveTo(int(sx), int(sy))
                return "Dang keo tha"
            return "Chum (dong bang)"

        # 4. Rê con trỏ bằng ngón trỏ (đóng băng tọa độ khi d_norm vào vùng sắp chụm tránh trượt click)
        if gesture == "ONE_FINGER":
            if pinch_dist < config.PINCH_FREEZE_THRESHOLD:
                return "Sap chum (dong bang con tro)"
            sx, sy = self._map_and_smooth(index_tip)
            self._gui.moveTo(int(sx), int(sy))
            return f"Re chuot ({int(sx)}, {int(sy)})"

        return "Cho thao tac"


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
    """Điều chỉnh âm lượng Windows theo bước bằng Pycaw (ngón cái hướng lên / hướng xuống)."""

    def __init__(self, step: float = 0.05, endpoint=None):
        self.step = step
        self._endpoint = endpoint
        if self._endpoint is None:
            self._endpoint = self._init_windows_audio()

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

    def get_level_percent(self) -> int:
        if self._endpoint is None:
            return -1
        return int(round(self._endpoint.GetMasterVolumeLevelScalar() * 100))

    def handle_discrete(self, gesture: str) -> str:
        if self._endpoint is None:
            return "Khong ket noi duoc am thanh Windows"

        cur = float(self._endpoint.GetMasterVolumeLevelScalar())
        if gesture == "THUMB_UP":
            new_val = min(1.0, cur + self.step)
            self._endpoint.SetMasterVolumeLevelScalar(new_val, None)
            return f"Tang am luong -> {int(round(new_val * 100))}%"
        if gesture == "THUMB_DOWN":
            new_val = max(0.0, cur - self.step)
            self._endpoint.SetMasterVolumeLevelScalar(new_val, None)
            return f"Giam am luong -> {int(round(new_val * 100))}%"
        return "Cho thao tac"


class AirCanvasController:
    """
    Vẽ ghi chú trực tiếp lên màn hình desktop/PowerPoint (ScreenOverlay),
    đồng thời duy trì bộ đệm canvas OpenCV + 4 bước mặt nạ bitwise (Chương 4).
    """

    COLORS = {
        "Do": (0, 0, 255),
        "Xanh duong": (255, 100, 0),
        "Xanh la": (0, 200, 0),
        "Vang": (0, 220, 255),
        "Tay": (0, 0, 0),  # Tẩy bằng nét màu đen trùng nền canvas
    }

    HEX_COLORS = {
        "Do": "#FF1E1E",
        "Xanh duong": "#0078FF",
        "Xanh la": "#00C850",
        "Vang": "#FFD200",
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
        """Reset điểm trước = None khi thả ngón / mất tay để tránh kẻ đường thẳng rác."""
        self.prev_point = None
        self.prev_screen_point = None
        self.ema_x = None
        self.ema_y = None
        if self.overlay is not None:
            self.overlay.update_pen_indicator(None, None)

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

    def _map_to_screen(self, index_tip: tuple[float, float]) -> tuple[float, float]:
        """Nội suy P8 từ ROI sang tọa độ màn hình thật và lọc mượt EMA."""
        x1, y1, x2, y2 = HandTracker.get_roi_rect()
        raw_x = float(np.interp(index_tip[0], [x1, x2], [0, self.screen_w - 1]))
        raw_y = float(np.interp(index_tip[1], [y1, y2], [0, self.screen_h - 1]))
        if self.ema_x is None or self.ema_y is None:
            self.ema_x, self.ema_y = raw_x, raw_y
        else:
            alpha = config.EMA_ALPHA
            self.ema_x = alpha * raw_x + (1.0 - alpha) * self.ema_x
            self.ema_y = alpha * raw_y + (1.0 - alpha) * self.ema_y
        return self.ema_x, self.ema_y

    def draw_on_screen(self, features: dict) -> str:
        """Vẽ nét trực tiếp lên màn hình thật bằng cử chỉ DRAW_SIGN (trỏ + út)."""
        index_tip = features["index_tip"]
        sx, sy = self._map_to_screen(index_tip)
        hex_color = self.HEX_COLORS[self.color_name]
        thickness = self.eraser_thickness if self.color_name == "Tay" else self.brush_thickness

        if self.overlay is not None:
            if self.prev_screen_point is not None:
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
          3. Xóa vùng có nét vẽ trên ảnh webcam bằng bitwise_not + bitwise_and.
          4. Cộng lớp nét vẽ canvas vào bằng bitwise_or.
        """
        gray = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
        mask_inv = cv2.bitwise_not(mask)
        bg = cv2.bitwise_and(frame_bgr, frame_bgr, mask=mask_inv)
        return cv2.bitwise_or(bg, self.canvas)


class UnifiedController:
    """
    Bộ điều khiển thống nhất — mọi chức năng hoạt động đồng thời, không cần bấm chọn chế độ:
      • FIST         : Khóa lệnh (xử lý ở GestureStabilizer -> gọi reset()).
      • ONE_FINGER   : Rê chuột (EMA + dead-zone + đóng băng sắp chụm).
      • PINCH        : Click trái (< 0.35s) / Kéo thả (>= 0.35s).
      • TWO_FINGERS  : Cuộn trang lên / xuống theo Δy.
      • THREE_FINGERS: Chuyển slide kế tiếp (Right).
      • FOUR_FINGERS : Quay lại slide trước (Left).
      • THUMB_UP/DOWN: Tăng / giảm âm lượng Windows (+5% / -5%).
      • DRAW_SIGN    : Vẽ trực tiếp lên màn hình thật (trỏ + út 🤘).
      • OPEN_PALM    : Giữ 0.8s để xóa toàn bộ nét vẽ trên màn hình.
    """

    CONTINUOUS_GESTURES = {"ONE_FINGER", "PINCH", "TWO_FINGERS", "DRAW_SIGN", "OPEN_PALM"}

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

        self._clear_hold_start: float | None = None
        self._clear_fired: bool = False

    def _reset_clear_hold(self) -> None:
        self._clear_hold_start = None
        self._clear_fired = False

    def reset(self) -> None:
        """Reset toàn bộ trạng thái tạm (EMA chuột, kéo thả, nét vẽ, bộ đếm xóa màn hình)."""
        self.mouse_ctrl.reset()
        self.canvas_ctrl.reset_stroke()
        self._reset_clear_hold()

    def handle_continuous(self, features: dict, gesture: str, now: float | None = None) -> str:
        """Xử lý các thao tác liên tục (không qua cooldown)."""
        now = time.monotonic() if now is None else now

        if gesture in ("ONE_FINGER", "PINCH", "TWO_FINGERS"):
            self.canvas_ctrl.reset_stroke()
            self._reset_clear_hold()
            return self.mouse_ctrl.handle(features, gesture, now=now)

        if gesture == "DRAW_SIGN":
            self.mouse_ctrl.reset()
            self._reset_clear_hold()
            return self.canvas_ctrl.draw_on_screen(features)

        if gesture == "OPEN_PALM":
            self.mouse_ctrl.reset()
            self.canvas_ctrl.reset_stroke()
            if self._clear_hold_start is None:
                self._clear_hold_start = now
                self._clear_fired = False
                return "Dang giu 5 ngon de xoa net..."
            held = now - self._clear_hold_start
            if not self._clear_fired and held >= config.CLEAR_HOLD_SEC:
                self.canvas_ctrl.clear()
                self._clear_fired = True
                return "Da xoa toan bo net ve"
            return f"Giu xoa net ({held:.1f}/{config.CLEAR_HOLD_SEC:.1f}s)"

        return "Cho thao tac"

    def handle_discrete(self, gesture: str) -> str:
        """Xử lý các lệnh rời rạc sau khi đã qua lọc ổn định khung hình & cooldown."""
        self.mouse_ctrl.reset()
        self.canvas_ctrl.reset_stroke()
        self._reset_clear_hold()

        if gesture in ("THREE_FINGERS", "FOUR_FINGERS"):
            return self.ppt_ctrl.handle_discrete(gesture)
        if gesture in ("THUMB_UP", "THUMB_DOWN"):
            return self.vol_ctrl.handle_discrete(gesture)
        return "Khong co lenh"
