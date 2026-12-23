"""
screen_overlay.py — Lớp phủ vẽ toàn màn hình trong suốt, xuyên chuột (Windows).
Cho phép vẽ ghi chú trực tiếp đè lên PowerPoint hoặc bất kỳ cửa sổ nào trên màn hình
mà vẫn click chuột và thao tác bình thường bên dưới.

Nâng cấp:
  - bring_to_top(): nâng Z-order bằng Win32 SetWindowPos (SWP_NOACTIVATE) để luôn nổi trên PowerPoint Full-Screen.
  - Hỗ trợ Undo 1 nét vẽ trọn vẹn (begin_stroke / undo_last_stroke).
  - Tái sử dụng 1 item vòng tròn _cursor_dot bằng canvas.coords() thay vì tạo/xóa mỗi khung hình.
  - Floating Desktop HUD Pill (góc dưới-phải, xuyên chuột 100%): luôn hiển thị cử chỉ & thao tác
    đang nhận diện ngay cả khi người dùng thu nhỏ hoặc đi ra ngoài cửa sổ ứng dụng.
"""

import ctypes
import logging
import os
import sys
import time
import tkinter as tk
from datetime import datetime
from PIL import ImageGrab

logger = logging.getLogger(__name__)

# Mã màu khóa trong suốt (gần đen nhưng không trùng màu vẽ chuẩn)
TRANSPARENT_KEY = "#010101"

# Cờ Win32 để cửa sổ vừa trong suốt vừa xuyên chuột (click-through) và giữ Z-order không cướp focus
GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
HWND_TOPMOST = -1
SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOACTIVATE = 0x0010

# Nhãn tiếng Việt thân thiện cho Floating Desktop HUD
GESTURE_LABELS_VN = {
    "NONE": "Chưa thấy bàn tay",
    "UNKNOWN": "Đang chuyển tay...",
    "FIST": "Nắm tay · Giữ 1.2s thu gọn/mở rộng",
    "ONE_FINGER": "1 ngón · Rê chuột",
    "PINCH": "Chụm · Click / Kéo thả",
    "TWO_FINGERS": "2 ngón · Cuộn trang",
    "THREE_FINGERS": "3 ngón · Slide kế tiếp",
    "FOUR_FINGERS": "4 ngón · Slide trước",
    "THUMB_UP": "Ngón cái lên · Tăng loa",
    "THUMB_DOWN": "Ngón cái xuống · Giảm loa",
    "DRAW_SIGN": "Trỏ + Út · Bật / Tắt bút vẽ",
    "UNDO_SIGN": "Ngón út · Quay lui (Undo)",
    "OPEN_PALM": "Xòe 5 ngón · Xóa nét",
}


class ScreenOverlay:
    """Cửa sổ Tkinter toàn màn hình trong suốt, luôn nổi trên cùng và xuyên chuột."""

    def __init__(self, master: tk.Tk):
        self.win = tk.Toplevel(master)
        self.screen_w = master.winfo_screenwidth()
        self.screen_h = master.winfo_screenheight()

        self.win.overrideredirect(True)
        self.win.geometry(f"{self.screen_w}x{self.screen_h}+0+0")
        self.win.attributes("-topmost", True)
        self.win.attributes("-transparentcolor", TRANSPARENT_KEY)
        self.win.configure(bg=TRANSPARENT_KEY)

        self.canvas = tk.Canvas(
            self.win,
            width=self.screen_w,
            height=self.screen_h,
            bg=TRANSPARENT_KEY,
            highlightthickness=0,
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)

        # Tạo sẵn 1 vòng tròn duy nhất báo vị trí đầu bút (ẩn khi chưa vẽ) để tránh tạo/xóa mỗi khung
        self._cursor_dot = self.canvas.create_oval(
            0, 0, 12, 12, outline="#FF1E1E", width=2, state="hidden"
        )

        # Quản lý lịch sử từng nét vẽ để hỗ trợ Undo 1 nét
        self._stroke_counter = 0
        self._stroke_tags: list[str] = []
        self._current_stroke_tag: str | None = None
        # Danh sách các đoạn Laser tự tan: [(item_id, created_ts), ...]
        self._laser_items: list[tuple[int, float]] = []
        self._hwnd: int = 0
        self.enabled: bool = True
        self._last_topmost_ts: float = 0.0

        # Khởi tạo sẵn Floating Desktop HUD Pill ở góc dưới-phải (xuyên chuột, ẩn khi camera tắt)
        self._hud_visible = False
        self._last_hud_key: tuple | None = None
        self._last_hud_update_ts: float = 0.0
        self._init_floating_hud()

        # Áp dụng cờ xuyên chuột Win32 sau khi cửa sổ đã tạo handle HWND
        self.win.update_idletasks()
        self._enable_click_through()

    def _init_floating_hud(self) -> None:
        """Tạo sẵn thẻ HUD gọn đẹp (Light Mode) ở góc dưới-phải, ngay phía trên taskbar Windows."""
        hud_w, hud_h = 276, 58
        margin_r, margin_b = 20, 62
        x2 = self.screen_w - margin_r
        y2 = self.screen_h - margin_b
        x1 = x2 - hud_w
        y1 = y2 - hud_h
        self._hud_rect = (x1, y1, x2, y2)

        self._hud_bg = self.canvas.create_rectangle(
            x1, y1, x2, y2,
            fill="#FFFFFF", outline="#CBD5E1", width=2, state="hidden", tags="desktop_hud",
        )
        self._hud_accent = self.canvas.create_rectangle(
            x1, y1, x1 + 6, y2,
            fill="#2563EB", outline="", state="hidden", tags="desktop_hud",
        )
        self._hud_dot = self.canvas.create_oval(
            x1 + 16, y1 + 14, x1 + 26, y1 + 24,
            fill="#16A34A", outline="", state="hidden", tags="desktop_hud",
        )
        self._hud_title = self.canvas.create_text(
            x1 + 34, y1 + 19,
            text="Sẵn sàng",
            anchor="w",
            fill="#18181B",
            font=("Segoe UI", 10, "bold"),
            state="hidden",
            tags="desktop_hud",
        )
        self._hud_sub = self.canvas.create_text(
            x1 + 16, y1 + 40,
            text="Đang chờ cử chỉ tay...",
            anchor="w",
            fill="#64748B",
            font=("Segoe UI", 9),
            state="hidden",
            tags="desktop_hud",
        )
        # Thanh tiến độ xóa nét 0.8s nằm sát mép dưới thẻ HUD
        self._hud_bar_bg = self.canvas.create_rectangle(
            x1 + 6, y2 - 5, x2 - 2, y2 - 1,
            fill="#E2E8F0", outline="", state="hidden", tags="desktop_hud",
        )
        self._hud_bar_fill = self.canvas.create_rectangle(
            x1 + 6, y2 - 5, x1 + 6, y2 - 1,
            fill="#D97706", outline="", state="hidden", tags="desktop_hud",
        )

    def set_hud_visible(self, visible: bool) -> None:
        """Bật hoặc ẩn thẻ HUD nổi ngoài màn hình."""
        if visible == self._hud_visible:
            return
        self._hud_visible = visible
        state = "normal" if visible else "hidden"
        for item in (self._hud_bg, self._hud_accent, self._hud_dot, self._hud_title, self._hud_sub):
            self.canvas.itemconfigure(item, state=state)
        if not visible:
            self.canvas.itemconfigure(self._hud_bar_bg, state="hidden")
            self.canvas.itemconfigure(self._hud_bar_fill, state="hidden")
            self._last_hud_key = None
        else:
            self.canvas.tag_raise("desktop_hud")
            self.bring_to_top()

    def update_hud(
        self,
        status: str,
        gesture: str,
        action_text: str,
        clear_ratio: float = 0.0,
        draw_mode: bool = False,
        hold_ratio: float = 0.0,
        volume_percent: int | None = None,
        volume_dir: str = "",
        profile: str = "free",
    ) -> None:
        """Cập nhật nội dung thẻ HUD nổi ngoài màn hình (hỗ trợ thanh tiến độ giữ lệnh & thanh âm lượng)."""
        if not self._hud_visible:
            return

        # Định kỳ giữ Z-order mỗi 5 giây để luôn nổi trên PowerPoint / Chrome mà không gây lag
        now = time.monotonic()
        if now - self._last_topmost_ts > 5.0:
            self._last_topmost_ts = now
            self.bring_to_top()

        if action_text and action_text.startswith("Re chuot"):
            short_action = "Đang di chuyển chuột"
        else:
            short_action = action_text[:34] if action_text else ""

        active_ratio = max(clear_ratio, hold_ratio)
        ratio_bucket = round(min(1.0, max(0.0, active_ratio)), 1)
        vol_key = (volume_percent, volume_dir) if (volume_percent is not None and volume_percent >= 0) else None
        key = (status, gesture, short_action, ratio_bucket, draw_mode, vol_key, profile)
        if key == self._last_hud_key:
            return
        prev_major = (self._last_hud_key[0], self._last_hud_key[4]) if self._last_hud_key else None
        if prev_major == (status, draw_mode) and (now - self._last_hud_update_ts) < 0.10:
            return
        self._last_hud_key = key
        self._last_hud_update_ts = now

        bar_ratio = 0.0
        bar_color = "#D97706"

        if status == "PAUSED":
            color = "#D97706"
            title = "Đang tạm dừng (F9 mở lại)"
            sub = short_action or "Nhấn F9 để mở lại"
        elif status == "LOCKED" and gesture == "FIST":
            color = "#DC2626"
            title = "Nắm tay · Khóa lệnh"
            sub = short_action or "Đang khóa toàn bộ lệnh"
        elif vol_key is not None and ratio_bucket == 0.0:
            # Hiển thị rõ khung thanh âm lượng tăng/giảm (0–100%)
            color = "#2563EB"
            arrow = "Tăng" if volume_dir == "up" else "Giảm"
            title = f"Âm lượng ({arrow}): {volume_percent}%"
            sub = f"Loa hệ thống Windows · {volume_percent}%"
            bar_ratio = min(1.0, max(0.0, volume_percent / 100.0))
            bar_color = "#2563EB"
        elif ratio_bucket > 0.0 and (status == "PENDING" or clear_ratio > 0.0):
            # Đang giữ lệnh rời rạc hoặc giữ xòe 5 ngón xóa nét -> hiện thanh tiến độ chạy mượt
            color = "#D97706"
            pct = int(ratio_bucket * 100)
            g_name = GESTURE_LABELS_VN.get(gesture, gesture)
            title = f"Đang giữ ({pct}%): {g_name}"[:30]
            sub = "Giữ yên tay để xác nhận lệnh..."
            bar_ratio = ratio_bucket
            bar_color = "#D97706"
        elif draw_mode:
            color = "#D97706"
            if gesture == "ONE_FINGER":
                title = "BÚT VẼ · Đang vẽ (1 ngón)"
            elif gesture == "TWO_FINGERS":
                title = "BÚT VẼ · Nhấc bút (2 ngón)"
            elif gesture == "UNDO_SIGN":
                title = "BÚT VẼ · Quay lui (Undo)"
            elif gesture == "OPEN_PALM":
                title = "BÚT VẼ · Xòe 5 ngón xóa nét"
            else:
                title = "BÚT VẼ · 1 ngón vẽ | Út quay lui"
            sub = short_action or "Trỏ + Út (3s) hoặc F8 để tắt vẽ"
        elif gesture == "PINCH":
            color = "#2563EB"
            title = GESTURE_LABELS_VN["PINCH"]
            sub = short_action or "Click / Kéo thả"
        elif status == "TRIGGERED":
            color = "#2563EB"
            title = GESTURE_LABELS_VN.get(gesture, gesture)
            sub = short_action or "Đã thực thi lệnh"
        elif status == "CONTINUOUS":
            color = "#16A34A"
            title = GESTURE_LABELS_VN.get(gesture, gesture)
            sub = short_action or "Đang hoạt động"
        else:
            color = "#94A3B8"
            if profile == "present":
                title = "Thuyết trình · Đã khóa chuột"
                sub = short_action or "Slide (3/4 ngón) · Vẽ/Laser (F8)"
            else:
                title = GESTURE_LABELS_VN.get(gesture, "Đang chờ cử chỉ...")
                sub = short_action or "Nhấn F9 để tạm dừng nhanh"

        self.canvas.itemconfigure(self._hud_accent, fill=color)
        self.canvas.itemconfigure(self._hud_dot, fill=color)
        self.canvas.itemconfigure(self._hud_title, text=title)
        self.canvas.itemconfigure(self._hud_sub, text=sub)

        if bar_ratio > 0.0:
            x1, _y1, x2, y2 = self._hud_rect
            bar_w = (x2 - 2) - (x1 + 6)
            self.canvas.coords(self._hud_bar_fill, x1 + 6, y2 - 5, x1 + 6 + bar_w * bar_ratio, y2 - 1)
            self.canvas.itemconfigure(self._hud_bar_fill, fill=bar_color, state="normal")
            self.canvas.itemconfigure(self._hud_bar_bg, state="normal")
        else:
            self.canvas.itemconfigure(self._hud_bar_bg, state="hidden")
            self.canvas.itemconfigure(self._hud_bar_fill, state="hidden")

        self.canvas.tag_raise("desktop_hud")

    def _enable_click_through(self) -> None:
        """
        Gắn WS_EX_LAYERED | WS_EX_TRANSPARENT để mọi cú click chuột đi xuyên xuống PowerPoint.
        Fail-safe: nếu không phải Windows hoặc Win32 API thất bại -> ẩn ngay cửa sổ phủ để
        tuyệt đối không chặn click chuột toàn màn hình.
        """
        if sys.platform != "win32":
            self.enabled = False
            self.win.withdraw()
            logger.warning("ScreenOverlay click-through chi ho tro Windows; da tu an lop phu an toan.")
            return
        try:
            hwnd = ctypes.windll.user32.GetParent(self.win.winfo_id())
            if hwnd == 0:
                hwnd = self.win.winfo_id()
            self._hwnd = hwnd
            style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            res = ctypes.windll.user32.SetWindowLongW(
                hwnd, GWL_EXSTYLE, style | WS_EX_LAYERED | WS_EX_TRANSPARENT
            )
            if res == 0 and ctypes.GetLastError() != 0:
                raise OSError(f"SetWindowLongW failed (err={ctypes.GetLastError()})")
            self.enabled = True
        except Exception as exc:
            self.enabled = False
            try:
                self.win.withdraw()
            except Exception:
                pass
            logger.warning("Khong bat duoc Win32 click-through (%s); da an ScreenOverlay de tranh khoa chuot.", exc)

    def bring_to_top(self) -> None:
        """Đẩy lớp phủ lên trên PowerPoint Full-Screen & HUD mà không cướp focus bàn phím."""
        if not self.enabled:
            return
        try:
            self.win.lift()
        except Exception:
            pass
        if not self._hwnd:
            return
        try:
            ctypes.windll.user32.SetWindowPos(
                self._hwnd,
                HWND_TOPMOST,
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE,
            )
        except Exception:
            pass

    def begin_stroke(self) -> str:
        """Mở một nét vẽ mới (nhóm toàn bộ các đoạn trong 1 lần đặt bút để có thể Undo cùng lúc)."""
        self._stroke_counter += 1
        tag = f"stroke_{self._stroke_counter}"
        self._current_stroke_tag = tag
        self._stroke_tags.append(tag)
        if self._hud_visible:
            self.canvas.tag_raise("desktop_hud")
        return tag

    def end_stroke(self) -> None:
        """Kết thúc nét hiện tại."""
        self._current_stroke_tag = None

    def draw_segment(self, x1: float, y1: float, x2: float, y2: float, color_hex: str, width: int) -> None:
        """Vẽ một đoạn nét trực tiếp lên màn hình thật (tẩy = vẽ bằng màu TRANSPARENT_KEY)."""
        if self._current_stroke_tag is None:
            self.begin_stroke()
        fill_color = TRANSPARENT_KEY if color_hex == "ERASE" else color_hex
        self.canvas.create_line(
            x1, y1, x2, y2,
            fill=fill_color,
            width=width,
            capstyle=tk.ROUND,
            joinstyle=tk.ROUND,
            tags=("stroke", self._current_stroke_tag),
        )

    def draw_laser_segment(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        width: int = 6,
        now: float | None = None,
    ) -> None:
        """Vẽ đoạn vệt Laser đỏ sáng tạm thời trên màn hình (tự mờ và biến mất sau ~0.6s)."""
        now = time.monotonic() if now is None else now
        item_id = self.canvas.create_line(
            x1, y1, x2, y2,
            fill="#FF2E2E",
            width=max(4, width),
            capstyle=tk.ROUND,
            joinstyle=tk.ROUND,
            tags="laser",
        )
        self._laser_items.append((item_id, now))
        if self._hud_visible:
            self.canvas.tag_raise("desktop_hud")

    def tick_laser(self, ttl_sec: float = 0.6, now: float | None = None) -> None:
        """Cập nhật độ mờ dần và tự động xóa các đoạn Laser đã quá hạn ttl_sec."""
        if not self._laser_items:
            return
        now = time.monotonic() if now is None else now
        alive: list[tuple[int, float]] = []
        for item_id, created_at in self._laser_items:
            age = now - created_at
            if age >= ttl_sec:
                self.canvas.delete(item_id)
            else:
                # Làm mảnh & nhạt màu dần ở nửa cuối thời gian sống trước khi biến mất
                if age > ttl_sec * 0.65:
                    self.canvas.itemconfigure(item_id, fill="#FCA5A5", width=2)
                elif age > ttl_sec * 0.35:
                    self.canvas.itemconfigure(item_id, fill="#F87171", width=4)
                alive.append((item_id, created_at))
        self._laser_items = alive

    def clear_laser(self) -> None:
        """Xóa ngay toàn bộ vệt Laser trên màn hình."""
        self.canvas.delete("laser")
        self._laser_items.clear()

    def undo_last_stroke(self) -> bool:
        """Hoàn tác (xóa) nét vẽ gần nhất trên màn hình. Trả về True nếu có nét để xóa."""
        self._current_stroke_tag = None
        while self._stroke_tags:
            last_tag = self._stroke_tags.pop()
            if self.canvas.find_withtag(last_tag):
                self.canvas.delete(last_tag)
                return True
        return False

    def update_pen_indicator(self, x: float | None, y: float | None, color_hex: str = "#FF0000") -> None:
        """Di chuyển chấm tròn tại đầu bút bằng canvas.coords() (ẩn đi khi ngắt nét)."""
        if x is None or y is None:
            self.canvas.itemconfigure(self._cursor_dot, state="hidden")
            return
        r = 10 if color_hex == "ERASE" else 6
        outline = "#FFFFFF" if color_hex == "ERASE" else color_hex
        self.canvas.coords(self._cursor_dot, x - r, y - r, x + r, y + r)
        self.canvas.itemconfigure(self._cursor_dot, outline=outline, state="normal")
        self.canvas.tag_raise(self._cursor_dot)

    def clear(self) -> None:
        """Xóa toàn bộ nét vẽ và vệt Laser trên màn hình."""
        self.canvas.delete("stroke")
        self.clear_laser()
        self._stroke_tags.clear()
        self._current_stroke_tag = None
        self.update_pen_indicator(None, None)

    def save_screenshot(self, output_dir: str = "outputs") -> str:
        """Chụp toàn màn hình thật (bao gồm cả slide PowerPoint + nét vẽ đè lên, tạm ẩn HUD khi chụp)."""
        os.makedirs(output_dir, exist_ok=True)
        fname = f"screen_canvas_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        out_path = os.path.join(output_dir, fname)
        was_hud = self._hud_visible
        self.update_pen_indicator(None, None)
        if was_hud:
            self.set_hud_visible(False)
        self.win.update()
        img = ImageGrab.grab()
        img.save(out_path)
        if was_hud:
            self.set_hud_visible(True)
        return out_path

    def destroy(self) -> None:
        try:
            self.win.destroy()
        except Exception:
            pass
