"""
screen_overlay.py — Lớp phủ vẽ toàn màn hình trong suốt, xuyên chuột (Windows).
Cho phép vẽ ghi chú trực tiếp đè lên PowerPoint hoặc bất kỳ cửa sổ nào trên màn hình
mà vẫn click chuột và thao tác bình thường bên dưới.
"""

import ctypes
import os
import tkinter as tk
from datetime import datetime
from PIL import ImageGrab

# Mã màu khóa trong suốt (gần đen nhưng không trùng màu vẽ chuẩn)
TRANSPARENT_KEY = "#010101"

# Cờ Win32 để cửa sổ vừa trong suốt vừa xuyên chuột (click-through)
GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020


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

        # Vòng tròn nhỏ báo vị trí đầu bút khi đang vẽ
        self._cursor_dot = None

        # Áp dụng cờ xuyên chuột Win32 sau khi cửa sổ đã tạo handle HWND
        self.win.update_idletasks()
        self._enable_click_through()

    def _enable_click_through(self) -> None:
        """Gắn WS_EX_LAYERED | WS_EX_TRANSPARENT để mọi cú click chuột đi xuyên xuống PowerPoint."""
        try:
            hwnd = ctypes.windll.user32.GetParent(self.win.winfo_id())
            if hwnd == 0:
                hwnd = self.win.winfo_id()
            style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            ctypes.windll.user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style | WS_EX_LAYERED | WS_EX_TRANSPARENT)
        except Exception:
            pass

    def draw_segment(self, x1: float, y1: float, x2: float, y2: float, color_hex: str, width: int) -> None:
        """Vẽ một đoạn nét trực tiếp lên màn hình thật (tẩy = vẽ bằng màu TRANSPARENT_KEY)."""
        fill_color = TRANSPARENT_KEY if color_hex == "ERASE" else color_hex
        self.canvas.create_line(
            x1, y1, x2, y2,
            fill=fill_color,
            width=width,
            capstyle=tk.ROUND,
            joinstyle=tk.ROUND,
            tags="stroke",
        )

    def update_pen_indicator(self, x: float | None, y: float | None, color_hex: str = "#FF0000") -> None:
        """Hiển thị chấm tròn mảnh tại đầu bút khi đang vẽ, ẩn đi khi ngắt nét."""
        if self._cursor_dot is not None:
            self.canvas.delete(self._cursor_dot)
            self._cursor_dot = None
        if x is None or y is None:
            return
        r = 10 if color_hex == "ERASE" else 6
        outline = "#FFFFFF" if color_hex == "ERASE" else color_hex
        self._cursor_dot = self.canvas.create_oval(
            x - r, y - r, x + r, y + r,
            outline=outline,
            width=2,
        )

    def clear(self) -> None:
        """Xóa toàn bộ nét vẽ trên màn hình."""
        self.canvas.delete("stroke")
        self.update_pen_indicator(None, None)

    def save_screenshot(self, output_dir: str = "outputs") -> str:
        """Chụp toàn màn hình thật (bao gồm cả slide PowerPoint + nét vẽ đè lên)."""
        os.makedirs(output_dir, exist_ok=True)
        fname = f"screen_canvas_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        out_path = os.path.join(output_dir, fname)
        self.update_pen_indicator(None, None)
        self.win.update()
        img = ImageGrab.grab()
        img.save(out_path)
        return out_path

    def destroy(self) -> None:
        try:
            self.win.destroy()
        except Exception:
            pass
