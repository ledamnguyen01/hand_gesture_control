"""
screen_overlay.py — Lớp phủ vẽ toàn màn hình trong suốt, xuyên chuột (Windows).
Cho phép vẽ ghi chú trực tiếp đè lên PowerPoint hoặc bất kỳ cửa sổ nào trên màn hình
mà vẫn click chuột và thao tác bình thường bên dưới.

Nâng cấp:
  - bring_to_top(): nâng Z-order bằng Win32 SetWindowPos (SWP_NOACTIVATE) để luôn nổi trên PowerPoint Full-Screen.
  - Hỗ trợ Undo 1 nét vẽ trọn vẹn (begin_stroke / undo_last_stroke).
  - Tái sử dụng 1 item vòng tròn _cursor_dot bằng canvas.coords() thay vì tạo/xóa mỗi khung hình.
"""

import ctypes
import os
import tkinter as tk
from datetime import datetime
from PIL import ImageGrab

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
        self._hwnd: int = 0

        # Áp dụng cờ xuyên chuột Win32 sau khi cửa sổ đã tạo handle HWND
        self.win.update_idletasks()
        self._enable_click_through()

    def _enable_click_through(self) -> None:
        """Gắn WS_EX_LAYERED | WS_EX_TRANSPARENT để mọi cú click chuột đi xuyên xuống PowerPoint."""
        try:
            hwnd = ctypes.windll.user32.GetParent(self.win.winfo_id())
            if hwnd == 0:
                hwnd = self.win.winfo_id()
            self._hwnd = hwnd
            style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            ctypes.windll.user32.SetWindowLongW(
                hwnd, GWL_EXSTYLE, style | WS_EX_LAYERED | WS_EX_TRANSPARENT
            )
        except Exception:
            pass

    def bring_to_top(self) -> None:
        """Đẩy lớp phủ lên trên PowerPoint Full-Screen mà không cướp focus bàn phím."""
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
        """Xóa toàn bộ nét vẽ trên màn hình."""
        self.canvas.delete("stroke")
        self._stroke_tags.clear()
        self._current_stroke_tag = None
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
