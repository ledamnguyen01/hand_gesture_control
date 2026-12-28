"""
app_gui.py — Giao diện Fullscreen Dark Frosted Glass HUD tích hợp Chế độ thống nhất
& Lớp phủ vẽ / Laser tự tan trực tiếp lên PowerPoint/Desktop (ScreenOverlay).

Thiết kế hoàn thiện:
  - Camera tràn màn hình Fullscreen mượt mà (ưu tiên HD 1280x720 16:9, fallback 640x480) kết hợp
    Win32 GDI StretchDIBits (~6–10 ms/khung, không tụt FPS, không cắt mất 4 góc khung ROI).
  - Bảng điều khiển kính mờ nổi bên phải (-alpha = 0.88) đầy đủ nút thực dùng, không có code chết.
  - Thẻ Floating Desktop HUD chỉ hiện khi thu gọn (Mini Mode / Minimize) để không bao giờ đè lên bảng phải.
  - Cử chỉ Nắm tay giữ 1.2s để Thu gọn / Mở rộng (vẫn ngắt kéo thả & nét vẽ ngay từ khung đầu khi nắm),
    kèm nút Thu gọn/Mở rộng và phím tắt toàn cục F8 (Bút vẽ), F9 (Tạm dừng), F10 (Thu gọn), F11/Esc.
"""

import ctypes
import sys
import threading
import time
import tkinter as tk

import cv2
import customtkinter as ctk
import numpy as np
import pyautogui
from PIL import Image, ImageTk

import config
from preprocess import preprocess_pipeline, AutoPreprocessSelector
from hand_tracker import HandTracker
from gesture_logic import compute_features, classify_raw_gesture, GestureStabilizer
from screen_overlay import ScreenOverlay
from controllers import UnifiedController
from ar_hud import ARHudOverlay

ctk.set_appearance_mode("dark")

# Cờ Win32 & mã phím toàn cục
GWL_EXSTYLE = -20
WS_EX_NOACTIVATE = 0x08000000
VK_F8 = 0x77
VK_F9 = 0x78
VK_F10 = 0x79

HUD_PANEL_ALPHA = 0.88

# Bảng màu Dark Frosted Glass HUD
PALETTE = {
    "canvas": "#0F172A",
    "panel": "#161B26",
    "panel_border": "#475569",
    "surface": "#232B3B",
    "surface_hover": "#334155",
    "divider": "#2E384B",
    "ink": "#F1F5F9",
    "muted": "#94A3B8",
    "accent": "#3B82F6",
    "accent_hover": "#2563EB",
    "accent_tint": "#1E3A5F",
    "accent_text": "#93C5FD",
    "green": "#22C55E",
    "green_bgr": (94, 197, 34),
    "amber": "#F59E0B",
    "amber_text": "#FCD34D",
    "amber_tint": "#3B2F16",
    "amber_bgr": (11, 158, 245),
    "red": "#EF4444",
    "red_hover": "#DC2626",
    "red_tint": "#3F1D23",
    "red_bgr": (68, 68, 239),
    "slate_bgr": (184, 163, 148),
}

PREPROCESS_OPTIONS = {
    "Tự động (Auto)": ("auto", "auto"),
    "Ảnh gốc (Mặc định)": ("none", "none"),
    "Lọc mịn — Gaussian": ("gaussian", "none"),
    "Lọc hạt — Median": ("median", "none"),
    "Tăng sáng — Gamma": ("none", "gamma"),
    "Cân bằng — CLAHE": ("none", "clahe"),
    "Tối ưu (Gaussian+CLAHE)": ("gaussian", "clahe"),
}

BRUSH_SWATCHES = [
    ("Do", "Đỏ", "#EF4444", "#DC2626"),
    ("Xanh duong", "Xanh dương", "#3B82F6", "#2563EB"),
    ("Xanh la", "Xanh lá", "#22C55E", "#16A34A"),
    ("Vang", "Vàng", "#EAB308", "#CA8A04"),
]

GESTURE_ROWS = [
    ("FIST", "Nắm tay (1.2s)", "Thu gọn / Mở rộng"),
    ("ONE_FINGER", "1 ngón trỏ", "Rê chuột / Vẽ"),
    ("PINCH", "Chụm / Cạnh đốt 2", "Click / Kéo thả"),
    ("TWO_FINGERS", "2 ngón", "Cuộn / Nhấc bút"),
    ("SLIDE", "3 / 4 ngón", "Slide kế / trước"),
    ("VOLUME", "Cái lên / xuống", "Âm lượng ±5%"),
    ("DRAW_SIGN", "Trỏ + Út (1.2s/F8)", "Bật/Tắt bút vẽ"),
    ("UNDO_SIGN", "Ngón út (vẽ)", "Quay lui (Undo)"),
    ("OPEN_PALM", "Xòe 5 ngón (1.0s)", "Xóa toàn bộ nét"),
]

TEAM_MEMBERS = [
    ("24110040", "Lê Đàm Nguyên"),
    ("24110050", "Phan Thế Quân"),
    ("24110060", "Nguyễn Võ Mạnh Tiến"),
]


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", ctypes.c_uint32),
        ("biWidth", ctypes.c_int32),
        ("biHeight", ctypes.c_int32),
        ("biPlanes", ctypes.c_uint16),
        ("biBitCount", ctypes.c_uint16),
        ("biCompression", ctypes.c_uint32),
        ("biSizeImage", ctypes.c_uint32),
        ("biXPelsPerMeter", ctypes.c_int32),
        ("biYPelsPerMeter", ctypes.c_int32),
        ("biClrUsed", ctypes.c_uint32),
        ("biClrImportant", ctypes.c_uint32),
    ]


class _RECT(ctypes.Structure):
    _fields_ = [
        ("left", ctypes.c_long),
        ("top", ctypes.c_long),
        ("right", ctypes.c_long),
        ("bottom", ctypes.c_long),
    ]


class Win32VideoBlitter:
    """
    Vẽ trực tiếp ảnh BGR24 lên vùng hiển thị Tkinter bằng Win32 GDI StretchDIBits (COLORONCOLOR).
    Giúp hiển thị Fullscreen 1920x1080 trong ~3–6 ms (nhanh gấp ~20 lần ImageTk.PhotoImage),
    không tốn bước đổi BGR->RGB hay tạo đối tượng PIL mỗi khung hình.
    """

    SRCCOPY = 0x00CC0020
    COLORONCOLOR = 3

    def __init__(self):
        self.available = sys.platform == "win32"
        if not self.available:
            return
        self._gdi32 = ctypes.windll.gdi32
        self._user32 = ctypes.windll.user32
        self._gdi32.StretchDIBits.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint,
        ]
        self._bmi = _BITMAPINFOHEADER()
        self._bmi.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        self._bmi.biPlanes = 1
        self._bmi.biBitCount = 24
        self._bmi.biCompression = 0  # BI_RGB

    def blit(self, widget: tk.Widget, frame_bgr: np.ndarray) -> bool:
        if not self.available or frame_bgr is None or frame_bgr.ndim != 3:
            return False
        try:
            hwnd = widget.winfo_id()
            rect = _RECT()
            if not self._user32.GetClientRect(hwnd, ctypes.byref(rect)):
                return False
            dst_w = rect.right - rect.left
            dst_h = rect.bottom - rect.top
            if dst_w <= 0 or dst_h <= 0:
                return False

            src_h, src_w = frame_bgr.shape[:2]
            # DIB 24-bit yêu cầu mỗi dòng chia hết cho 4 byte -> ép chiều rộng bội của 4
            aligned_w = (src_w // 4) * 4
            if aligned_w <= 0:
                return False
            buf = frame_bgr if aligned_w == src_w else frame_bgr[:, :aligned_w]
            buf = np.ascontiguousarray(buf, dtype=np.uint8)

            self._bmi.biWidth = aligned_w
            self._bmi.biHeight = -src_h  # Top-down BGR24

            hdc = self._user32.GetDC(hwnd)
            if not hdc:
                return False
            try:
                self._gdi32.SetStretchBltMode(hdc, self.COLORONCOLOR)
                self._gdi32.StretchDIBits(
                    hdc,
                    0, 0, dst_w, dst_h,
                    0, 0, aligned_w, src_h,
                    ctypes.c_void_p(buf.ctypes.data),
                    ctypes.byref(self._bmi),
                    0,
                    self.SRCCOPY,
                )
            finally:
                self._user32.ReleaseDC(hwnd, hdc)
            return True
        except Exception:
            return False


def _crop_to_aspect(frame_bgr: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Cắt giữa khung hình cho khớp tỉ lệ màn hình (tránh méo ảnh) mà không phóng to bằng CPU."""
    if target_w <= 0 or target_h <= 0:
        return frame_bgr
    sh, sw = frame_bgr.shape[:2]
    src_ratio = sw / max(sh, 1)
    dst_ratio = target_w / max(target_h, 1)
    if abs(src_ratio - dst_ratio) < 0.02:
        return frame_bgr
    if src_ratio > dst_ratio:
        new_w = max(4, (int(sh * dst_ratio) // 4) * 4)
        x0 = max(0, (sw - new_w) // 2)
        return frame_bgr[:, x0 : x0 + new_w]
    new_h = max(4, int(sw / dst_ratio))
    y0 = max(0, (sh - new_h) // 2)
    return frame_bgr[y0 : y0 + new_h, :]


class LatestFrameCamera:
    """
    Luồng nền đọc webcam theo mô hình Producer–Consumer (giữ đúng 1 khung hình tươi nhất).
    Tránh cap.read() chặn cứng luồng giao diện Tkinter và loại bỏ độ trễ do dồn buffer cũ.
    """

    def __init__(self, cap: cv2.VideoCapture):
        self._cap = cap
        self._lock = threading.Lock()
        self._frame = None
        self._seq = 0
        self._running = True
        self.disconnected = False
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _reader_loop(self) -> None:
        fail_count = 0
        while self._running:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                fail_count += 1
                if fail_count >= 15:
                    self.disconnected = True
                    break
                time.sleep(0.02)
                continue
            fail_count = 0
            with self._lock:
                self._frame = frame
                self._seq += 1

    def read_latest(self, last_seq: int = -1):
        """Lấy khung hình mới nhất không chặn; bỏ qua copy nếu chưa có khung mới."""
        with self._lock:
            if self._frame is None or self._seq == last_seq:
                return None, self._seq
            return self._frame.copy(), self._seq

    def release(self) -> None:
        self._running = False
        if self._thread.is_alive():
            self._thread.join(timeout=0.5)
        try:
            self._cap.release()
        except Exception:
            pass


class HandGestureApp:
    """Ứng dụng Dark Frosted Glass HUD điều khiển máy tính & thuyết trình bằng cử chỉ bàn tay."""

    PANEL_WIDTH = 336

    def __init__(self, root: ctk.CTk):
        self.root = root
        self.root.title("Nhóm 12 — Hand Gesture Control HUD")
        self.root.configure(fg_color=PALETTE["canvas"])

        self.screen_w = self.root.winfo_screenwidth()
        self.screen_h = self.root.winfo_screenheight()
        self.is_fullscreen = True
        self.root.geometry(f"{self.screen_w}x{self.screen_h}+0+0")
        self.root.attributes("-fullscreen", True)

        # Lớp phủ vẽ toàn màn hình trong suốt (xuyên chuột) & các module xử lý lõi
        self.overlay = ScreenOverlay(self.root)
        self.blitter = Win32VideoBlitter()
        self.tracker = HandTracker()
        self.stabilizer = GestureStabilizer(
            hold_sec=config.HOLD_DURATION_SEC,
            gesture_hold_secs={
                "DRAW_SIGN": config.DRAW_TOGGLE_HOLD_SEC,
                "FIST": config.MINI_TOGGLE_HOLD_SEC,
            },
            lock_on_fist=False,
        )
        self.unified_ctrl = UnifiedController(overlay=self.overlay)
        self.ar_hud = ARHudOverlay(max_logs=4)
        self.auto_prep = AutoPreprocessSelector()

        # Trạng thái vận hành
        self.cam_reader: LatestFrameCamera | None = None
        self._last_frame_seq = 0
        self.camera_running = False
        self.camera_opening = False
        self._closing = False
        self._after_id: str | None = None
        self._hotkey_after_id: str | None = None
        self._f8_was_down = False
        self._f9_was_down = False
        self._f10_was_down = False
        self._pending_count = 0
        self._lost_hand_frames = 0
        self._was_pinching = False
        self._draw_sign_armed = True
        self._fist_armed = True
        self._last_filter_info = None
        self._volume_hud_until: float = 0.0
        self.is_paused = False
        self.is_mini_mode = False
        self.last_frame_bgr = None
        self._current_photo = None
        self._video_text_cleared = False
        self.prev_time = time.perf_counter()
        self._fps_ema: float = 0.0
        self._last_total_ms: float = 0.0
        self._timer_period_active: bool = False

        # Cache trạng thái UI để tránh gọi .configure() thừa
        self._last_highlight_key: str | None = None
        self._last_badge_key: tuple | None = None
        self._last_action_msg: str = ""
        self._current_badge_args: tuple[str, str, str | None] = ("OFF", "Camera tắt", None)

        # Biến giao diện & tham chiếu widget
        self.prep_var = tk.StringVar(value="Tự động (Auto)")
        self.selected_brush = "Do"
        self._last_brush_color = "Do"
        self.swatch_buttons: dict[str, ctk.CTkButton] = {}
        self.mini_swatch_buttons: dict[str, ctk.CTkButton] = {}
        self.gesture_row_widgets: dict[str, tuple[ctk.CTkFrame, ctk.CTkLabel, ctk.CTkLabel]] = {}

        # Cửa sổ HUD kính mờ bên phải & thanh Mini Bar trình chiếu
        self.hud_win: tk.Toplevel | None = None
        self.mini_win: tk.Toplevel | None = None
        self.mini_badge: ctk.CTkLabel | None = None
        self.mini_btn_draw: ctk.CTkButton | None = None
        self.mini_btn_laser: ctk.CTkButton | None = None
        self.mini_btn_eraser: ctk.CTkButton | None = None
        self.mini_btn_pause: ctk.CTkButton | None = None
        self._drag_offset = (0, 0)

        self._build_main_canvas()
        self._build_hud_panel()
        self._select_brush("Do")
        self._sync_draw_mode_visuals()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.bind("<F11>", lambda _e: self._toggle_fullscreen())
        self.root.bind("<Escape>", lambda _e: self._exit_fullscreen())
        self.root.bind("<Configure>", lambda _e: self._reposition_hud_panel())
        self.root.bind("<FocusIn>", lambda _e: self._lift_hud_panel())
        self.root.bind("<Unmap>", self._on_root_unmap)
        self.root.bind("<Map>", self._on_root_map)
        self.video_label.bind("<ButtonPress-1>", lambda _e: self._lift_hud_panel())

        if sys.platform == "win32":
            self._poll_global_hotkey()

    # ------------------------------------------------------------------
    # XÂY DỰNG KHUNG CAMERA FULLSCREEN & BẢNG KÍNH MỜ NỔI BÊN PHẢI
    # ------------------------------------------------------------------
    def _build_main_canvas(self) -> None:
        self.video_label = tk.Label(
            self.root,
            text=(
                "Camera đang tắt\n"
                "Nhấn 'Bật Cam' ở bảng kính mờ bên phải để khởi chạy\n"
                "(Nắm tay 1.2s hoặc F10: Thu gọn · F8: Bút vẽ · F9: Tạm dừng · F11/Esc: Cửa sổ)\n\n"
                "Nhóm 12 — 24110040 Lê Đàm Nguyên  |  24110050 Phan Thế Quân  |  24110060 Nguyễn Võ Mạnh Tiến"
            ),
            bg="#0B0F17",
            fg=PALETTE["muted"],
            font=("Segoe UI", 13),
            justify="center",
            bd=0,
            highlightthickness=0,
        )
        self.video_label.pack(fill="both", expand=True)

    def _toggle_fullscreen(self) -> None:
        self.is_fullscreen = not self.is_fullscreen
        self.root.attributes("-fullscreen", self.is_fullscreen)
        if not self.is_fullscreen:
            w = min(1320, self.screen_w - 60)
            h = min(820, self.screen_h - 80)
            self.root.geometry(f"{w}x{h}+30+24")
        self.root.after(40, self._reposition_hud_panel)

    def _exit_fullscreen(self) -> None:
        if self.is_fullscreen:
            self._toggle_fullscreen()

    def _on_root_unmap(self, event) -> None:
        if event.widget is self.root and not self.is_mini_mode:
            if self.hud_win is not None and self.hud_win.winfo_exists():
                self.hud_win.withdraw()
            if self.camera_running:
                self.overlay.set_hud_visible(True)

    def _on_root_map(self, event) -> None:
        if event.widget is self.root and not self.is_mini_mode:
            if self.hud_win is not None and self.hud_win.winfo_exists():
                self.hud_win.deiconify()
                self.hud_win.lift()
                self._reposition_hud_panel()
            # Ẩn thẻ HUD trắng khi cửa sổ chính đang hiện để không đè lên bảng phải
            self.overlay.set_hud_visible(False)

    def _lift_hud_panel(self) -> None:
        if self.hud_win is None or not self.hud_win.winfo_exists() or self.is_mini_mode:
            return
        try:
            if self.root.state() in ("normal", "zoomed"):
                self.hud_win.deiconify()
                self.hud_win.lift()
        except Exception:
            pass

    def _reposition_hud_panel(self) -> None:
        if self.hud_win is None or not self.hud_win.winfo_exists() or self.is_mini_mode:
            return
        try:
            if self.root.state() not in ("normal", "zoomed"):
                return
            rx = self.root.winfo_rootx()
            ry = self.root.winfo_rooty()
            rw = self.root.winfo_width()
            rh = self.root.winfo_height()
            if rw < 400 or rh < 300:
                return
            panel_w = self.PANEL_WIDTH
            panel_h = max(460, rh - 28)
            pos_x = rx + rw - panel_w - 14
            pos_y = ry + 14
            self.hud_win.geometry(f"{panel_w}x{panel_h}+{pos_x}+{pos_y}")
            self.hud_win.deiconify()
            self.hud_win.lift()
        except Exception:
            pass

    def _build_hud_panel(self) -> None:
        win = tk.Toplevel(self.root)
        win.overrideredirect(True)
        win.configure(bg=PALETTE["panel_border"])
        try:
            win.attributes("-alpha", HUD_PANEL_ALPHA)
        except Exception:
            pass
        win.transient(self.root)
        win.protocol("WM_DELETE_WINDOW", self._on_close)
        self.hud_win = win

        outer = ctk.CTkFrame(win, fg_color=PALETTE["panel"], corner_radius=12, border_width=0)
        outer.pack(fill="both", expand=True, padx=1, pady=1)

        # Header
        head = ctk.CTkFrame(outer, fg_color="transparent")
        head.pack(fill="x", padx=12, pady=(10, 6))

        head_l = ctk.CTkFrame(head, fg_color="transparent")
        head_l.pack(side="left")

        self.status_dot = ctk.CTkFrame(head_l, width=8, height=8, corner_radius=4, fg_color=PALETTE["muted"])
        self.status_dot.pack(side="left", padx=(0, 7))

        title_col = ctk.CTkFrame(head_l, fg_color="transparent")
        title_col.pack(side="left")
        ctk.CTkLabel(
            title_col, text="GESTURE CONTROL", font=("Segoe UI", 12, "bold"), text_color=PALETTE["ink"]
        ).pack(anchor="w")
        ctk.CTkLabel(
            title_col, text="Nhóm 12", font=("Segoe UI", 10), text_color=PALETTE["muted"]
        ).pack(anchor="w")

        ctk.CTkButton(
            head,
            text="✕",
            width=26,
            height=26,
            corner_radius=6,
            font=("Segoe UI", 12, "bold"),
            fg_color=PALETTE["surface"],
            hover_color=PALETTE["red"],
            text_color=PALETTE["ink"],
            command=self._on_close,
        ).pack(side="right")

        # Thẻ thành viên nhóm cố định ngay đầu bảng (luôn thấy, không cần cuộn)
        member_card = ctk.CTkFrame(
            outer, fg_color=PALETTE["surface"], corner_radius=8, border_width=1, border_color=PALETTE["divider"]
        )
        member_card.pack(fill="x", padx=12, pady=(0, 6))
        for mssv, full_name in TEAM_MEMBERS:
            m_row = ctk.CTkFrame(member_card, fg_color="transparent")
            m_row.pack(fill="x", padx=8, pady=1)
            ctk.CTkLabel(
                m_row, text=mssv, font=("Consolas", 10, "bold"), text_color=PALETTE["accent_text"], height=16
            ).pack(side="left")
            ctk.CTkLabel(
                m_row, text=full_name, font=("Segoe UI", 10), text_color=PALETTE["ink"], height=16
            ).pack(side="right")

        # Badge trạng thái
        self.badge_state = ctk.CTkLabel(
            outer,
            text="OFF · Camera tắt",
            font=("Segoe UI", 11, "bold"),
            text_color=PALETTE["muted"],
            fg_color=PALETTE["surface"],
            corner_radius=8,
            height=24,
        )
        self.badge_state.pack(fill="x", padx=12, pady=(0, 6))

        # Khu vực cuộn mượt để vừa gọn mọi độ phân giải / 125%–150% DPI
        scroll = ctk.CTkScrollableFrame(
            outer,
            fg_color="transparent",
            scrollbar_button_color=PALETTE["surface_hover"],
            scrollbar_button_hover_color=PALETTE["panel_border"],
        )
        scroll.pack(fill="both", expand=True, padx=6, pady=(0, 6))

        # 1) Điều khiển hệ thống: Bật/Tắt Cam + Tạm dừng (F9) + Thu gọn (F10)
        op_row1 = ctk.CTkFrame(scroll, fg_color="transparent")
        op_row1.pack(fill="x", padx=4, pady=(2, 4))
        self.btn_cam = ctk.CTkButton(
            op_row1,
            text="Bật Cam",
            height=30,
            corner_radius=8,
            font=("Segoe UI", 12, "bold"),
            fg_color=PALETTE["accent"],
            hover_color=PALETTE["accent_hover"],
            text_color="#FFFFFF",
            command=self._toggle_camera,
        )
        self.btn_cam.pack(fill="x")

        op_row2 = ctk.CTkFrame(scroll, fg_color="transparent")
        op_row2.pack(fill="x", padx=4, pady=(0, 6))
        op_row2.grid_columnconfigure((0, 1), weight=1)

        self.btn_pause = ctk.CTkButton(
            op_row2,
            text="Tạm dừng (F9)",
            height=28,
            corner_radius=8,
            font=("Segoe UI", 11, "bold"),
            fg_color=PALETTE["surface"],
            hover_color=PALETTE["surface_hover"],
            text_color=PALETTE["ink"],
            border_width=1,
            border_color=PALETTE["divider"],
            command=self._toggle_pause,
        )
        self.btn_pause.grid(row=0, column=0, sticky="ew", padx=(0, 3))

        self.btn_mini = ctk.CTkButton(
            op_row2,
            text="Thu gọn (F10)",
            height=28,
            corner_radius=8,
            font=("Segoe UI", 11, "bold"),
            fg_color=PALETTE["surface"],
            hover_color=PALETTE["surface_hover"],
            text_color=PALETTE["ink"],
            border_width=1,
            border_color=PALETTE["divider"],
            command=self._enter_mini_mode,
        )
        self.btn_mini.grid(row=0, column=1, sticky="ew", padx=(3, 0))

        # Bộ lọc ảnh Chương 2 (Tự động Auto / Thủ công)
        prep_row = ctk.CTkFrame(scroll, fg_color="transparent")
        prep_row.pack(fill="x", padx=4, pady=(0, 4))
        ctk.CTkLabel(prep_row, text="Bộ lọc:", font=("Segoe UI", 11), text_color=PALETTE["muted"]).pack(
            side="left", padx=(0, 6)
        )
        self.prep_menu = ctk.CTkOptionMenu(
            prep_row,
            variable=self.prep_var,
            values=list(PREPROCESS_OPTIONS.keys()),
            height=26,
            corner_radius=7,
            font=("Segoe UI", 11),
            dropdown_font=("Segoe UI", 11),
            fg_color=PALETTE["surface"],
            button_color=PALETTE["surface_hover"],
            button_hover_color=PALETTE["panel_border"],
            text_color=PALETTE["ink"],
            dropdown_fg_color=PALETTE["panel"],
            dropdown_text_color=PALETTE["ink"],
            dropdown_hover_color=PALETTE["accent_tint"],
            command=self._on_prep_change,
        )
        self.prep_menu.pack(side="right", fill="x", expand=True)

        self.filter_info_label = ctk.CTkLabel(
            scroll,
            text="Auto: sẵn sàng phân tích ánh sáng...",
            font=("Consolas", 10),
            text_color=PALETTE["muted"],
            fg_color=PALETTE["surface"],
            corner_radius=6,
            anchor="w",
            justify="left",
            padx=8,
            pady=3,
        )
        self.filter_info_label.pack(fill="x", padx=4, pady=(0, 6))

        # Thời gian giữ lệnh rời rạc (Slide / Loa / Undo) — tách riêng khỏi CLEAR_HOLD_SEC (1.0s)
        hold_head = ctk.CTkFrame(scroll, fg_color="transparent")
        hold_head.pack(fill="x", padx=4)
        ctk.CTkLabel(hold_head, text="Giữ lệnh (Slide/Loa)", font=("Segoe UI", 11), text_color=PALETTE["muted"]).pack(
            side="left"
        )
        self.hold_label = ctk.CTkLabel(
            hold_head,
            text=f"{config.HOLD_DURATION_SEC:.1f} s",
            font=("Consolas", 11, "bold"),
            text_color=PALETTE["ink"],
        )
        self.hold_label.pack(side="right")

        self.hold_slider = ctk.CTkSlider(
            scroll,
            from_=0.2,
            to=1.5,
            number_of_steps=13,
            height=14,
            progress_color=PALETTE["accent"],
            button_color=PALETTE["accent"],
            button_hover_color=PALETTE["accent_hover"],
            fg_color=PALETTE["surface_hover"],
            command=self._on_hold_duration_change,
        )
        self.hold_slider.set(config.HOLD_DURATION_SEC)
        self.hold_slider.pack(fill="x", padx=4, pady=(2, 8))

        self._make_divider(scroll)

        # 2) Bút vẽ & Laser tự tan lên màn hình
        brush_head = ctk.CTkFrame(scroll, fg_color="transparent")
        brush_head.pack(fill="x", padx=4, pady=(4, 4))
        ctk.CTkLabel(brush_head, text="BÚT VẼ & LASER", font=("Segoe UI", 10, "bold"), text_color=PALETTE["muted"]).pack(
            side="left"
        )
        self.btn_draw_mode = ctk.CTkButton(
            brush_head,
            text="Bật vẽ (F8)",
            width=98,
            height=24,
            corner_radius=999,
            font=("Segoe UI", 10, "bold"),
            fg_color=PALETTE["surface"],
            hover_color=PALETTE["surface_hover"],
            text_color=PALETTE["ink"],
            border_width=1,
            border_color=PALETTE["divider"],
            command=self._toggle_draw_mode,
        )
        self.btn_draw_mode.pack(side="right")

        swatch_row = ctk.CTkFrame(scroll, fg_color="transparent")
        swatch_row.pack(fill="x", padx=4, pady=(2, 4))
        for cname, _lbl, hex_col, hover_col in BRUSH_SWATCHES:
            b = ctk.CTkButton(
                swatch_row,
                text="",
                width=24,
                height=24,
                corner_radius=12,
                fg_color=hex_col,
                hover_color=hover_col,
                border_width=0,
                border_color=PALETTE["ink"],
                command=lambda n=cname: self._select_brush(n),
            )
            b.pack(side="left", padx=(0, 6))
            self.swatch_buttons[cname] = b

        self.btn_laser = ctk.CTkButton(
            swatch_row,
            text="Laser",
            width=52,
            height=24,
            corner_radius=7,
            font=("Segoe UI", 10, "bold"),
            fg_color=PALETTE["surface"],
            hover_color=PALETTE["red_tint"],
            text_color="#FCA5A5",
            border_width=1,
            border_color=PALETTE["divider"],
            command=lambda: self._select_brush("Laser"),
        )
        self.btn_laser.pack(side="left", padx=(2, 4))
        self.swatch_buttons["Laser"] = self.btn_laser

        self.btn_eraser = ctk.CTkButton(
            swatch_row,
            text="Tẩy",
            width=64,
            height=24,
            corner_radius=7,
            font=("Segoe UI", 10, "bold"),
            fg_color=PALETTE["surface"],
            hover_color=PALETTE["surface_hover"],
            text_color=PALETTE["ink"],
            border_width=1,
            border_color=PALETTE["divider"],
            command=self._toggle_eraser,
        )
        self.btn_eraser.pack(side="right")
        self.swatch_buttons["Tay"] = self.btn_eraser

        self.brush_label = ctk.CTkLabel(
            scroll, text="Màu: Đỏ · 1 ngón vẽ | 2 ngón nhấc bút", font=("Segoe UI", 10), text_color=PALETTE["muted"]
        )
        self.brush_label.pack(anchor="w", padx=4, pady=(0, 3))

        size_head = ctk.CTkFrame(scroll, fg_color="transparent")
        size_head.pack(fill="x", padx=4)
        ctk.CTkLabel(size_head, text="Độ dày nét", font=("Segoe UI", 11), text_color=PALETTE["muted"]).pack(side="left")
        self.size_label = ctk.CTkLabel(size_head, text="5 px", font=("Consolas", 11, "bold"), text_color=PALETTE["ink"])
        self.size_label.pack(side="right")

        self.size_slider = ctk.CTkSlider(
            scroll,
            from_=2,
            to=14,
            number_of_steps=12,
            height=14,
            progress_color=PALETTE["accent"],
            button_color=PALETTE["accent"],
            button_hover_color=PALETTE["accent_hover"],
            fg_color=PALETTE["surface_hover"],
            command=self._on_thickness_change,
        )
        self.size_slider.set(self.unified_ctrl.canvas_ctrl.brush_thickness)
        self.size_slider.pack(fill="x", padx=4, pady=(2, 6))

        tool_row = ctk.CTkFrame(scroll, fg_color="transparent")
        tool_row.pack(fill="x", padx=4, pady=(0, 8))
        tool_row.grid_columnconfigure((0, 1), weight=1)

        ctk.CTkButton(
            tool_row,
            text="Hoàn tác",
            height=26,
            corner_radius=7,
            font=("Segoe UI", 11),
            fg_color=PALETTE["surface"],
            hover_color=PALETTE["surface_hover"],
            text_color=PALETTE["ink"],
            border_width=1,
            border_color=PALETTE["divider"],
            command=self._undo_stroke,
        ).grid(row=0, column=0, sticky="ew", padx=(0, 3))

        ctk.CTkButton(
            tool_row,
            text="Xóa nét",
            height=26,
            corner_radius=7,
            font=("Segoe UI", 11),
            fg_color=PALETTE["surface"],
            hover_color=PALETTE["surface_hover"],
            text_color=PALETTE["ink"],
            border_width=1,
            border_color=PALETTE["divider"],
            command=self._clear_strokes,
        ).grid(row=0, column=1, sticky="ew", padx=(3, 0))

        self._make_divider(scroll)

        # 3) Bảng cử chỉ thống nhất (highlight live)
        ctk.CTkLabel(scroll, text="BẢNG CỬ CHỈ", font=("Segoe UI", 10, "bold"), text_color=PALETTE["muted"]).pack(
            anchor="w", padx=4, pady=(4, 3)
        )
        for key, left_txt, right_txt in GESTURE_ROWS:
            row_fr = ctk.CTkFrame(scroll, fg_color="transparent", corner_radius=6, height=20)
            row_fr.pack(fill="x", padx=2, pady=1)
            ll = ctk.CTkLabel(row_fr, text=left_txt, font=("Segoe UI", 10, "bold"), text_color=PALETTE["ink"])
            ll.pack(side="left", padx=(6, 0), pady=1)
            lr = ctk.CTkLabel(row_fr, text=right_txt, font=("Segoe UI", 10), text_color=PALETTE["muted"])
            lr.pack(side="right", padx=(0, 6), pady=1)
            self.gesture_row_widgets[key] = (row_fr, ll, lr)

        # 4) Dòng trạng thái thao tác ngắn gọn ở đáy bảng
        footer = ctk.CTkFrame(outer, fg_color="transparent")
        footer.pack(fill="x", padx=10, pady=(2, 8))

        self.action_label = ctk.CTkLabel(
            footer,
            text="Nhấn 'Bật Cam' để bắt đầu",
            font=("Segoe UI", 10),
            text_color=PALETTE["muted"],
            anchor="w",
        )
        self.action_label.pack(fill="x")

        self.root.after(60, self._reposition_hud_panel)

    @staticmethod
    def _make_divider(parent) -> None:
        ctk.CTkFrame(parent, height=1, fg_color=PALETTE["divider"], corner_radius=0).pack(
            fill="x", padx=4, pady=3
        )

    # ------------------------------------------------------------------
    # PILL TRẠNG THÁI GÓC TRÊN-TRÁI (ASCII THUẦN — KHÔNG LỖI FONT '??')
    # ------------------------------------------------------------------
    def _draw_top_left_pill(
        self, frame_bgr: np.ndarray, status: str, gesture: str, fps: float, latency_ms: float
    ) -> None:
        if status == "PAUSED" or self.is_paused:
            dot_bgr = PALETTE["amber_bgr"]
            label = "PAUSED"
        elif gesture == "FIST":
            dot_bgr = PALETTE["red_bgr"]
            label = "LOCKED | FIST"
        elif self.unified_ctrl.draw_mode:
            dot_bgr = PALETTE["amber_bgr"]
            tool = "LASER" if self.selected_brush == "Laser" else "DRAW"
            label = f"{tool} | {gesture}"
        elif status in ("CONTINUOUS", "TRIGGERED"):
            dot_bgr = PALETTE["green_bgr"]
            label = f"{status} | {gesture}"
        else:
            dot_bgr = PALETTE["slate_bgr"]
            label = f"IDLE | {gesture}"

        text = f"{label}  |  {fps:4.1f} FPS  |  {latency_ms:4.1f} ms"
        font = cv2.FONT_HERSHEY_SIMPLEX
        fscale = 0.56 if frame_bgr.shape[1] >= 1000 else 0.42
        (tw, th), _ = cv2.getTextSize(text, font, fscale, 1)
        x1, y1 = 12, 12
        x2, y2 = min(frame_bgr.shape[1] - 12, x1 + tw + 36), y1 + th + 16
        roi = frame_bgr[y1:y2, x1:x2]
        if roi.size > 0:
            glass = np.full_like(roi, (26, 20, 18))
            cv2.addWeighted(glass, 0.72, roi, 0.28, 0, dst=roi)
            cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (105, 92, 78), 1, cv2.LINE_AA)
            cv2.circle(frame_bgr, (x1 + 14, (y1 + y2) // 2), 4, dot_bgr, -1, cv2.LINE_AA)
            cv2.putText(frame_bgr, text, (x1 + 26, y2 - 8), font, fscale, (240, 244, 248), 1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    # PHÍM TẮT TOÀN CỤC (F8: BÚT VẼ | F9: TẠM DỪNG | F10: THU GỌN/MỞ RỘNG)
    # ------------------------------------------------------------------
    def _poll_global_hotkey(self) -> None:
        if self._closing:
            return
        try:
            f8_down = bool(ctypes.windll.user32.GetAsyncKeyState(VK_F8) & 0x8000)
            if f8_down and not self._f8_was_down:
                self._toggle_draw_mode()
            self._f8_was_down = f8_down

            f9_down = bool(ctypes.windll.user32.GetAsyncKeyState(VK_F9) & 0x8000)
            if f9_down and not self._f9_was_down:
                self._toggle_pause()
            self._f9_was_down = f9_down

            f10_down = bool(ctypes.windll.user32.GetAsyncKeyState(VK_F10) & 0x8000)
            if f10_down and not self._f10_was_down:
                if self.is_mini_mode:
                    self._exit_mini_mode()
                else:
                    self._enter_mini_mode()
            self._f10_was_down = f10_down
        except Exception:
            pass
        self._hotkey_after_id = self.root.after(80, self._poll_global_hotkey)

    # ------------------------------------------------------------------
    # MINI FLOATING BAR KHI TRÌNH CHIẾU POWERPOINT (KHÔNG CƯỚP FOCUS)
    # ------------------------------------------------------------------
    @staticmethod
    def _apply_noactivate(win: tk.Toplevel) -> None:
        if sys.platform != "win32":
            return
        try:
            hwnd = ctypes.windll.user32.GetParent(win.winfo_id())
            if hwnd == 0:
                hwnd = win.winfo_id()
            style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            ctypes.windll.user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style | WS_EX_NOACTIVATE)
        except Exception:
            pass

    def _ensure_mini_bar(self) -> None:
        if self.mini_win is not None and self.mini_win.winfo_exists():
            return

        win = tk.Toplevel(self.root)
        win.overrideredirect(True)
        win.resizable(False, False)
        win.attributes("-topmost", True)
        try:
            win.attributes("-alpha", 0.92)
        except Exception:
            pass
        # Loại bỏ 4 góc vuông thừa bằng khóa màu trong suốt
        corner_key = "#010101"
        win.configure(bg=corner_key)
        try:
            win.attributes("-transparentcolor", corner_key)
        except Exception:
            pass
        win.protocol("WM_DELETE_WINDOW", self._exit_mini_mode)

        bar = ctk.CTkFrame(
            win,
            fg_color=PALETTE["panel"],
            corner_radius=14,
            border_width=1,
            border_color=PALETTE["panel_border"],
        )
        bar.pack(fill="both", expand=True)

        inner = ctk.CTkFrame(bar, fg_color="transparent")
        inner.pack(fill="x", padx=8, pady=5)

        self.mini_badge = ctk.CTkLabel(
            inner,
            text="OFF",
            width=142,
            font=("Segoe UI", 10, "bold"),
            text_color=PALETTE["muted"],
            fg_color=PALETTE["surface"],
            corner_radius=999,
            padx=8,
            pady=2,
        )
        self.mini_badge.pack(side="left", padx=(0, 6))

        self.mini_btn_draw = ctk.CTkButton(
            inner,
            text="Bút vẽ",
            width=60,
            height=24,
            corner_radius=7,
            font=("Segoe UI", 10, "bold"),
            fg_color=PALETTE["surface"],
            hover_color=PALETTE["surface_hover"],
            text_color=PALETTE["ink"],
            border_width=1,
            border_color=PALETTE["divider"],
            command=self._toggle_draw_mode,
        )
        self.mini_btn_draw.pack(side="left", padx=(0, 5))

        self.mini_swatch_buttons.clear()
        for cname, _lbl, hex_col, hover_col in BRUSH_SWATCHES:
            b = ctk.CTkButton(
                inner,
                text="",
                width=20,
                height=20,
                corner_radius=10,
                fg_color=hex_col,
                hover_color=hover_col,
                border_width=0,
                border_color=PALETTE["ink"],
                command=lambda n=cname: self._select_brush(n),
            )
            b.pack(side="left", padx=2)
            self.mini_swatch_buttons[cname] = b

        self.mini_btn_laser = ctk.CTkButton(
            inner,
            text="Laser",
            width=46,
            height=24,
            corner_radius=7,
            font=("Segoe UI", 10, "bold"),
            fg_color=PALETTE["surface"],
            hover_color=PALETTE["red_tint"],
            text_color="#FCA5A5",
            border_width=1,
            border_color=PALETTE["divider"],
            command=lambda: self._select_brush("Laser"),
        )
        self.mini_btn_laser.pack(side="left", padx=(5, 2))

        self.mini_btn_eraser = ctk.CTkButton(
            inner,
            text="Tẩy",
            width=54,
            height=24,
            corner_radius=7,
            font=("Segoe UI", 10, "bold"),
            fg_color=PALETTE["surface"],
            hover_color=PALETTE["surface_hover"],
            text_color=PALETTE["ink"],
            border_width=1,
            border_color=PALETTE["divider"],
            command=self._toggle_eraser,
        )
        self.mini_btn_eraser.pack(side="left", padx=2)

        ctk.CTkButton(
            inner,
            text="Hoàn tác",
            width=62,
            height=24,
            corner_radius=7,
            font=("Segoe UI", 10),
            fg_color=PALETTE["surface"],
            hover_color=PALETTE["surface_hover"],
            text_color=PALETTE["ink"],
            command=self._undo_stroke,
        ).pack(side="left", padx=2)

        ctk.CTkButton(
            inner,
            text="Xóa",
            width=42,
            height=24,
            corner_radius=7,
            font=("Segoe UI", 10),
            fg_color=PALETTE["surface"],
            hover_color=PALETTE["surface_hover"],
            text_color=PALETTE["ink"],
            command=self._clear_strokes,
        ).pack(side="left", padx=2)

        ctk.CTkButton(
            inner,
            text="Lưu slide",
            width=64,
            height=24,
            corner_radius=7,
            font=("Segoe UI", 10, "bold"),
            fg_color=PALETTE["accent_tint"],
            hover_color=PALETTE["accent_hover"],
            text_color=PALETTE["accent_text"],
            command=self._save_screen,
        ).pack(side="left", padx=2)

        self.mini_btn_pause = ctk.CTkButton(
            inner,
            text="Tạm dừng",
            width=68,
            height=24,
            corner_radius=7,
            font=("Segoe UI", 10, "bold"),
            fg_color=PALETTE["surface"],
            hover_color=PALETTE["surface_hover"],
            text_color=PALETTE["ink"],
            command=self._toggle_pause,
        )
        self.mini_btn_pause.pack(side="left", padx=2)

        ctk.CTkButton(
            inner,
            text="Mở rộng",
            width=66,
            height=24,
            corner_radius=7,
            font=("Segoe UI", 10, "bold"),
            fg_color=PALETTE["accent"],
            hover_color=PALETTE["accent_hover"],
            text_color="#FFFFFF",
            command=self._exit_mini_mode,
        ).pack(side="left", padx=(4, 0))

        self.mini_win = win
        self._sync_swatch_visuals()
        self._sync_draw_mode_visuals()
        self._sync_pause_visuals()

        self._last_badge_key = None
        st, gs, custom = self._current_badge_args
        self._update_status_badge(st, gs, custom_text=custom)

        win.update_idletasks()
        self._apply_noactivate(win)
        bar_w = win.winfo_reqwidth()
        bar_h = win.winfo_reqheight()
        pos_x = max(20, (self.screen_w - bar_w) // 2)
        win.geometry(f"{bar_w}x{bar_h}+{pos_x}+8")

    def _enter_mini_mode(self) -> None:
        self._ensure_mini_bar()
        self.is_mini_mode = True
        if self.hud_win is not None and self.hud_win.winfo_exists():
            self.hud_win.withdraw()
        self.root.withdraw()
        if self.mini_win is not None:
            bar_w = self.mini_win.winfo_reqwidth()
            bar_h = self.mini_win.winfo_reqheight()
            pos_x = max(20, (self.screen_w - bar_w) // 2)
            self.mini_win.geometry(f"{bar_w}x{bar_h}+{pos_x}+8")
            self.mini_win.deiconify()
            self.mini_win.lift()
            self._apply_noactivate(self.mini_win)
        # Khi thu gọn: bật thẻ Floating Desktop HUD góc dưới-phải để nhìn thao tác ngoài PowerPoint
        if self.camera_running:
            self.overlay.set_hud_visible(True)

    def _exit_mini_mode(self) -> None:
        self.is_mini_mode = False
        if self.mini_win is not None and self.mini_win.winfo_exists():
            self.mini_win.withdraw()
        # Ẩn thẻ HUD trắng khi mở lại cửa sổ chính (tránh đè lên bảng phải)
        self.overlay.set_hud_visible(False)
        self.root.deiconify()
        self.root.lift()
        if self.hud_win is not None and self.hud_win.winfo_exists():
            self.hud_win.deiconify()
            self.hud_win.lift()
            self._reposition_hud_panel()

    # ------------------------------------------------------------------
    # TƯƠNG TÁC NGƯỜI DÙNG & CẬP NHẬT TRẠNG THÁI
    # ------------------------------------------------------------------
    def _set_action_msg(self, msg: str) -> None:
        short = msg[:44]
        if short == self._last_action_msg:
            return
        self._last_action_msg = short
        self.action_label.configure(text=short)

    def _update_filter_info(self, text: str, is_filtered: bool = False) -> None:
        key = (text, is_filtered)
        if key == self._last_filter_info:
            return
        self._last_filter_info = key
        if is_filtered:
            self.filter_info_label.configure(
                text=text, text_color=PALETTE["accent_text"], fg_color=PALETTE["accent_tint"]
            )
        else:
            self.filter_info_label.configure(
                text=text, text_color=PALETTE["muted"], fg_color=PALETTE["surface"]
            )

    def _on_prep_change(self, val: str) -> None:
        self.auto_prep.reset()
        self._set_action_msg(f"Bộ lọc: {val}")
        denoise_mode, light_mode = PREPROCESS_OPTIONS[val]
        if (denoise_mode, light_mode) == ("auto", "auto"):
            self._update_filter_info("Auto: đang phân tích...", is_filtered=False)
        else:
            is_filtered = (denoise_mode != "none") or (light_mode != "none")
            self._update_filter_info(f"Thủ công: {val}", is_filtered=is_filtered)

    def _sync_swatch_visuals(self) -> None:
        is_erasing = self.selected_brush == "Tay"
        is_laser = self.selected_brush == "Laser"
        for cname, btn in self.swatch_buttons.items():
            if cname == "Tay":
                if is_erasing:
                    btn.configure(
                        text="Đang tẩy",
                        border_width=2,
                        border_color=PALETTE["amber"],
                        fg_color=PALETTE["amber_tint"],
                        text_color=PALETTE["amber_text"],
                    )
                else:
                    btn.configure(
                        text="Tẩy",
                        border_width=1,
                        border_color=PALETTE["divider"],
                        fg_color=PALETTE["surface"],
                        text_color=PALETTE["ink"],
                    )
            elif cname == "Laser":
                btn.configure(
                    border_width=2 if is_laser else 1,
                    border_color=PALETTE["red"] if is_laser else PALETTE["divider"],
                    fg_color=PALETTE["red_tint"] if is_laser else PALETTE["surface"],
                )
            else:
                btn.configure(border_width=2 if self.selected_brush == cname else 0)

        for cname, btn in self.mini_swatch_buttons.items():
            btn.configure(border_width=2 if self.selected_brush == cname else 0)

        if self.mini_btn_laser is not None and self.mini_win is not None and self.mini_win.winfo_exists():
            self.mini_btn_laser.configure(
                border_width=2 if is_laser else 1,
                border_color=PALETTE["red"] if is_laser else PALETTE["divider"],
                fg_color=PALETTE["red_tint"] if is_laser else PALETTE["surface"],
            )

        if self.mini_btn_eraser is not None and self.mini_win is not None and self.mini_win.winfo_exists():
            if is_erasing:
                self.mini_btn_eraser.configure(
                    text="Đang tẩy",
                    border_width=2,
                    border_color=PALETTE["amber"],
                    fg_color=PALETTE["amber_tint"],
                    text_color=PALETTE["amber_text"],
                )
            else:
                self.mini_btn_eraser.configure(
                    text="Tẩy",
                    border_width=1,
                    border_color=PALETTE["divider"],
                    fg_color=PALETTE["surface"],
                    text_color=PALETTE["ink"],
                )

    def _select_brush(self, name: str) -> None:
        if name != "Tay":
            self._last_brush_color = name
        self.selected_brush = name
        self.unified_ctrl.canvas_ctrl.set_color(name)
        label_map = {
            "Do": "Màu: Đỏ",
            "Xanh duong": "Màu: Xanh dương",
            "Xanh la": "Màu: Xanh lá",
            "Vang": "Màu: Vàng",
            "Laser": "Laser tự tan (0.6s)",
            "Tay": "Công cụ: Tẩy",
        }
        self.brush_label.configure(text=f"{label_map.get(name, name)} · 1 ngón vẽ | 2 ngón nhấc")
        self._sync_swatch_visuals()
        self._set_action_msg(f"Bút: {label_map.get(name, name)}")

    def _sync_draw_mode_visuals(self) -> None:
        is_draw = self.unified_ctrl.draw_mode
        if is_draw:
            self.btn_draw_mode.configure(
                text="Đang vẽ (F8)",
                fg_color=PALETTE["amber_tint"],
                hover_color="#52411D",
                text_color=PALETTE["amber_text"],
                border_color=PALETTE["amber"],
            )
        else:
            self.btn_draw_mode.configure(
                text="Bật vẽ (F8)",
                fg_color=PALETTE["surface"],
                hover_color=PALETTE["surface_hover"],
                text_color=PALETTE["ink"],
                border_color=PALETTE["divider"],
            )
        if self.mini_btn_draw is not None and self.mini_win is not None and self.mini_win.winfo_exists():
            if is_draw:
                self.mini_btn_draw.configure(
                    text="Đang vẽ",
                    fg_color=PALETTE["amber_tint"],
                    text_color=PALETTE["amber_text"],
                    border_color=PALETTE["amber"],
                )
            else:
                self.mini_btn_draw.configure(
                    text="Bút vẽ",
                    fg_color=PALETTE["surface"],
                    text_color=PALETTE["ink"],
                    border_color=PALETTE["divider"],
                )

    def _toggle_draw_mode(self) -> None:
        enabled = self.unified_ctrl.toggle_draw_mode()
        self._sync_draw_mode_visuals()
        if enabled:
            self.overlay.bring_to_top()
        msg = "ĐÃ BẬT BÚT VẼ — 1 ngón vẽ, 2 ngón nhấc bút" if enabled else "Đã tắt bút vẽ — quay về chuột"
        self._set_action_msg(msg)
        if self.camera_running and self.is_mini_mode:
            self.overlay.update_hud(
                "PAUSED" if self.is_paused else "CONTINUOUS",
                "NONE",
                msg,
                draw_mode=enabled,
            )

    def _toggle_eraser(self) -> None:
        if self.selected_brush == "Tay":
            self._select_brush(self._last_brush_color)
        else:
            self._select_brush("Tay")

    def _on_hold_duration_change(self, val: float) -> None:
        sec = round(float(val), 1)
        self.stabilizer.hold_sec = sec
        self.hold_label.configure(text=f"{sec:.1f} s")

    def _on_thickness_change(self, val: float) -> None:
        px = int(round(val))
        self.unified_ctrl.canvas_ctrl.set_thickness(px)
        self.size_label.configure(text=f"{px} px")

    def _undo_stroke(self) -> None:
        if self.unified_ctrl.canvas_ctrl.undo():
            self._set_action_msg("Đã hoàn tác nét vẽ gần nhất")
        else:
            self._set_action_msg("Không có nét vẽ nào để hoàn tác")

    def _clear_strokes(self) -> None:
        self.unified_ctrl.canvas_ctrl.clear()
        self._set_action_msg("Đã xóa toàn bộ nét vẽ")

    def _save_screen(self) -> None:
        mini_was_visible = (
            self.is_mini_mode and self.mini_win is not None and self.mini_win.winfo_exists()
        )
        if mini_was_visible:
            self.mini_win.withdraw()
            self.root.update_idletasks()
        try:
            out = self.unified_ctrl.canvas_ctrl.save_image(self.last_frame_bgr)
            self._set_action_msg(f"Đã lưu slide: {out}")
        finally:
            if mini_was_visible and self.mini_win is not None and self.mini_win.winfo_exists():
                self.mini_win.deiconify()
                self.mini_win.lift()
                self._apply_noactivate(self.mini_win)

    def _sync_pause_visuals(self) -> None:
        if self.is_paused:
            self.btn_pause.configure(
                text="Tiếp tục (F9)",
                fg_color=PALETTE["amber_tint"],
                hover_color="#52411D",
                text_color=PALETTE["amber_text"],
                border_color=PALETTE["amber"],
            )
            if self.mini_btn_pause is not None and self.mini_win is not None and self.mini_win.winfo_exists():
                self.mini_btn_pause.configure(
                    text="Tiếp tục",
                    fg_color=PALETTE["amber_tint"],
                    text_color=PALETTE["amber_text"],
                )
        else:
            self.btn_pause.configure(
                text="Tạm dừng (F9)",
                fg_color=PALETTE["surface"],
                hover_color=PALETTE["surface_hover"],
                text_color=PALETTE["ink"],
                border_color=PALETTE["divider"],
            )
            if self.mini_btn_pause is not None and self.mini_win is not None and self.mini_win.winfo_exists():
                self.mini_btn_pause.configure(
                    text="Tạm dừng",
                    fg_color=PALETTE["surface"],
                    text_color=PALETTE["ink"],
                )

    def _toggle_pause(self) -> None:
        self.is_paused = not self.is_paused
        self._sync_pause_visuals()
        if self.is_paused:
            self._pending_count = 0
            self._was_pinching = False
            self.unified_ctrl.reset()
            self._update_status_badge("PAUSED", "Tạm dừng")
            if self.is_mini_mode:
                self.overlay.update_hud("PAUSED", "NONE", "Đang tạm dừng (F9 mở lại)")
            self._set_action_msg("Đang tạm dừng lệnh (F9 mở lại)")
        else:
            if not self.camera_running:
                self._update_status_badge("OFF", "Camera tắt")
            self._set_action_msg("Đã tiếp tục nhận diện cử chỉ")

    def _toggle_camera(self) -> None:
        if self.camera_opening:
            return
        if self.camera_running:
            self._stop_camera()
        else:
            self._start_camera()

    def _start_camera(self) -> None:
        if self.camera_opening or self.camera_running:
            return
        self.camera_opening = True
        self.btn_cam.configure(text="Đang mở...", state="disabled")
        self._set_action_msg("Đang kết nối webcam...")

        def _try_open(backend: int | None) -> cv2.VideoCapture | None:
            cap_try = None
            try:
                cap_try = (
                    cv2.VideoCapture(config.CAMERA_INDEX)
                    if backend is None
                    else cv2.VideoCapture(config.CAMERA_INDEX, backend)
                )
                if cap_try is None or not cap_try.isOpened():
                    if cap_try is not None:
                        cap_try.release()
                    return None
                cap_try.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
                cap_try.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
                cap_try.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap_try.set(cv2.CAP_PROP_FPS, 30)
                cap_try.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                for _ in range(5):
                    if self._closing:
                        cap_try.release()
                        return None
                    ok_frame, _ = cap_try.read()
                    if ok_frame:
                        return cap_try
                    time.sleep(0.08)
                cap_try.release()
                return None
            except Exception:
                if cap_try is not None:
                    try:
                        cap_try.release()
                    except Exception:
                        pass
                return None

        def _open_worker():
            cap = None
            backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF] if sys.platform == "win32" else [None]
            for idx, backend in enumerate(backends):
                if self._closing:
                    break
                if idx > 0:
                    time.sleep(0.15)
                cap = _try_open(backend)
                if cap is not None:
                    break

            if self._closing:
                if cap is not None:
                    cap.release()
                return
            try:
                self.root.after(0, lambda c=cap: self._finish_open_camera(c))
            except Exception:
                if cap is not None:
                    cap.release()

        threading.Thread(target=_open_worker, daemon=True).start()

    def _finish_open_camera(self, cap: cv2.VideoCapture | None) -> None:
        self.camera_opening = False
        if self._closing:
            if cap is not None:
                cap.release()
            return

        if cap is None:
            self.btn_cam.configure(
                text="Bật Cam", state="normal", fg_color=PALETTE["accent"], hover_color=PALETTE["accent_hover"]
            )
            self._clear_video_image(
                "Không thể mở webcam\n"
                "Camera có thể đang được ứng dụng khác (Zalo, Zoom, Meet...) sử dụng.\n"
                "Hãy tắt camera ở ứng dụng kia rồi bấm 'Bật Cam' lại."
            )
            self._update_status_badge("OFF", "Camera bận")
            self._set_action_msg("Webcam đang bận bởi ứng dụng khác")
            return

        self.cam_reader = LatestFrameCamera(cap)
        self._last_frame_seq = 0
        self.camera_running = True
        self._pending_count = 0
        self._lost_hand_frames = 0
        self._was_pinching = False
        self._draw_sign_armed = True
        self._fist_armed = True
        self._video_text_cleared = False
        self._fps_ema = 0.0
        self._last_total_ms = 0.0
        self.auto_prep.reset()
        self.prev_time = time.perf_counter()
        self._set_background_perf_boost(True)
        self.btn_cam.configure(
            text="Tắt Cam", state="normal", fg_color=PALETTE["red"], hover_color=PALETTE["red_hover"]
        )
        # Chỉ bật thẻ Floating HUD nếu cửa sổ đang thu gọn (không đè lên bảng phải khi mở)
        self.overlay.set_hud_visible(self.is_mini_mode)
        self._update_frame()

    def _clear_video_image(self, text: str) -> None:
        self._current_photo = None
        self._video_text_cleared = False
        self.video_label.configure(image="", text=text)

    def _stop_camera(self, reason: str | None = None) -> None:
        self.camera_running = False
        if self._after_id is not None:
            try:
                self.root.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        self.unified_ctrl.reset()
        self.auto_prep.reset()
        self._pending_count = 0
        self._lost_hand_frames = 0
        self._was_pinching = False
        self._draw_sign_armed = True
        self._fist_armed = True
        self._set_background_perf_boost(False)
        self.overlay.set_hud_visible(False)
        self.overlay.clear_laser()
        if self.cam_reader is not None:
            self.cam_reader.release()
            self.cam_reader = None
        self.btn_cam.configure(
            text="Bật Cam", state="normal", fg_color=PALETTE["accent"], hover_color=PALETTE["accent_hover"]
        )
        self._clear_video_image(
            reason or (
                "Camera đang tắt\n"
                "Nhấn 'Bật Cam' ở bảng kính mờ bên phải để khởi chạy\n\n"
                "Nhóm 12 — 24110040 Lê Đàm Nguyên  |  24110050 Phan Thế Quân  |  24110060 Nguyễn Võ Mạnh Tiến"
            )
        )
        self._update_status_badge("OFF", "Camera tắt")
        self._highlight_gesture_row(None)
        self._set_action_msg(reason or "Camera đã tắt")

    def _update_status_badge(self, status: str, gesture: str, custom_text: str | None = None) -> None:
        self._current_badge_args = (status, gesture, custom_text)
        key = (status, gesture, custom_text)
        if key == self._last_badge_key:
            return
        self._last_badge_key = key

        if status == "OFF":
            dot, bg, fg, txt = PALETTE["muted"], PALETTE["surface"], PALETTE["muted"], f"OFF | {gesture}"
        elif status == "PAUSED" or self.is_paused:
            dot, bg, fg, txt = PALETTE["amber"], PALETTE["amber_tint"], PALETTE["amber_text"], "PAUSED | Tạm dừng"
        elif custom_text:
            dot, bg, fg, txt = PALETTE["amber"], PALETTE["amber_tint"], PALETTE["amber_text"], custom_text
        elif gesture == "FIST":
            dot, bg, fg, txt = PALETTE["red"], PALETTE["red_tint"], "#FCA5A5", "FIST | Nắm tay"
        elif status == "TRIGGERED":
            dot, bg, fg, txt = PALETTE["accent"], PALETTE["accent_tint"], PALETTE["accent_text"], f"CMD | {gesture}"
        elif status == "CONTINUOUS":
            dot, bg, fg, txt = PALETTE["green"], "#143524", "#86EFAC", f"ACTIVE | {gesture}"
        else:
            dot, bg, fg, txt = PALETTE["muted"], PALETTE["surface"], PALETTE["muted"], f"IDLE | {gesture}"

        if not self.is_mini_mode:
            self.status_dot.configure(fg_color=dot)
            self.badge_state.configure(text=txt, fg_color=bg, text_color=fg)
        if self.mini_badge is not None and self.mini_win is not None and self.mini_win.winfo_exists():
            self.mini_badge.configure(text=txt[:20], fg_color=bg, text_color=fg)

    def _set_background_perf_boost(self, enable: bool) -> None:
        """Giữ ưu tiên CPU và độ phân giải timer 1 ms trên Windows để không bị khựng khi chạy nền sau PowerPoint/Chrome."""
        if sys.platform != "win32":
            return
        try:
            proc = ctypes.windll.kernel32.GetCurrentProcess()
            if enable:
                # ABOVE_NORMAL_PRIORITY_CLASS = 0x00008000
                ctypes.windll.kernel32.SetPriorityClass(proc, 0x00008000)
                if not self._timer_period_active:
                    ctypes.windll.winmm.timeBeginPeriod(1)
                    self._timer_period_active = True
            else:
                # NORMAL_PRIORITY_CLASS = 0x00000020
                ctypes.windll.kernel32.SetPriorityClass(proc, 0x00000020)
                if self._timer_period_active:
                    ctypes.windll.winmm.timeEndPeriod(1)
                    self._timer_period_active = False
        except Exception:
            pass

    def _is_app_foreground(self) -> bool:
        """Trả về True nếu cửa sổ chính hoặc bảng HUD của app đang nằm ở foreground (chưa bị Alt+Tab che mất)."""
        if sys.platform != "win32":
            return True
        try:
            fg = ctypes.windll.user32.GetForegroundWindow()
            if not fg:
                return False
            own_hwnds = set()
            for w in (self.root, self.hud_win):
                if w is not None and w.winfo_exists():
                    wid = w.winfo_id()
                    parent = ctypes.windll.user32.GetParent(wid)
                    own_hwnds.add(wid)
                    if parent:
                        own_hwnds.add(parent)
            return fg in own_hwnds
        except Exception:
            return True

    def _highlight_gesture_row(self, gesture: str | None) -> None:
        row_key = gesture
        if gesture in ("THREE_FINGERS", "FOUR_FINGERS"):
            row_key = "SLIDE"
        elif gesture in ("THUMB_UP", "THUMB_DOWN"):
            row_key = "VOLUME"
        elif row_key not in self.gesture_row_widgets:
            row_key = None

        if row_key == self._last_highlight_key:
            return

        if self._last_highlight_key in self.gesture_row_widgets:
            fr, ll, lr = self.gesture_row_widgets[self._last_highlight_key]
            fr.configure(fg_color="transparent")
            ll.configure(text_color=PALETTE["ink"])
            lr.configure(text_color=PALETTE["muted"])

        if row_key in self.gesture_row_widgets:
            fr, ll, lr = self.gesture_row_widgets[row_key]
            if row_key == "FIST":
                bg, fg = PALETTE["red_tint"], "#FCA5A5"
            elif row_key == "DRAW_SIGN":
                bg, fg = PALETTE["amber_tint"], PALETTE["amber_text"]
            else:
                bg, fg = PALETTE["accent_tint"], PALETTE["accent_text"]
            fr.configure(fg_color=bg)
            ll.configure(text_color=fg)
            lr.configure(text_color=fg)

        self._last_highlight_key = row_key

    # ------------------------------------------------------------------
    # VÒNG LẶP XỬ LÝ KHUNG HÌNH (4:3 SẮC NÉT, LASER TỰ TAN, FPS THỰC)
    # ------------------------------------------------------------------
    def _update_frame(self) -> None:
        self._after_id = None
        if not self.camera_running or self.cam_reader is None or self._closing:
            return

        if self.cam_reader.disconnected:
            self._stop_camera("Mất tín hiệu webcam (bị ngắt hoặc ứng dụng khác chiếm quyền).")
            return

        # Luôn cập nhật hiệu ứng Laser tự tan (0.6s) kể cả khi chờ khung mới
        self.overlay.tick_laser(0.6)

        t_start = time.perf_counter()
        raw_frame, seq = self.cam_reader.read_latest(self._last_frame_seq)
        if raw_frame is None:
            self._after_id = self.root.after(1, self._update_frame)
            return
        self._last_frame_seq = seq

        try:
            is_window_visible = (
                (not self.is_mini_mode)
                and (self.root.state() in ("normal", "zoomed"))
                and self._is_app_foreground()
            )
        except Exception:
            is_window_visible = not self.is_mini_mode

        # Đồng bộ thẻ Floating Desktop HUD: CHỈ hiện khi thu gọn/Minimize để không đè lên bảng phải
        self.overlay.set_hud_visible(not is_window_visible)

        selected_prep = self.prep_var.get()
        denoise_mode, light_mode = PREPROCESS_OPTIONS[selected_prep]
        if (denoise_mode, light_mode) == ("auto", "auto"):
            denoise_mode, light_mode, filter_desc = self.auto_prep.select(raw_frame)
            if is_window_visible:
                is_filtered = (denoise_mode != "none") or (light_mode != "none")
                m = self.auto_prep.metrics
                info_txt = (
                    f"Auto: {filter_desc}\nSáng {m['mean_y']:.0f} | TP {m['std_y']:.0f} | Nhiễu {m['noise_score']:.1f}"
                    if m
                    else f"Auto: {filter_desc}"
                )
                self._update_filter_info(info_txt, is_filtered=is_filtered)
        elif is_window_visible:
            is_filtered = (denoise_mode != "none") or (light_mode != "none")
            self._update_filter_info(f"Thủ công: {selected_prep}", is_filtered=is_filtered)

        proc_size = (config.FRAME_WIDTH, config.FRAME_HEIGHT)
        frame_bgr, frame_rgb = preprocess_pipeline(raw_frame, denoise_mode, light_mode, target_size=proc_size)

        landmarks_px = self.tracker.detect(frame_rgb)
        features = None
        raw_gesture = None
        if landmarks_px is not None:
            features = compute_features(landmarks_px)
            features["frame_size"] = proc_size
            raw_gesture = classify_raw_gesture(features, was_pinching=self._was_pinching)
        self._was_pinching = raw_gesture == "PINCH"
        if raw_gesture != "DRAW_SIGN":
            self._draw_sign_armed = True
        if raw_gesture != "FIST":
            self._fist_armed = True

        res = self.stabilizer.update(
            raw_gesture=raw_gesture,
            is_paused=self.is_paused,
            continuous_gestures=UnifiedController.CONTINUOUS_GESTURES,
        )

        action_msg = "Đang chờ thao tác"
        try:
            if res.should_reset:
                # Khi đang vẽ vẩy tay nhanh bị mất tay thoáng qua 1–3 khung -> giữ nét tránh đứt
                if raw_gesture is None and not self.is_paused and self.unified_ctrl.draw_mode:
                    self._lost_hand_frames += 1
                    if self._lost_hand_frames <= 3:
                        action_msg = "Đang giữ nét (di chuyển nhanh)..."
                    else:
                        self._pending_count = 0
                        self._was_pinching = False
                        self.unified_ctrl.reset()
                        action_msg = "Không phát hiện bàn tay"
                else:
                    self._lost_hand_frames = 0
                    self._pending_count = 0
                    self._was_pinching = False
                    self.unified_ctrl.reset()
                    if self.is_paused:
                        action_msg = "Đang tạm dừng lệnh (F9 mở lại)"
                    else:
                        action_msg = "Không phát hiện bàn tay"
            elif res.status == "PENDING":
                self._lost_hand_frames = 0
                self._pending_count += 1
                if res.gesture == "FIST":
                    # Nắm tay: reset trạng thái tạm (ngắt kéo thả & nét vẽ ngay, KHÔNG phát click giả)
                    self.unified_ctrl.reset()
                    if self._fist_armed and res.hold_progress > 0.0:
                        held_s = res.hold_progress * config.MINI_TOGGLE_HOLD_SEC
                        next_lbl = "mở rộng" if self.is_mini_mode else "thu gọn"
                        action_msg = f"Giữ Nắm tay ({held_s:.1f}/{config.MINI_TOGGLE_HOLD_SEC:.1f}s) để {next_lbl}"
                    else:
                        action_msg = "Đã khóa tạm thời bằng Nắm tay"
                else:
                    is_quick_pinch = (
                        self.unified_ctrl.mouse_ctrl.is_pinching
                        and not self.unified_ctrl.mouse_ctrl._is_dragging
                    )
                    grace = 2 if is_quick_pinch else config.PENDING_GRACE_FRAMES
                    if self._pending_count >= grace:
                        action_msg = self.unified_ctrl.on_pending()
                    else:
                        action_msg = "Đang giữ ổn định..."
                    if res.gesture == "DRAW_SIGN" and self._draw_sign_armed and res.hold_progress > 0.0:
                        held_s = res.hold_progress * config.DRAW_TOGGLE_HOLD_SEC
                        next_lbl = "tắt" if self.unified_ctrl.draw_mode else "bật"
                        action_msg = f"Giữ Trỏ+Út ({held_s:.1f}/{config.DRAW_TOGGLE_HOLD_SEC:.1f}s) để {next_lbl} vẽ"
            elif features is not None:
                self._lost_hand_frames = 0
                self._pending_count = 0
                if res.status == "CONTINUOUS":
                    action_msg = self.unified_ctrl.handle_continuous(features, res.gesture)
                elif res.status == "TRIGGERED":
                    if res.gesture == "FIST":
                        self.unified_ctrl.reset()
                        if self._fist_armed:
                            self._fist_armed = False
                            if self.is_mini_mode:
                                self._exit_mini_mode()
                                action_msg = "Đã mở rộng giao diện chính"
                            else:
                                self._enter_mini_mode()
                                action_msg = "Đã thu gọn sang Mini Bar"
                        else:
                            action_msg = "Thả nắm tay để hoàn tất"
                    elif res.gesture == "DRAW_SIGN":
                        if self._draw_sign_armed:
                            action_msg = self.unified_ctrl.handle_discrete(res.gesture)
                            self._draw_sign_armed = False
                            self._sync_draw_mode_visuals()
                        else:
                            action_msg = "Thả Trỏ + Út để hoàn tất chuyển chế độ"
                    else:
                        action_msg = self.unified_ctrl.handle_discrete(res.gesture)
                        if res.gesture in ("THUMB_UP", "THUMB_DOWN"):
                            self._volume_hud_until = time.monotonic() + 1.8
        except pyautogui.FailSafeException:
            self.is_paused = True
            self._pending_count = 0
            self._was_pinching = False
            self.unified_ctrl.reset()
            self._sync_pause_visuals()
            action_msg = "Tự bảo vệ góc màn hình — tạm dừng (F9 mở lại)"

        badge_status = "PAUSED" if self.is_paused else res.status
        clear_hint = None if self.is_paused else self.unified_ctrl.clear_progress_text
        clear_ratio = 0.0 if self.is_paused else self.unified_ctrl.clear_progress_ratio
        hold_ratio = (
            0.0
            if (
                self.is_paused
                or (res.gesture == "DRAW_SIGN" and not self._draw_sign_armed)
                or (res.gesture == "FIST" and not self._fist_armed)
            )
            else (res.hold_progress if res.status == "PENDING" else 0.0)
        )
        draw_mode_on = self.unified_ctrl.draw_mode

        vol_pct = None
        vol_dir = ""
        if not self.is_paused and time.monotonic() < self._volume_hud_until:
            vol_pct = self.unified_ctrl.vol_ctrl.last_volume_percent
            vol_dir = self.unified_ctrl.vol_ctrl.last_volume_dir

        if not self.is_paused and hold_ratio > 0.0 and clear_hint is None:
            pct_step = int(hold_ratio * 10) * 10
            if res.gesture == "FIST":
                next_lbl = "Mở rộng" if self.is_mini_mode else "Thu gọn"
                clear_hint = f"{next_lbl} {pct_step}% | Nắm tay"
            else:
                clear_hint = f"Giữ {pct_step}% | {res.gesture}"
        elif not self.is_paused and draw_mode_on and clear_hint is None and res.gesture != "FIST":
            tool_lbl = "LASER" if self.selected_brush == "Laser" else "BÚT VẼ"
            clear_hint = f"{tool_lbl} | 1 ngón vẽ" if res.gesture == "ONE_FINGER" else f"{tool_lbl} | Nhấc bút"

        self._update_status_badge(badge_status, res.gesture, custom_text=clear_hint)
        self.ar_hud.log_event(action_msg)

        if not is_window_visible:
            hud_action = "Đang di chuyển con trỏ chuột" if action_msg.startswith("Re chuot") else action_msg
            self.overlay.update_hud(
                badge_status,
                res.gesture,
                hud_action,
                clear_ratio=clear_ratio,
                draw_mode=draw_mode_on,
                hold_ratio=hold_ratio,
                volume_percent=vol_pct,
                volume_dir=vol_dir,
                profile=self.unified_ctrl.profile,
            )

        # Tính FPS làm mượt EMA cho hiển thị ổn định
        t_mid = time.perf_counter()
        inst_fps = 1.0 / max(t_mid - self.prev_time, 1e-6)
        self.prev_time = t_mid
        self._fps_ema = inst_fps if self._fps_ema <= 0.0 else (0.25 * inst_fps + 0.75 * self._fps_ema)

        if is_window_visible:
            self.last_frame_bgr = frame_bgr
            win_w = max(320, self.video_label.winfo_width() or self.screen_w)
            win_h = max(240, self.video_label.winfo_height() or self.screen_h)
            hud_gesture = "DRAW_SIGN" if (draw_mode_on and res.gesture == "ONE_FINGER") else res.gesture

            # Vẽ 4 góc ROI (y in [70..410]) + khung xương rồi cắt vừa 16:9 (y in [60..420]) -> thấy trọn 4 góc ROI
            self.ar_hud.draw(
                frame_bgr=frame_bgr,
                landmarks_px=landmarks_px,
                gesture=hud_gesture,
                clear_ratio=max(clear_ratio, hold_ratio),
                brush_color_bgr=self.unified_ctrl.canvas_ctrl.brush_color,
            )
            view_bgr = _crop_to_aspect(frame_bgr, win_w, win_h)
            self._draw_top_left_pill(view_bgr, badge_status, res.gesture, self._fps_ema, self._last_total_ms)

            if not self._video_text_cleared:
                self.video_label.configure(text="", image="")
                self._video_text_cleared = True

            if not self.blitter.blit(self.video_label, view_bgr):
                # Dự phòng trên hệ điều hành ngoài Windows
                resized = cv2.resize(view_bgr, (win_w, win_h), interpolation=cv2.INTER_LINEAR)
                display_rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                photo = ImageTk.PhotoImage(image=Image.fromarray(display_rgb))
                self._current_photo = photo
                self.video_label.configure(image=photo, text="")

            self._highlight_gesture_row(raw_gesture if not self.is_paused else None)
            self._set_action_msg(action_msg)

        # Đo tổng thời gian thực sự của cả vòng (gồm cả render khi cửa sổ đang mở)
        total_ms = (time.perf_counter() - t_start) * 1000.0
        self._last_total_ms = total_ms

        if self.camera_running and not self._closing:
            # Dùng after(1) để bắt kịp mọi khung 30 FPS (33.3 ms) mà không bị trễ thêm 15.6 ms của timer Windows
            self._after_id = self.root.after(1, self._update_frame)

    def _on_close(self) -> None:
        self._closing = True
        if self._hotkey_after_id is not None:
            try:
                self.root.after_cancel(self._hotkey_after_id)
            except Exception:
                pass
            self._hotkey_after_id = None
        self._stop_camera()
        if self.hud_win is not None and self.hud_win.winfo_exists():
            self.hud_win.destroy()
        if self.mini_win is not None and self.mini_win.winfo_exists():
            self.mini_win.destroy()
        self.overlay.destroy()
        self.tracker.close()
        self.root.quit()
        self.root.destroy()


def main():
    root = ctk.CTk()
    HandGestureApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
