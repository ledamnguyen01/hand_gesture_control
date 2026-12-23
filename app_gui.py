"""
app_gui.py — Giao diện Fullscreen Camera + Bảng điều khiển kính mờ bán trong suốt bên phải
(Dark Frosted Glass HUD) tích hợp Chế độ thống nhất & Lớp phủ vẽ trực tiếp lên màn hình
PowerPoint/Desktop (ScreenOverlay).

Thiết kế theo bản minh họa đã duyệt:
  - Camera & nhận diện bàn tay tràn toàn màn hình (Fullscreen, crop-to-fill giữ nguyên tỉ lệ).
  - Khung xương bàn tay mảnh màu trắng bạc + chấm sáng gọn, KHÔNG dây nối Bezier.
  - Bảng chức năng bên phải là cửa sổ kính mờ bán trong suốt (-alpha = 0.82) nổi trực tiếp trên camera.
  - Badge trạng thái góc trên-trái (Status · FPS · ms) trộn alpha trực tiếp lên khung hình.
  - Giữ nguyên 100% tính năng: Unified/Presentation, Rule/ML Trainer, Bút vẽ/Laser/Tẩy/Undo,
    Mini Floating Bar không cướp focus PowerPoint, phím tắt F8 / F9 / F11 / Esc.
"""

import ctypes
import sys
import threading
import time
import tkinter as tk
from tkinter import messagebox

import cv2
import customtkinter as ctk
import numpy as np
import pyautogui
from PIL import Image, ImageTk

import config
from preprocess import preprocess_pipeline
from hand_tracker import HandTracker
from gesture_logic import compute_features, classify_raw_gesture, GestureStabilizer
from screen_overlay import ScreenOverlay
from controllers import UnifiedController
from ar_hud import ARHudOverlay
from ml_classifier import MLGestureClassifier, TRAINABLE_GESTURES

ctk.set_appearance_mode("dark")

# Cờ Win32 giúp Mini Floating Bar không cướp focus bàn phím của PowerPoint
GWL_EXSTYLE = -20
WS_EX_NOACTIVATE = 0x08000000
VK_F8 = 0x77
VK_F9 = 0x78

# Độ trong suốt của bảng HUD bên phải (0.0 trong suốt hoàn toàn – 1.0 đặc)
HUD_PANEL_ALPHA = 0.82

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
    ("FIST", "Nắm tay", "Khóa lệnh"),
    ("ONE_FINGER", "1 ngón trỏ", "Di chuyển chuột"),
    ("PINCH", "Chụm cái + trỏ", "Click / Kéo thả"),
    ("TWO_FINGERS", "2 ngón", "Cuộn trang"),
    ("SLIDE", "3 / 4 ngón", "Slide kế / trước"),
    ("VOLUME", "Cái lên / xuống", "Âm lượng ±5%"),
    ("DRAW_SIGN", "Trỏ + Út / F8", "Bật/Tắt bút vẽ"),
    ("OPEN_PALM", "Xòe 5 ngón", "Xóa toàn bộ nét"),
]


def _fit_cover(frame_bgr: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Cắt giữa & phóng đều frame_bgr để lấp kín toàn màn hình mà không méo tỉ lệ."""
    sh, sw = frame_bgr.shape[:2]
    if target_w <= 1 or target_h <= 1:
        return frame_bgr
    src_ratio = sw / max(sh, 1)
    dst_ratio = target_w / max(target_h, 1)
    if src_ratio > dst_ratio:
        new_w = max(1, int(sh * dst_ratio))
        x0 = (sw - new_w) // 2
        cropped = frame_bgr[:, x0 : x0 + new_w]
    else:
        new_h = max(1, int(sw / dst_ratio))
        y0 = (sh - new_h) // 2
        cropped = frame_bgr[y0 : y0 + new_h, :]
    return cv2.resize(cropped, (target_w, target_h), interpolation=cv2.INTER_LINEAR)


class LatestFrameCamera:
    """
    Luồng nền đọc webcam theo mô hình Producer–Consumer (giữ đúng 1 khung hình tươi nhất).
    Tránh việc cap.read() chặn cứng luồng giao diện Tkinter 33–50 ms và loại bỏ độ trễ do dồn buffer cũ.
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

    def read_latest(self):
        """Lấy khung hình mới nhất không chặn (< 0.01 ms). Trả về (frame, seq)."""
        with self._lock:
            if self._frame is None:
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
    """Ứng dụng Fullscreen Camera + bảng chức năng bán trong suốt bên phải."""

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
        self.tracker = HandTracker()
        self.stabilizer = GestureStabilizer(hold_sec=config.HOLD_DURATION_SEC)
        self.unified_ctrl = UnifiedController(overlay=self.overlay)
        self.ar_hud = ARHudOverlay(max_logs=4)
        self.ml_clf = MLGestureClassifier()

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
        self._pending_count = 0
        self._was_pinching = False
        self._volume_hud_until: float = 0.0
        self.is_paused = False
        self.is_mini_mode = False
        self.last_frame_bgr = None
        self._current_photo = None
        self.prev_time = time.perf_counter()

        # Cache trạng thái UI để tránh gọi .configure() thừa
        self._last_highlight_key: str | None = None
        self._last_badge_key: tuple | None = None
        self._last_log_snapshot: str = ""
        self._current_badge_args: tuple[str, str, str | None] = ("OFF", "Camera tắt", None)

        # Trạng thái thu thập mẫu ML trực tiếp từ webcam
        self._ml_capture_label: str | None = None
        self._ml_capture_remaining: int = 0
        self._ml_win: ctk.CTkToplevel | None = None
        self._ml_status_lbl: ctk.CTkLabel | None = None

        # Biến giao diện & tham chiếu widget
        self.prep_var = tk.StringVar(value="Ảnh gốc (Mặc định)")
        self.profile_var = tk.StringVar(value="Tự do")
        self.classifier_var = tk.StringVar(value="Luật hình học")
        self.ar_hud_var = tk.BooleanVar(value=True)
        self.desktop_hud_var = tk.BooleanVar(value=True)
        self.selected_brush = "Do"
        self._last_brush_color = "Do"
        self.swatch_buttons: dict[str, ctk.CTkButton] = {}
        self.mini_swatch_buttons: dict[str, ctk.CTkButton] = {}
        self.gesture_row_widgets: dict[str, tuple[ctk.CTkFrame, ctk.CTkLabel, ctk.CTkLabel]] = {}

        # Cửa sổ HUD kính mờ bên phải & thanh Mini Bar trình chiếu
        self.hud_win: tk.Toplevel | None = None
        self.mini_win: tk.Toplevel | None = None
        self.mini_btn_draw: ctk.CTkButton | None = None
        self.mini_btn_laser: ctk.CTkButton | None = None
        self.mini_btn_eraser: ctk.CTkButton | None = None
        self._drag_offset = (0, 0)

        self._build_fullscreen_canvas()
        self._build_right_hud_panel()
        self._select_brush("Do")
        self.overlay.bring_to_top()

        # Phím tắt cửa sổ
        self.root.bind("<F11>", lambda _e: self._toggle_fullscreen())
        self.root.bind("<Escape>", lambda _e: self._exit_fullscreen())
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        if sys.platform == "win32":
            self._poll_global_hotkey()

    # ------------------------------------------------------------------
    # 1. NỀN CAMERA TOÀN MÀN HÌNH (FULLSCREEN VIEWPORT)
    # ------------------------------------------------------------------
    def _build_fullscreen_canvas(self) -> None:
        self.video_label = tk.Label(
            self.root,
            text="Camera đang tắt\nNhấn 'Bật Cam' ở bảng kính mờ bên phải để khởi chạy\n(F11: Toàn màn hình · F8: Bút vẽ · F9: Tạm dừng)",
            bg=PALETTE["canvas"],
            fg=PALETTE["muted"],
            font=("Segoe UI", 14),
            justify="center",
            bd=0,
            highlightthickness=0,
        )
        self.video_label.place(x=0, y=0, relwidth=1.0, relheight=1.0)

    def _toggle_fullscreen(self) -> None:
        self.is_fullscreen = not self.is_fullscreen
        self.root.attributes("-fullscreen", self.is_fullscreen)
        if not self.is_fullscreen:
            w = max(960, int(self.screen_w * 0.85))
            h = max(600, int(self.screen_h * 0.85))
            self.root.geometry(f"{w}x{h}+{(self.screen_w - w) // 2}+{(self.screen_h - h) // 2}")
        self._position_right_hud()
        self.overlay.bring_to_top()

    def _exit_fullscreen(self) -> None:
        if self.is_fullscreen:
            self._toggle_fullscreen()

    # ------------------------------------------------------------------
    # 2. BẢNG CHỨC NĂNG KÍNH MỜ BÁN TRONG SUỐT BÊN PHẢI (-alpha)
    # ------------------------------------------------------------------
    def _position_right_hud(self) -> None:
        if self.hud_win is None or not self.hud_win.winfo_exists():
            return
        panel_w = min(330, max(280, int(self.screen_w * 0.24)))
        margin = 14
        panel_h = self.screen_h - margin * 2
        pos_x = self.screen_w - panel_w - margin
        pos_y = margin
        self.hud_win.geometry(f"{panel_w}x{panel_h}+{pos_x}+{pos_y}")

    def _build_right_hud_panel(self) -> None:
        win = tk.Toplevel(self.root)
        win.overrideredirect(True)
        win.attributes("-topmost", True)
        try:
            win.attributes("-alpha", HUD_PANEL_ALPHA)
        except Exception:
            pass
        win.configure(bg=PALETTE["panel_border"])
        win.protocol("WM_DELETE_WINDOW", self._on_close)
        self.hud_win = win
        self._position_right_hud()

        # Viền mảnh 1px bên ngoài
        panel = ctk.CTkFrame(
            win,
            fg_color=PALETTE["panel"],
            corner_radius=12,
            border_width=0,
        )
        panel.pack(fill="both", expand=True, padx=1, pady=1)

        # Thanh tiêu đề cố định trên cùng của HUD
        header = ctk.CTkFrame(panel, fg_color="transparent")
        header.pack(fill="x", padx=12, pady=(10, 4))

        self.status_dot = ctk.CTkFrame(
            header, width=10, height=10, corner_radius=5, fg_color=PALETTE["muted"]
        )
        self.status_dot.pack(side="left", padx=(0, 8))

        title_stack = ctk.CTkFrame(header, fg_color="transparent")
        title_stack.pack(side="left")
        ctk.CTkLabel(
            title_stack,
            text="GESTURE CONTROL",
            font=("Segoe UI", 13, "bold"),
            text_color=PALETTE["ink"],
        ).pack(anchor="w")
        ctk.CTkLabel(
            title_stack,
            text="Fullscreen HUD · Nhóm 12",
            font=("Consolas", 10),
            text_color=PALETTE["muted"],
        ).pack(anchor="w")

        ctk.CTkButton(
            header,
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

        # Badge trạng thái nhỏ
        self.badge_state = ctk.CTkLabel(
            panel,
            text="OFF · Camera tắt",
            font=("Consolas", 11, "bold"),
            text_color=PALETTE["muted"],
            fg_color=PALETTE["surface"],
            corner_radius=6,
            padx=8,
            pady=3,
        )
        self.badge_state.pack(fill="x", padx=12, pady=(0, 6))

        # Vùng nội dung có thể cuộn nhẹ nếu màn hình thấp
        scroll = ctk.CTkScrollableFrame(
            panel,
            fg_color="transparent",
            scrollbar_button_color=PALETTE["surface_hover"],
            scrollbar_button_hover_color=PALETTE["panel_border"],
        )
        scroll.pack(fill="both", expand=True, padx=4, pady=(0, 4))

        # Hàng nút chính: Bật/Tắt Cam · Tạm dừng · Thu gọn
        btn_row = ctk.CTkFrame(scroll, fg_color="transparent")
        btn_row.pack(fill="x", padx=8, pady=(0, 6))
        btn_row.grid_columnconfigure((0, 1, 2), weight=1)

        self.btn_cam = ctk.CTkButton(
            btn_row,
            text="Bật Cam",
            height=30,
            corner_radius=7,
            font=("Segoe UI", 11, "bold"),
            fg_color=PALETTE["accent"],
            hover_color=PALETTE["accent_hover"],
            text_color="#FFFFFF",
            command=self._toggle_camera,
        )
        self.btn_cam.grid(row=0, column=0, sticky="ew", padx=(0, 3))

        self.btn_pause = ctk.CTkButton(
            btn_row,
            text="Tạm dừng",
            height=30,
            corner_radius=7,
            font=("Segoe UI", 11, "bold"),
            fg_color=PALETTE["surface"],
            hover_color=PALETTE["surface_hover"],
            text_color=PALETTE["ink"],
            border_width=1,
            border_color=PALETTE["divider"],
            command=self._toggle_pause,
        )
        self.btn_pause.grid(row=0, column=1, sticky="ew", padx=3)

        ctk.CTkButton(
            btn_row,
            text="Thu gọn",
            height=30,
            corner_radius=7,
            font=("Segoe UI", 11, "bold"),
            fg_color=PALETTE["surface"],
            hover_color=PALETTE["surface_hover"],
            text_color=PALETTE["ink"],
            border_width=1,
            border_color=PALETTE["divider"],
            command=self._enter_mini_mode,
        ).grid(row=0, column=2, sticky="ew", padx=(3, 0))

        self._add_divider(scroll)

        # Bộ lọc tiền xử lý camera
        prep_row = ctk.CTkFrame(scroll, fg_color="transparent")
        prep_row.pack(fill="x", padx=8, pady=4)
        ctk.CTkLabel(
            prep_row, text="Bộ lọc:", font=("Segoe UI", 11), text_color=PALETTE["muted"]
        ).pack(side="left", padx=(0, 6))
        self.prep_menu = ctk.CTkOptionMenu(
            prep_row,
            variable=self.prep_var,
            values=list(PREPROCESS_OPTIONS.keys()),
            height=26,
            corner_radius=6,
            font=("Segoe UI", 11),
            dropdown_font=("Segoe UI", 11),
            fg_color=PALETTE["surface"],
            button_color=PALETTE["surface_hover"],
            button_hover_color=PALETTE["panel_border"],
            text_color=PALETTE["ink"],
            dropdown_fg_color=PALETTE["panel"],
            dropdown_text_color=PALETTE["ink"],
            dropdown_hover_color=PALETTE["accent_tint"],
            command=lambda val: self._set_action_msg(f"Bộ lọc: {val}"),
        )
        self.prep_menu.pack(side="right", fill="x", expand=True)

        # Profile (Tự do / Thuyết trình)
        self.profile_seg = ctk.CTkSegmentedButton(
            scroll,
            values=["Tự do", "Thuyết trình"],
            variable=self.profile_var,
            height=26,
            font=("Segoe UI", 11, "bold"),
            fg_color=PALETTE["surface"],
            selected_color=PALETTE["accent"],
            selected_hover_color=PALETTE["accent_hover"],
            unselected_color=PALETTE["surface"],
            unselected_hover_color=PALETTE["surface_hover"],
            text_color=PALETTE["ink"],
            command=self._on_profile_change,
        )
        self.profile_seg.pack(fill="x", padx=8, pady=(4, 4))

        # Bộ nhận diện: Luật hình học / Học máy (ML) + nút Train ML
        ml_row = ctk.CTkFrame(scroll, fg_color="transparent")
        ml_row.pack(fill="x", padx=8, pady=(0, 4))
        self.clf_menu = ctk.CTkOptionMenu(
            ml_row,
            variable=self.classifier_var,
            values=["Luật hình học", "Học máy (ML)"],
            height=26,
            corner_radius=6,
            font=("Segoe UI", 11),
            dropdown_font=("Segoe UI", 11),
            fg_color=PALETTE["surface"],
            button_color=PALETTE["surface_hover"],
            button_hover_color=PALETTE["panel_border"],
            text_color=PALETTE["ink"],
            dropdown_fg_color=PALETTE["panel"],
            dropdown_text_color=PALETTE["ink"],
            command=self._on_classifier_change,
        )
        self.clf_menu.pack(side="left", fill="x", expand=True, padx=(0, 4))
        ctk.CTkButton(
            ml_row,
            text="Train ML",
            width=74,
            height=26,
            corner_radius=6,
            font=("Segoe UI", 11, "bold"),
            fg_color=PALETTE["surface"],
            hover_color=PALETTE["surface_hover"],
            text_color=PALETTE["ink"],
            border_width=1,
            border_color=PALETTE["divider"],
            command=self._open_ml_trainer,
        ).pack(side="right")

        # Thanh gạt AR HUD (khung xương) & HUD nổi Desktop
        sw_row = ctk.CTkFrame(scroll, fg_color="transparent")
        sw_row.pack(fill="x", padx=8, pady=(4, 4))
        self.hud_switch = ctk.CTkSwitch(
            sw_row,
            text="Khung xương",
            variable=self.ar_hud_var,
            font=("Segoe UI", 11),
            text_color=PALETTE["ink"],
            progress_color=PALETTE["accent"],
            fg_color=PALETTE["surface_hover"],
            switch_width=32,
            switch_height=16,
            command=lambda: self._set_action_msg(
                "Đã bật khung xương tay" if self.ar_hud_var.get() else "Đã ẩn khung xương tay"
            ),
        )
        self.hud_switch.pack(side="left")

        self.desktop_hud_switch = ctk.CTkSwitch(
            sw_row,
            text="HUD nổi",
            variable=self.desktop_hud_var,
            font=("Segoe UI", 11),
            text_color=PALETTE["ink"],
            progress_color=PALETTE["accent"],
            fg_color=PALETTE["surface_hover"],
            switch_width=32,
            switch_height=16,
            command=self._on_toggle_desktop_hud,
        )
        self.desktop_hud_switch.pack(side="right")

        # Thời gian giữ lệnh rời rạc
        hold_head = ctk.CTkFrame(scroll, fg_color="transparent")
        hold_head.pack(fill="x", padx=8, pady=(4, 0))
        ctk.CTkLabel(
            hold_head, text="Thời gian giữ lệnh", font=("Segoe UI", 11), text_color=PALETTE["muted"]
        ).pack(side="left")
        self.hold_label = ctk.CTkLabel(
            hold_head, text=f"{config.HOLD_DURATION_SEC:.1f} s", font=("Consolas", 11, "bold"), text_color=PALETTE["ink"]
        )
        self.hold_label.pack(side="right")
        self.hold_slider = ctk.CTkSlider(
            scroll,
            from_=0.4,
            to=2.0,
            number_of_steps=16,
            height=14,
            progress_color=PALETTE["accent"],
            button_color=PALETTE["ink"],
            button_hover_color=PALETTE["accent_text"],
            fg_color=PALETTE["surface_hover"],
            command=self._on_hold_duration_change,
        )
        self.hold_slider.set(config.HOLD_DURATION_SEC)
        self.hold_slider.pack(fill="x", padx=8, pady=(2, 6))

        self._add_divider(scroll)

        # Khu vực Bút vẽ / Laser / Tẩy
        draw_head = ctk.CTkFrame(scroll, fg_color="transparent")
        draw_head.pack(fill="x", padx=8, pady=(2, 4))
        ctk.CTkLabel(
            draw_head, text="BÚT VẼ / LASER", font=("Segoe UI", 10, "bold"), text_color=PALETTE["muted"]
        ).pack(side="left")
        self.btn_draw_mode = ctk.CTkButton(
            draw_head,
            text="Bật bút (F8)",
            width=96,
            height=22,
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
        swatch_row.pack(fill="x", padx=8, pady=(2, 4))
        for cname, _lbl, hex_col, hover_col in BRUSH_SWATCHES:
            btn = ctk.CTkButton(
                swatch_row,
                text="",
                width=22,
                height=22,
                corner_radius=11,
                fg_color=hex_col,
                hover_color=hover_col,
                border_width=0,
                border_color=PALETTE["ink"],
                command=lambda n=cname: self._select_brush(n),
            )
            btn.pack(side="left", padx=(0, 6))
            self.swatch_buttons[cname] = btn

        self.btn_laser = ctk.CTkButton(
            swatch_row,
            text="Laser",
            width=48,
            height=22,
            corner_radius=6,
            font=("Segoe UI", 10, "bold"),
            fg_color=PALETTE["surface"],
            hover_color=PALETTE["red_tint"],
            text_color=PALETTE["red"],
            border_width=1,
            border_color=PALETTE["divider"],
            command=lambda: self._select_brush("Laser"),
        )
        self.btn_laser.pack(side="left", padx=(2, 4))
        self.swatch_buttons["Laser"] = self.btn_laser

        self.btn_eraser = ctk.CTkButton(
            swatch_row,
            text="Tẩy",
            width=58,
            height=22,
            corner_radius=6,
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
        self.brush_label.pack(anchor="w", padx=8)

        size_row = ctk.CTkFrame(scroll, fg_color="transparent")
        size_row.pack(fill="x", padx=8, pady=(2, 0))
        ctk.CTkLabel(
            size_row, text="Độ dày nét", font=("Segoe UI", 10), text_color=PALETTE["muted"]
        ).pack(side="left")
        self.size_label = ctk.CTkLabel(
            size_row, text="5 px", font=("Consolas", 10, "bold"), text_color=PALETTE["ink"]
        )
        self.size_label.pack(side="right")
        self.size_slider = ctk.CTkSlider(
            scroll,
            from_=2,
            to=14,
            number_of_steps=12,
            height=14,
            progress_color=PALETTE["accent"],
            button_color=PALETTE["ink"],
            button_hover_color=PALETTE["accent_text"],
            fg_color=PALETTE["surface_hover"],
            command=self._on_thickness_change,
        )
        self.size_slider.set(self.unified_ctrl.canvas_ctrl.brush_thickness)
        self.size_slider.pack(fill="x", padx=8, pady=(2, 6))

        tool_row = ctk.CTkFrame(scroll, fg_color="transparent")
        tool_row.pack(fill="x", padx=8, pady=(0, 6))
        tool_row.grid_columnconfigure((0, 1, 2), weight=1)
        for col_i, (txt, cmd) in enumerate(
            [("Hoàn tác", self._undo_stroke), ("Xóa nét", self._clear_strokes), ("Lưu ảnh", self._save_screen)]
        ):
            ctk.CTkButton(
                tool_row,
                text=txt,
                height=24,
                corner_radius=6,
                font=("Segoe UI", 10, "bold"),
                fg_color=PALETTE["accent_tint"] if col_i == 2 else PALETTE["surface"],
                hover_color=PALETTE["accent_hover"] if col_i == 2 else PALETTE["surface_hover"],
                text_color=PALETTE["accent_text"] if col_i == 2 else PALETTE["ink"],
                border_width=1,
                border_color=PALETTE["divider"],
                command=cmd,
            ).grid(row=0, column=col_i, sticky="ew", padx=(0 if col_i == 0 else 2, 0 if col_i == 2 else 2))

        self._add_divider(scroll)

        # Bảng cử chỉ thống nhất (highlight live)
        ctk.CTkLabel(
            scroll, text="BẢNG CỬ CHỈ", font=("Segoe UI", 10, "bold"), text_color=PALETTE["muted"]
        ).pack(anchor="w", padx=8, pady=(2, 3))

        for key, left_txt, right_txt in GESTURE_ROWS:
            row_fr = ctk.CTkFrame(scroll, fg_color="transparent", corner_radius=5, height=20)
            row_fr.pack(fill="x", padx=6, pady=1)
            lbl_l = ctk.CTkLabel(
                row_fr, text=left_txt, font=("Segoe UI", 10, "bold"), text_color=PALETTE["ink"]
            )
            lbl_l.pack(side="left", padx=(6, 0), pady=1)
            lbl_r = ctk.CTkLabel(
                row_fr, text=right_txt, font=("Segoe UI", 10), text_color=PALETTE["muted"]
            )
            lbl_r.pack(side="right", padx=(0, 6), pady=1)
            self.gesture_row_widgets[key] = (row_fr, lbl_l, lbl_r)

        # Khu vực log monospace cố định ở đáy HUD (giống terminal mờ trong bản minh họa)
        log_box = ctk.CTkFrame(
            panel,
            fg_color="#0F141D",
            corner_radius=8,
            border_width=1,
            border_color=PALETTE["divider"],
        )
        log_box.pack(fill="x", side="bottom", padx=10, pady=(4, 10))

        self.telemetry_label = ctk.CTkLabel(
            log_box,
            text="> [--] waiting camera\n> S=---  d=----  [-----]\n> Vol: --%",
            font=("Consolas", 10),
            text_color="#86EFAC",
            justify="left",
            anchor="w",
        )
        self.telemetry_label.pack(fill="x", padx=8, pady=6)

        self.action_label = ctk.CTkLabel(
            panel,
            text="Nhấn 'Bật Cam' để bắt đầu",
            font=("Segoe UI", 10),
            text_color=PALETTE["muted"],
            anchor="w",
        )
        self.action_label.pack(fill="x", side="bottom", padx=12, pady=(0, 2))

    def _add_divider(self, parent) -> None:
        ctk.CTkFrame(parent, height=1, fg_color=PALETTE["divider"]).pack(fill="x", padx=8, pady=4)

    # ------------------------------------------------------------------
    # VẼ BADGE TRẠNG THÁI TRONG SUỐT GÓC TRÊN-TRÁI (KHÔNG FLICKER)
    # ------------------------------------------------------------------
    def _draw_top_left_pill(
        self, frame_bgr: np.ndarray, status: str, gesture: str, fps: float, latency_ms: float
    ) -> None:
        h, w = frame_bgr.shape[:2]
        if self.is_paused or status == "PAUSED":
            dot_col, text = PALETTE["amber_bgr"], f"PAUSED  |  {fps:4.1f} FPS  ·  {latency_ms:4.1f} ms"
        elif gesture == "FIST":
            dot_col, text = PALETTE["red_bgr"], f"LOCKED · FIST  |  {fps:4.1f} FPS  ·  {latency_ms:4.1f} ms"
        elif status == "CONTINUOUS":
            dot_col, text = PALETTE["green_bgr"], f"ACTIVE · {gesture}  |  {fps:4.1f} FPS  ·  {latency_ms:4.1f} ms"
        elif status == "TRIGGERED":
            dot_col, text = (246, 130, 59), f"CMD · {gesture}  |  {fps:4.1f} FPS  ·  {latency_ms:4.1f} ms"
        else:
            dot_col, text = PALETTE["slate_bgr"], f"IDLE · {gesture}  |  {fps:4.1f} FPS  ·  {latency_ms:4.1f} ms"

        x1, y1 = 18, 18
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        x2 = min(w - 20, x1 + tw + 46)
        y2 = min(h - 20, y1 + th + 20)
        if x2 <= x1 or y2 <= y1:
            return

        roi = frame_bgr[y1:y2, x1:x2]
        pill = np.full_like(roi, (28, 22, 18))
        cv2.addWeighted(pill, 0.65, roi, 0.35, 0, dst=roi)
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (105, 118, 138), 1, cv2.LINE_AA)
        cv2.circle(frame_bgr, (x1 + 16, (y1 + y2) // 2), 5, dot_col, -1, cv2.LINE_AA)
        cv2.putText(
            frame_bgr,
            text,
            (x1 + 30, y2 - 11),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (241, 245, 249),
            1,
            cv2.LINE_AA,
        )

    # ------------------------------------------------------------------
    # PHÍM TẮT KHẨN CẤP TOÀN CỤC (F8: BẬT/TẮT BÚT VẼ | F9: TẠM DỪNG)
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
        except Exception:
            pass
        self._hotkey_after_id = self.root.after(80, self._poll_global_hotkey)

    # ------------------------------------------------------------------
    # CHẾ ĐỘ THU GỌN KHI TRÌNH CHIẾU (MINI FLOATING BAR — KHÔNG CƯỚP FOCUS)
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
        win.attributes("-topmost", True)
        try:
            win.attributes("-alpha", 0.88)
        except Exception:
            pass
        win.configure(bg=PALETTE["panel_border"])
        win.protocol("WM_DELETE_WINDOW", self._exit_mini_mode)

        bar = ctk.CTkFrame(win, fg_color=PALETTE["panel"], corner_radius=12, border_width=0)
        bar.pack(fill="both", expand=True, padx=1, pady=1)

        inner = ctk.CTkFrame(bar, fg_color="transparent")
        inner.pack(fill="x", padx=10, pady=6)

        for widget in (bar, inner):
            widget.bind("<ButtonPress-1>", self._start_drag_mini)
            widget.bind("<B1-Motion>", self._do_drag_mini)

        self.mini_badge = ctk.CTkLabel(
            inner,
            text="OFF · Camera tắt",
            font=("Consolas", 11, "bold"),
            text_color=PALETTE["muted"],
            fg_color=PALETTE["surface"],
            corner_radius=999,
            padx=10,
            pady=3,
        )
        self.mini_badge.pack(side="left", padx=(0, 8))

        self.mini_btn_draw = ctk.CTkButton(
            inner,
            text="Bút vẽ",
            width=66,
            height=26,
            corner_radius=8,
            font=("Segoe UI", 11, "bold"),
            fg_color=PALETTE["surface"],
            hover_color=PALETTE["surface_hover"],
            text_color=PALETTE["ink"],
            border_width=1,
            border_color=PALETTE["divider"],
            command=self._toggle_draw_mode,
        )
        self.mini_btn_draw.pack(side="left", padx=(0, 6))

        self.mini_swatch_buttons.clear()
        for cname, _lbl, hex_col, hover_col in BRUSH_SWATCHES:
            b = ctk.CTkButton(
                inner,
                text="",
                width=22,
                height=22,
                corner_radius=11,
                fg_color=hex_col,
                hover_color=hover_col,
                border_width=0,
                border_color=PALETTE["ink"],
                command=lambda n=cname: self._select_brush(n),
            )
            b.pack(side="left", padx=3)
            self.mini_swatch_buttons[cname] = b

        self.mini_btn_laser = ctk.CTkButton(
            inner,
            text="Laser",
            width=52,
            height=26,
            corner_radius=8,
            font=("Segoe UI", 11, "bold"),
            fg_color=PALETTE["surface"],
            hover_color=PALETTE["red_tint"],
            text_color=PALETTE["red"],
            border_width=1,
            border_color=PALETTE["divider"],
            command=lambda: self._select_brush("Laser"),
        )
        self.mini_btn_laser.pack(side="left", padx=(4, 2))

        self.mini_btn_eraser = ctk.CTkButton(
            inner,
            text="Tẩy",
            width=56,
            height=26,
            corner_radius=8,
            font=("Segoe UI", 11, "bold"),
            fg_color=PALETTE["surface"],
            hover_color=PALETTE["surface_hover"],
            text_color=PALETTE["ink"],
            border_width=1,
            border_color=PALETTE["divider"],
            command=self._toggle_eraser,
        )
        self.mini_btn_eraser.pack(side="left", padx=(2, 3))

        ctk.CTkButton(
            inner,
            text="Hoàn tác",
            width=68,
            height=26,
            corner_radius=8,
            font=("Segoe UI", 11, "bold"),
            fg_color=PALETTE["surface"],
            hover_color=PALETTE["surface_hover"],
            text_color=PALETTE["ink"],
            command=self._undo_stroke,
        ).pack(side="left", padx=3)

        ctk.CTkButton(
            inner,
            text="Xóa nét",
            width=64,
            height=26,
            corner_radius=8,
            font=("Segoe UI", 11, "bold"),
            fg_color=PALETTE["surface"],
            hover_color=PALETTE["surface_hover"],
            text_color=PALETTE["ink"],
            command=self._clear_strokes,
        ).pack(side="left", padx=3)

        self.mini_btn_pause = ctk.CTkButton(
            inner,
            text="Tạm dừng",
            width=74,
            height=26,
            corner_radius=8,
            font=("Segoe UI", 11, "bold"),
            fg_color=PALETTE["surface"],
            hover_color=PALETTE["surface_hover"],
            text_color=PALETTE["ink"],
            command=self._toggle_pause,
        )
        self.mini_btn_pause.pack(side="left", padx=3)

        ctk.CTkButton(
            inner,
            text="Mở rộng",
            width=72,
            height=26,
            corner_radius=8,
            font=("Segoe UI", 11, "bold"),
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
        pos_x = max(20, (self.screen_w - bar_w) // 2)
        win.geometry(f"+{pos_x}+12")

    def _start_drag_mini(self, event) -> None:
        if self.mini_win is not None:
            self._drag_offset = (event.x, event.y)

    def _do_drag_mini(self, event) -> None:
        if self.mini_win is not None:
            x = self.mini_win.winfo_x() + (event.x - self._drag_offset[0])
            y = self.mini_win.winfo_y() + (event.y - self._drag_offset[1])
            self.mini_win.geometry(f"+{x}+{y}")

    def _enter_mini_mode(self) -> None:
        self._ensure_mini_bar()
        self.is_mini_mode = True
        if self.hud_win is not None and self.hud_win.winfo_exists():
            self.hud_win.withdraw()
        self.root.withdraw()
        if self.mini_win is not None:
            self.mini_win.deiconify()
            self.mini_win.lift()
            self._apply_noactivate(self.mini_win)

    def _exit_mini_mode(self) -> None:
        self.is_mini_mode = False
        if self.mini_win is not None and self.mini_win.winfo_exists():
            self.mini_win.withdraw()
        self.root.deiconify()
        self.root.lift()
        if self.hud_win is not None and self.hud_win.winfo_exists():
            self.hud_win.deiconify()
            self.hud_win.lift()
        self.overlay.bring_to_top()

    # ------------------------------------------------------------------
    # TƯƠNG TÁC NGƯỜI DÙNG & CẬP NHẬT TRẠNG THÁI
    # ------------------------------------------------------------------
    def _set_action_msg(self, msg: str) -> None:
        self.action_label.configure(text=msg[:44])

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
        self.brush_label.configure(text=f"{label_map.get(name, name)} · 1 ngón vẽ | 2 ngón nhấc bút")
        self._sync_swatch_visuals()
        self._set_action_msg(f"Bút: {label_map.get(name, name)}")

    def _on_profile_change(self, val: str) -> None:
        prof = "present" if val == "Thuyết trình" else "free"
        self.unified_ctrl.set_profile(prof)
        msg = (
            "Profile Thuyết trình: khóa chuột, giữ Slide/Vẽ"
            if prof == "present"
            else "Profile Tự do: mở toàn bộ chức năng"
        )
        self._set_action_msg(msg)

    def _on_classifier_change(self, val: str) -> None:
        if val == "Học máy (ML)" and not self.ml_clf.is_ready():
            messagebox.showinfo(
                "Chưa có mô hình Học máy",
                "Chưa tìm thấy file mô hình đã huấn luyện.\n"
                "Hãy bấm 'Train ML' để ghi mẫu tay thật và huấn luyện RandomForest / MLP trước.",
            )
            self.classifier_var.set("Luật hình học")
            return
        self.stabilizer.reset_counter()
        self._set_action_msg(f"Bộ nhận diện: {val}")

    def _open_ml_trainer(self) -> None:
        if self._ml_win is not None and self._ml_win.winfo_exists():
            self._ml_win.focus()
            return

        win = ctk.CTkToplevel(self.root)
        win.title("Thu thập mẫu & Huấn luyện Học máy (Chương 7)")
        win.geometry("420x340")
        win.configure(fg_color=PALETTE["canvas"])
        win.attributes("-topmost", True)
        self._ml_win = win

        card = ctk.CTkFrame(
            win, fg_color=PALETTE["panel"], corner_radius=12, border_width=1, border_color=PALETTE["panel_border"]
        )
        card.pack(fill="both", expand=True, padx=12, pady=12)

        ctk.CTkLabel(
            card, text="Thu thập dữ liệu 21 điểm mốc (42 chiều)", font=("Segoe UI", 13, "bold"), text_color=PALETTE["ink"]
        ).pack(anchor="w", padx=12, pady=(10, 6))

        lbl_var = tk.StringVar(value=TRAINABLE_GESTURES[0])
        model_var = tk.StringVar(value="RandomForest (nhanh, ổn định)")

        row1 = ctk.CTkFrame(card, fg_color="transparent")
        row1.pack(fill="x", padx=12, pady=4)
        ctk.CTkLabel(row1, text="Nhãn cử chỉ:", font=("Segoe UI", 11), text_color=PALETTE["muted"]).pack(side="left")
        ctk.CTkOptionMenu(
            row1, variable=lbl_var, values=TRAINABLE_GESTURES, width=180, height=28,
            fg_color=PALETTE["surface"], button_color=PALETTE["surface_hover"], text_color=PALETTE["ink"],
            dropdown_fg_color=PALETTE["panel"], dropdown_text_color=PALETTE["ink"],
        ).pack(side="right")

        row2 = ctk.CTkFrame(card, fg_color="transparent")
        row2.pack(fill="x", padx=12, pady=4)
        ctk.CTkLabel(row2, text="Thuật toán:", font=("Segoe UI", 11), text_color=PALETTE["muted"]).pack(side="left")
        ctk.CTkOptionMenu(
            row2, variable=model_var, values=["RandomForest (nhanh, ổn định)", "MLP Neural Net (góc nghiêng)"],
            width=210, height=28, fg_color=PALETTE["surface"], button_color=PALETTE["surface_hover"],
            text_color=PALETTE["ink"], dropdown_fg_color=PALETTE["panel"], dropdown_text_color=PALETTE["ink"],
        ).pack(side="right")

        self._ml_status_lbl = ctk.CTkLabel(
            card,
            text=self._format_ml_summary(),
            font=("Consolas", 11),
            text_color=PALETTE["ink"],
            fg_color=PALETTE["surface"],
            corner_radius=8,
            justify="left",
            padx=10,
            pady=8,
        )
        self._ml_status_lbl.pack(fill="x", padx=12, pady=10)

        btn_row = ctk.CTkFrame(card, fg_color="transparent")
        btn_row.pack(fill="x", padx=12, pady=(4, 10))
        btn_row.grid_columnconfigure((0, 1), weight=1)

        def _start_capture():
            if not self.camera_running:
                messagebox.showwarning("Chưa bật camera", "Hãy bấm 'Bật Cam' trước khi ghi mẫu tay.")
                return
            self._ml_capture_label = lbl_var.get()
            self._ml_capture_remaining = 20
            if self._ml_status_lbl is not None:
                self._ml_status_lbl.configure(text=f"Đang ghi 20 mẫu cho {self._ml_capture_label}...")

        def _run_train():
            mtype = "mlp" if model_var.get().startswith("MLP") else "rf"
            try:
                info = self.ml_clf.train(model_type=mtype)
                self.classifier_var.set("Học máy (ML)")
                if self._ml_status_lbl is not None:
                    self._ml_status_lbl.configure(
                        text=(
                            f"Train xong ({info['model_type'].upper()})!\n"
                            f"Số mẫu: {info['num_samples']} | Số lớp: {info['num_classes']}\n"
                            f"Độ chính xác: {info['accuracy']*100:.1f}%\n"
                            "Đã tự động bật bộ nhận diện Học máy (ML)."
                        )
                    )
            except Exception as exc:
                messagebox.showerror("Lỗi huấn luyện ML", str(exc))

        ctk.CTkButton(
            btn_row, text="Ghi 20 mẫu tay", height=32, corner_radius=8,
            font=("Segoe UI", 12, "bold"), fg_color=PALETTE["accent"], hover_color=PALETTE["accent_hover"],
            text_color="#FFFFFF", command=_start_capture,
        ).grid(row=0, column=0, sticky="ew", padx=(0, 4))

        ctk.CTkButton(
            btn_row, text="Train Model", height=32, corner_radius=8,
            font=("Segoe UI", 12, "bold"), fg_color=PALETTE["green"], hover_color="#16A34A",
            text_color="#FFFFFF", command=_run_train,
        ).grid(row=0, column=1, sticky="ew", padx=(4, 0))

    def _format_ml_summary(self) -> str:
        counts = self.ml_clf.get_sample_counts()
        total = sum(counts.values())
        acc_str = f"{self.ml_clf.last_accuracy*100:.1f}%" if self.ml_clf.last_accuracy is not None else "Chưa train"
        top_items = ", ".join(f"{k}:{v}" for k, v in list(counts.items())[:4]) or "Chưa có dữ liệu"
        return f"Tổng mẫu CSV: {total} | Model: {self.ml_clf.model_type.upper()} ({acc_str})\n{top_items}"

    def _sync_draw_mode_visuals(self) -> None:
        is_draw = self.unified_ctrl.draw_mode
        if is_draw:
            self.btn_draw_mode.configure(
                text="Đang vẽ (F8)",
                fg_color=PALETTE["amber_tint"],
                hover_color="#4D3D1C",
                text_color=PALETTE["amber_text"],
                border_color=PALETTE["amber"],
            )
        else:
            self.btn_draw_mode.configure(
                text="Bật bút (F8)",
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
        msg = "ĐÃ BẬT BÚT VẼ — 1 ngón vẽ, 2 ngón nhấc bút" if enabled else "Đã tắt bút vẽ — quay về điều khiển chuột"
        self._set_action_msg(msg)
        if self.camera_running and self.desktop_hud_var.get():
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
        self.unified_ctrl.clear_hold_sec = sec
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
        out = self.unified_ctrl.canvas_ctrl.save_image(self.last_frame_bgr)
        self._set_action_msg(f"Đã lưu: {out}")

    def _sync_pause_visuals(self) -> None:
        if self.is_paused:
            self.btn_pause.configure(
                text="Tiếp tục",
                fg_color=PALETTE["amber_tint"],
                hover_color="#4D3D1C",
                text_color=PALETTE["amber_text"],
                border_color=PALETTE["amber"],
            )
            if self.mini_win is not None and self.mini_win.winfo_exists():
                self.mini_btn_pause.configure(
                    text="Tiếp tục",
                    fg_color=PALETTE["amber_tint"],
                    text_color=PALETTE["amber_text"],
                )
        else:
            self.btn_pause.configure(
                text="Tạm dừng",
                fg_color=PALETTE["surface"],
                hover_color=PALETTE["surface_hover"],
                text_color=PALETTE["ink"],
                border_color=PALETTE["divider"],
            )
            if self.mini_win is not None and self.mini_win.winfo_exists():
                self.mini_btn_pause.configure(
                    text="Tạm dừng",
                    fg_color=PALETTE["surface"],
                    text_color=PALETTE["ink"],
                )

    def _on_toggle_desktop_hud(self) -> None:
        show = bool(self.desktop_hud_var.get()) and self.camera_running
        self.overlay.set_hud_visible(show)
        self._set_action_msg(
            "Đã bật thẻ HUD nổi" if self.desktop_hud_var.get() else "Đã tắt thẻ HUD nổi"
        )

    def _toggle_pause(self) -> None:
        self.is_paused = not self.is_paused
        self._sync_pause_visuals()
        if self.is_paused:
            self._pending_count = 0
            self._was_pinching = False
            self.unified_ctrl.reset()
            self._update_status_badge("PAUSED", "Tạm dừng")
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
                if backend is None:
                    cap_try = cv2.VideoCapture(config.CAMERA_INDEX)
                else:
                    cap_try = cv2.VideoCapture(config.CAMERA_INDEX, backend)
                if cap_try is None or not cap_try.isOpened():
                    if cap_try is not None:
                        cap_try.release()
                    return None
                cap_try.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
                cap_try.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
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
                text="Bật Cam",
                state="normal",
                fg_color=PALETTE["accent"],
                hover_color=PALETTE["accent_hover"],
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
        self._was_pinching = False
        self.prev_time = time.perf_counter()
        self.btn_cam.configure(
            text="Tắt Cam",
            state="normal",
            fg_color=PALETTE["red"],
            hover_color=PALETTE["red_hover"],
        )
        self.overlay.set_hud_visible(bool(self.desktop_hud_var.get()))
        self.overlay.bring_to_top()
        self._update_frame()

    def _clear_video_image(self, text: str) -> None:
        self._current_photo = None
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
        self._pending_count = 0
        self._was_pinching = False
        self.overlay.set_hud_visible(False)
        if self.cam_reader is not None:
            self.cam_reader.release()
            self.cam_reader = None
        self.btn_cam.configure(
            text="Bật Cam",
            state="normal",
            fg_color=PALETTE["accent"],
            hover_color=PALETTE["accent_hover"],
        )
        self._clear_video_image(
            reason or "Camera đang tắt\nNhấn 'Bật Cam' ở bảng kính mờ bên phải để khởi chạy"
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
            dot, bg, fg, txt = PALETTE["muted"], PALETTE["surface"], PALETTE["muted"], f"OFF · {gesture}"
        elif status == "PAUSED" or self.is_paused:
            dot, bg, fg, txt = PALETTE["amber"], PALETTE["amber_tint"], PALETTE["amber_text"], "PAUSED · Tạm dừng"
        elif gesture == "FIST":
            dot, bg, fg, txt = PALETTE["red"], PALETTE["red_tint"], "#FCA5A5", "LOCKED · Nắm tay"
        elif gesture == "DRAW_SIGN":
            dot, bg, fg, txt = PALETTE["amber"], PALETTE["amber_tint"], PALETTE["amber_text"], "DRAWING · Đang vẽ"
        elif custom_text:
            dot, bg, fg, txt = PALETTE["amber"], PALETTE["amber_tint"], PALETTE["amber_text"], custom_text
        elif status == "TRIGGERED":
            dot, bg, fg, txt = PALETTE["accent"], PALETTE["accent_tint"], PALETTE["accent_text"], f"CMD · {gesture}"
        elif status == "CONTINUOUS":
            dot, bg, fg, txt = PALETTE["green"], "#143524", "#86EFAC", f"ACTIVE · {gesture}"
        else:
            dot, bg, fg, txt = PALETTE["muted"], PALETTE["surface"], PALETTE["muted"], f"IDLE · {gesture}"

        self.status_dot.configure(fg_color=dot)
        self.badge_state.configure(text=txt, fg_color=bg, text_color=fg)
        if self.mini_win is not None and self.mini_win.winfo_exists():
            self.mini_badge.configure(text=txt, fg_color=bg, text_color=fg)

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

    def _update_telemetry_log(self, features: dict | None, status: str, gesture: str) -> None:
        logs = self.ar_hud.get_recent_logs(1)
        top_line = logs[0] if logs else f"> [{status.lower()}] {gesture}"
        if features is not None:
            bits = "".join(str(b) for b in features["fingers"])
            feat_line = f"> S={int(features['palm_size'])}px d={features['pinch_dist']:.2f} [{bits}]"
        else:
            feat_line = "> S=---  d=----  [-----]"
        vol_pct = self.unified_ctrl.vol_ctrl.last_volume_percent
        vol_line = f"> Vol: {vol_pct}%" if vol_pct is not None else "> Vol: --%"
        snapshot = f"{top_line}\n{feat_line}\n{vol_line}"
        if snapshot != self._last_log_snapshot:
            self._last_log_snapshot = snapshot
            self.telemetry_label.configure(text=snapshot)

    # ------------------------------------------------------------------
    # VÒNG LẶP XỬ LÝ KHUNG HÌNH FULLSCREEN (BÙ ĐỘ TRỄ TỐI ƯU FPS)
    # ------------------------------------------------------------------
    def _update_frame(self) -> None:
        self._after_id = None
        if not self.camera_running or self.cam_reader is None or self._closing:
            return

        if self.cam_reader.disconnected:
            self._stop_camera("Mất tín hiệu webcam (bị ngắt hoặc ứng dụng khác chiếm quyền).")
            return

        t_start = time.perf_counter()
        raw_frame, seq = self.cam_reader.read_latest()
        if raw_frame is None or seq == self._last_frame_seq:
            self._after_id = self.root.after(10, self._update_frame)
            return
        self._last_frame_seq = seq

        denoise_mode, light_mode = PREPROCESS_OPTIONS[self.prep_var.get()]
        frame_bgr, frame_rgb = preprocess_pipeline(raw_frame, denoise_mode, light_mode)

        self.overlay.tick_laser(0.6)

        landmarks_px = self.tracker.detect(frame_rgb)
        features = None
        raw_gesture = None
        if landmarks_px is not None:
            if self._ml_capture_remaining > 0 and self._ml_capture_label:
                self.ml_clf.append_sample(self._ml_capture_label, landmarks_px)
                self._ml_capture_remaining -= 1
                if (
                    self._ml_capture_remaining == 0
                    and self._ml_status_lbl is not None
                    and self._ml_win is not None
                    and self._ml_win.winfo_exists()
                ):
                    self._ml_status_lbl.configure(text=self._format_ml_summary())

            features = compute_features(landmarks_px)
            if self.classifier_var.get() == "Học máy (ML)" and self.ml_clf.is_ready():
                raw_gesture, _conf = self.ml_clf.predict(landmarks_px)
            else:
                raw_gesture = classify_raw_gesture(features, was_pinching=self._was_pinching)
        self._was_pinching = raw_gesture == "PINCH"

        res = self.stabilizer.update(
            raw_gesture=raw_gesture,
            is_paused=self.is_paused,
            continuous_gestures=UnifiedController.CONTINUOUS_GESTURES,
        )

        action_msg = "Đang chờ thao tác"
        try:
            if res.should_reset:
                self._pending_count = 0
                self._was_pinching = False
                self.unified_ctrl.reset()
                if self.is_paused:
                    action_msg = "Đang tạm dừng lệnh (F9 mở lại)"
                elif raw_gesture == "FIST":
                    action_msg = "Khóa lệnh bằng cử chỉ Nắm tay"
                else:
                    action_msg = "Không phát hiện bàn tay"
            elif res.status == "PENDING":
                self._pending_count += 1
                if self._pending_count >= config.PENDING_GRACE_FRAMES:
                    action_msg = self.unified_ctrl.on_pending()
                else:
                    action_msg = "Đang giữ ổn định..."
            elif features is not None:
                self._pending_count = 0
                if res.status == "CONTINUOUS":
                    action_msg = self.unified_ctrl.handle_continuous(features, res.gesture)
                elif res.status == "TRIGGERED":
                    action_msg = self.unified_ctrl.handle_discrete(res.gesture)
                    if res.gesture == "DRAW_SIGN":
                        self._sync_draw_mode_visuals()
                    elif res.gesture in ("THUMB_UP", "THUMB_DOWN"):
                        self._volume_hud_until = time.monotonic() + 1.8
        except pyautogui.FailSafeException:
            self.is_paused = True
            self._pending_count = 0
            self._was_pinching = False
            self.unified_ctrl.reset()
            self._sync_pause_visuals()
            action_msg = "Tự bảo vệ góc màn hình — tạm dừng (F9 mở lại)"

        t_now = time.perf_counter()
        latency_ms = (t_now - t_start) * 1000.0
        fps = 1.0 / max(t_now - self.prev_time, 1e-6)
        self.prev_time = t_now

        badge_status = "PAUSED" if self.is_paused else res.status
        clear_hint = None if self.is_paused else self.unified_ctrl.clear_progress_text
        clear_ratio = 0.0 if self.is_paused else self.unified_ctrl.clear_progress_ratio
        hold_ratio = 0.0 if self.is_paused else (res.hold_progress if res.status == "PENDING" else 0.0)
        draw_mode_on = self.unified_ctrl.draw_mode

        vol_pct = None
        vol_dir = ""
        if not self.is_paused and time.monotonic() < self._volume_hud_until:
            vol_pct = self.unified_ctrl.vol_ctrl.last_volume_percent
            vol_dir = self.unified_ctrl.vol_ctrl.last_volume_dir

        if not self.is_paused and hold_ratio > 0.0 and clear_hint is None:
            clear_hint = f"Đang giữ ({int(hold_ratio * 100)}%): {res.gesture}"
        elif not self.is_paused and draw_mode_on and clear_hint is None and res.gesture != "FIST":
            clear_hint = "BÚT VẼ · 1 ngón vẽ" if res.gesture == "ONE_FINGER" else "BÚT VẼ · Nhấc bút"
        self._update_status_badge(badge_status, res.gesture, custom_text=clear_hint)

        if self.desktop_hud_var.get():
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

        self.ar_hud.log_event(action_msg)

        try:
            is_window_visible = (not self.is_mini_mode) and (self.root.state() == "normal")
        except Exception:
            is_window_visible = not self.is_mini_mode

        if is_window_visible:
            self.last_frame_bgr = frame_bgr.copy()
            if self.ar_hud_var.get():
                # Chỉ vẽ khung xương sạch + chấm sáng + 4 góc ROI + vòng giữ lệnh (KHÔNG dây Bezier, KHÔNG panel phụ)
                self.ar_hud.draw(
                    frame_bgr=frame_bgr,
                    landmarks_px=landmarks_px,
                    features=features,
                    status=badge_status,
                    gesture="DRAW_SIGN" if (draw_mode_on and res.gesture == "ONE_FINGER") else res.gesture,
                    fps=fps,
                    clear_ratio=max(clear_ratio, hold_ratio),
                    brush_color_bgr=self.unified_ctrl.canvas_ctrl.brush_color,
                    draw_panel=False,
                )

            # Phóng đầy toàn màn hình giữ nguyên tỉ lệ
            target_w = max(320, self.video_label.winfo_width() or self.screen_w)
            target_h = max(240, self.video_label.winfo_height() or self.screen_h)
            full_bgr = _fit_cover(frame_bgr, target_w, target_h)
            self._draw_top_left_pill(full_bgr, badge_status, res.gesture, fps, latency_ms)

            display_rgb = cv2.cvtColor(full_bgr, cv2.COLOR_BGR2RGB)
            photo = ImageTk.PhotoImage(image=Image.fromarray(display_rgb))
            self._current_photo = photo
            self.video_label.configure(image=photo, text="")

            self._highlight_gesture_row(raw_gesture if not self.is_paused else None)
            self._update_telemetry_log(features, badge_status, res.gesture)
            self._set_action_msg(action_msg)

        if self.camera_running and not self._closing:
            delay_ms = max(12, 33 - int(latency_ms))
            self._after_id = self.root.after(delay_ms, self._update_frame)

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
