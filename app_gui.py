"""
app_gui.py — Giao diện Light Mode hiện đại (CustomTkinter) tích hợp Chế độ thống nhất
& Lớp phủ vẽ trực tiếp lên màn hình PowerPoint/Desktop (ScreenOverlay).
Phụ trách: Nguyễn Võ Mạnh Tiến.

Tính năng nổi bật:
  - Giao diện Light Mode (Daylight Studio): nền #F6F7F9, thẻ trắng #FFFFFF, 1 màu nhấn Cobalt #2563EB.
  - Không cần chuyển chế độ thủ công (UnifiedController: 1 cử chỉ = 1 lệnh, xử lý sạch nhánh PENDING).
  - Tối ưu hiển thị khung webcam bằng tk.Label + ImageTk.PhotoImage + hẹn giờ bù độ trễ (~28–30 FPS).
  - Bảng cử chỉ tự động highlight cử chỉ đang nhận diện; 4 chấm màu, Tẩy (toggle), Hoàn tác (Undo), Xóa nét, Lưu màn hình.
  - Mini Floating Bar luôn nổi trên PowerPoint với cờ Win32 WS_EX_NOACTIVATE (không cướp focus PowerPoint) + phím tắt toàn cục F9.
"""

import ctypes
import sys
import threading
import time
import tkinter as tk
from tkinter import messagebox

import cv2
import customtkinter as ctk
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

# Bắt buộc Light Mode toàn ứng dụng theo đặc tả DESIGN.md
ctk.set_appearance_mode("light")

# Cờ Win32 giúp Mini Floating Bar không cướp focus bàn phím của PowerPoint khi bấm đổi màu
GWL_EXSTYLE = -20
WS_EX_NOACTIVATE = 0x08000000
VK_F8 = 0x77
VK_F9 = 0x78

# Bảng màu Light Mode (Daylight Studio — Single Accent Cobalt)
PALETTE = {
    "bg": "#F6F7F9",
    "card": "#FFFFFF",
    "soft": "#F1F5F9",
    "soft_hover": "#E2E8F0",
    "border": "#E2E8F0",
    "border_strong": "#CBD5E1",
    "ink": "#18181B",
    "muted": "#64748B",
    "accent": "#2563EB",
    "accent_hover": "#1D4ED8",
    "accent_tint": "#EFF6FF",
    "accent_border": "#BFDBFE",
    "green": "#16A34A",
    "green_text": "#15803D",
    "green_tint": "#F0FDF4",
    "amber": "#D97706",
    "amber_text": "#B45309",
    "amber_tint": "#FFFBEB",
    "red": "#DC2626",
    "red_hover": "#B91C1C",
    "red_tint": "#FEF2F2",
}

PREPROCESS_OPTIONS = {
    "Mặc định (Ảnh gốc)": ("none", "none"),
    "Khử nhiễu mịn — Gaussian": ("gaussian", "none"),
    "Khử nhiễu hạt — Median": ("median", "none"),
    "Hỗ trợ thiếu sáng — Gamma": ("none", "gamma"),
    "Cân bằng ngược sáng — CLAHE": ("none", "clahe"),
    "Tối ưu thiếu sáng (Gaussian + CLAHE)": ("gaussian", "clahe"),
}

BRUSH_SWATCHES = [
    ("Do", "Đỏ", "#EF4444", "#DC2626"),
    ("Xanh duong", "Xanh dương", "#2563EB", "#1D4ED8"),
    ("Xanh la", "Xanh lá", "#16A34A", "#15803D"),
    ("Vang", "Vàng", "#EAB308", "#CA8A04"),
]

# Danh sách 8 dòng hiển thị ở Bảng cử chỉ thống nhất (khớp nhóm highlight)
GESTURE_ROWS = [
    ("FIST", "Nắm tay", "Khóa lệnh ngay"),
    ("ONE_FINGER", "1 ngón trỏ", "Di chuyển chuột"),
    ("PINCH", "Chụm cái + trỏ", "Click / Kéo thả"),
    ("TWO_FINGERS", "2 ngón (trỏ + giữa)", "Cuộn lên / xuống"),
    ("SLIDE", "3 ngón / 4 ngón", "Slide kế / trước"),
    ("VOLUME", "Ngón cái lên / xuống", "Tăng / Giảm loa"),
    ("DRAW_SIGN", "Trỏ + Út (nháy) / F8", "Bật/Tắt vẽ (1 ngón)"),
    ("OPEN_PALM", "Xòe 5 ngón (0.8s)", "Xóa toàn bộ nét"),
]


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
    """Ứng dụng desktop CustomTkinter (Light Mode) điều khiển máy tính bằng cử chỉ bàn tay."""

    def __init__(self, root: ctk.CTk):
        self.root = root
        self.root.title("Nhóm 12 — Hệ thống Điều khiển Máy tính bằng Cử chỉ Bàn tay")
        self.root.configure(fg_color=PALETTE["bg"])
        self.root.resizable(True, True)

        # Lớp phủ vẽ toàn màn hình trong suốt (xuyên chuột) & các module xử lý lõi
        self.overlay = ScreenOverlay(self.root)
        self.tracker = HandTracker()
        self.stabilizer = GestureStabilizer(hold_sec=config.HOLD_DURATION_SEC)
        self.unified_ctrl = UnifiedController(overlay=self.overlay)
        self.ar_hud = ARHudOverlay()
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

        # Cache trạng thái UI để tránh gọi .configure() thừa trên mỗi khung hình
        self._last_highlight_key: str | None = None
        self._last_badge_key: tuple | None = None
        self._current_badge_args: tuple[str, str, str | None] = ("OFF", "Camera tắt", None)

        # Trạng thái thu thập mẫu ML trực tiếp từ webcam
        self._ml_capture_label: str | None = None
        self._ml_capture_remaining: int = 0
        self._ml_win: ctk.CTkToplevel | None = None
        self._ml_status_lbl: ctk.CTkLabel | None = None

        # Biến giao diện & tham chiếu widget
        self.prep_var = tk.StringVar(value="Mặc định (Ảnh gốc)")
        self.profile_var = tk.StringVar(value="Tự do")
        self.classifier_var = tk.StringVar(value="Luật hình học")
        self.ar_hud_var = tk.BooleanVar(value=True)
        self.desktop_hud_var = tk.BooleanVar(value=True)
        self.selected_brush = "Do"
        self._last_brush_color = "Do"
        self.swatch_buttons: dict[str, ctk.CTkButton] = {}
        self.mini_swatch_buttons: dict[str, ctk.CTkButton] = {}
        self.gesture_row_widgets: dict[str, tuple[ctk.CTkFrame, ctk.CTkLabel, ctk.CTkLabel]] = {}

        # Cửa sổ thanh nổi Mini Floating Bar (khởi tạo khi bấm Thu gọn)
        self.mini_win: tk.Toplevel | None = None
        self.mini_btn_draw: ctk.CTkButton | None = None
        self.mini_btn_laser: ctk.CTkButton | None = None
        self.mini_btn_eraser: ctk.CTkButton | None = None
        self._drag_offset = (0, 0)

        self._build_ui()
        self._select_brush("Do")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        # Bắt đầu theo dõi phím tắt khẩn cấp toàn cục F9 (hoạt động cả khi PowerPoint Full-Screen)
        if sys.platform == "win32":
            self._poll_global_hotkey()

    # ------------------------------------------------------------------
    # XÂY DỰNG GIAO DIỆN CHÍNH (FULL LIGHT MODE — GỌN CHO 125% & 150% DPI)
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        # 1) Thanh tiêu đề trên cùng
        top_bar = ctk.CTkFrame(
            self.root,
            fg_color=PALETTE["card"],
            corner_radius=0,
            border_width=1,
            border_color=PALETTE["border"],
        )
        top_bar.pack(fill="x", side="top")

        top_inner = ctk.CTkFrame(top_bar, fg_color="transparent")
        top_inner.pack(fill="x", padx=12, pady=6)

        title_left = ctk.CTkFrame(top_inner, fg_color="transparent")
        title_left.pack(side="left")

        ctk.CTkFrame(
            title_left, width=10, height=10, corner_radius=5, fg_color=PALETTE["accent"]
        ).pack(side="left", padx=(0, 8))

        ctk.CTkLabel(
            title_left,
            text="Nhóm 12 — Điều khiển Máy tính bằng Cử chỉ Bàn tay",
            font=("Segoe UI", 13, "bold"),
            text_color=PALETTE["ink"],
        ).pack(side="left")

        ctk.CTkLabel(
            title_left,
            text="Chế độ thống nhất",
            font=("Segoe UI", 11, "bold"),
            text_color=PALETTE["accent_hover"],
            fg_color=PALETTE["accent_tint"],
            corner_radius=999,
            padx=9,
            pady=2,
        ).pack(side="left", padx=(8, 0))

        self.btn_mini = ctk.CTkButton(
            top_inner,
            text="Thu gọn trình chiếu",
            width=138,
            height=28,
            corner_radius=8,
            font=("Segoe UI", 11, "bold"),
            fg_color=PALETTE["soft"],
            hover_color=PALETTE["soft_hover"],
            text_color=PALETTE["ink"],
            border_width=1,
            border_color=PALETTE["border_strong"],
            command=self._enter_mini_mode,
        )
        self.btn_mini.pack(side="right")

        self.hud_switch = ctk.CTkSwitch(
            top_inner,
            text="AR HUD",
            variable=self.ar_hud_var,
            onvalue=True,
            offvalue=False,
            font=("Segoe UI", 11, "bold"),
            text_color=PALETTE["ink"],
            progress_color=PALETTE["accent"],
            button_color="#FFFFFF",
            button_hover_color=PALETTE["soft"],
            fg_color=PALETTE["border_strong"],
            width=36,
            switch_width=34,
            switch_height=18,
            command=lambda: self._set_action_msg(
                "Đã bật hiệu ứng AR HUD & dây Bezier" if self.ar_hud_var.get() else "Đã tắt AR HUD (khung xương cơ bản)"
            ),
        )
        self.hud_switch.pack(side="right", padx=(0, 12))

        self.desktop_hud_switch = ctk.CTkSwitch(
            top_inner,
            text="HUD màn hình",
            variable=self.desktop_hud_var,
            onvalue=True,
            offvalue=False,
            font=("Segoe UI", 11, "bold"),
            text_color=PALETTE["ink"],
            progress_color=PALETTE["accent"],
            button_color="#FFFFFF",
            button_hover_color=PALETTE["soft"],
            fg_color=PALETTE["border_strong"],
            width=36,
            switch_width=34,
            switch_height=18,
            command=self._on_toggle_desktop_hud,
        )
        self.desktop_hud_switch.pack(side="right", padx=(0, 12))

        # 2) Khung nội dung chính 2 cột
        body = ctk.CTkFrame(self.root, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=10, pady=8)

        # --- CỘT TRÁI: Card Webcam 640x480 ---
        cam_card = ctk.CTkFrame(
            body,
            fg_color=PALETTE["card"],
            corner_radius=12,
            border_width=1,
            border_color=PALETTE["border"],
        )
        cam_card.grid(row=0, column=0, padx=(0, 10), sticky="n")

        cam_head = ctk.CTkFrame(cam_card, fg_color="transparent")
        cam_head.pack(fill="x", padx=10, pady=(8, 6))

        cam_head_left = ctk.CTkFrame(cam_head, fg_color="transparent")
        cam_head_left.pack(side="left")

        self.status_dot = ctk.CTkFrame(
            cam_head_left, width=10, height=10, corner_radius=5, fg_color=PALETTE["muted"]
        )
        self.status_dot.pack(side="left", padx=(0, 7))

        ctk.CTkLabel(
            cam_head_left,
            text="Khung hình Webcam",
            font=("Segoe UI", 12, "bold"),
            text_color=PALETTE["ink"],
        ).pack(side="left")

        ctk.CTkLabel(
            cam_head_left,
            text="640×480",
            font=("Consolas", 11),
            text_color=PALETTE["muted"],
        ).pack(side="left", padx=(6, 0))

        cam_head_right = ctk.CTkFrame(cam_head, fg_color="transparent")
        cam_head_right.pack(side="right")

        self.badge_state = ctk.CTkLabel(
            cam_head_right,
            text="OFF · Camera tắt",
            font=("Segoe UI", 11, "bold"),
            text_color=PALETTE["muted"],
            fg_color=PALETTE["soft"],
            corner_radius=999,
            padx=10,
            pady=2,
        )
        self.badge_state.pack(side="left", padx=(0, 6))

        self.fps_label = ctk.CTkLabel(
            cam_head_right,
            text="0.0 FPS · 0.0 ms",
            font=("Consolas", 11),
            text_color=PALETTE["ink"],
            fg_color=PALETTE["soft"],
            corner_radius=6,
            padx=8,
            pady=2,
        )
        self.fps_label.pack(side="left")

        # Khung video 640x480 dùng tk.Label + ImageTk.PhotoImage (nhanh gấp ~4x CTkImage ở 125-150% DPI)
        video_wrap = ctk.CTkFrame(
            cam_card,
            width=config.FRAME_WIDTH + 4,
            height=config.FRAME_HEIGHT + 4,
            fg_color=PALETTE["soft"],
            corner_radius=10,
            border_width=1,
            border_color=PALETTE["border_strong"],
        )
        video_wrap.pack(padx=10, pady=(0, 10))
        video_wrap.pack_propagate(False)

        self.video_label = tk.Label(
            video_wrap,
            text="Camera đang tắt\nNhấn 'Bật Camera' ở bảng bên phải để khởi chạy",
            bg=PALETTE["soft"],
            fg=PALETTE["muted"],
            font=("Segoe UI", 10),
            justify="center",
            bd=0,
            highlightthickness=0,
        )
        self.video_label.pack(expand=True, fill="both", padx=2, pady=2)

        # --- CỘT PHẢI: 4 Card điều khiển gọn gàng ---
        ctrl_col = ctk.CTkFrame(body, fg_color="transparent", width=310)
        ctrl_col.grid(row=0, column=1, sticky="ns")
        ctrl_col.grid_propagate(False)

        # Card 1: Điều khiển hệ thống
        op_card = self._make_card(ctrl_col, "1. Điều khiển hệ thống", bottom_pad=6)
        op_row = ctk.CTkFrame(op_card, fg_color="transparent")
        op_row.pack(fill="x", padx=9, pady=(0, 8))
        op_row.grid_columnconfigure((0, 1), weight=1)

        self.btn_cam = ctk.CTkButton(
            op_row,
            text="Bật Camera",
            height=32,
            corner_radius=8,
            font=("Segoe UI", 12, "bold"),
            fg_color=PALETTE["accent"],
            hover_color=PALETTE["accent_hover"],
            text_color="#FFFFFF",
            command=self._toggle_camera,
        )
        self.btn_cam.grid(row=0, column=0, sticky="ew", padx=(0, 4))

        self.btn_pause = ctk.CTkButton(
            op_row,
            text="Tạm dừng (F9)",
            height=32,
            corner_radius=8,
            font=("Segoe UI", 12, "bold"),
            fg_color=PALETTE["soft"],
            hover_color=PALETTE["soft_hover"],
            text_color=PALETTE["ink"],
            border_width=1,
            border_color=PALETTE["border_strong"],
            command=self._toggle_pause,
        )
        self.btn_pause.grid(row=0, column=1, sticky="ew", padx=(4, 0))

        # Thanh chỉnh nhanh thời gian giữ lệnh rời rạc (0.4s – 2.0s) chống kích hoạt nhầm
        hold_head = ctk.CTkFrame(op_card, fg_color="transparent")
        hold_head.pack(fill="x", padx=9)
        ctk.CTkLabel(
            hold_head, text="Thời gian giữ lệnh", font=("Segoe UI", 11), text_color=PALETTE["muted"]
        ).pack(side="left")
        self.hold_label = ctk.CTkLabel(
            hold_head, text=f"{config.HOLD_DURATION_SEC:.1f} s", font=("Consolas", 11, "bold"), text_color=PALETTE["ink"]
        )
        self.hold_label.pack(side="right")

        self.hold_slider = ctk.CTkSlider(
            op_card,
            from_=0.4,
            to=2.0,
            number_of_steps=16,
            height=14,
            progress_color=PALETTE["accent"],
            button_color=PALETTE["accent"],
            button_hover_color=PALETTE["accent_hover"],
            fg_color=PALETTE["border_strong"],
            command=self._on_hold_duration_change,
        )
        self.hold_slider.set(config.HOLD_DURATION_SEC)
        self.hold_slider.pack(fill="x", padx=9, pady=(2, 6))

        # Chọn Profile ngữ cảnh (Tự do vs Thuyết trình) & Bộ nhận diện (Luật vs ML)
        prof_row = ctk.CTkFrame(op_card, fg_color="transparent")
        prof_row.pack(fill="x", padx=9, pady=(0, 6))
        ctk.CTkLabel(
            prof_row, text="Profile:", font=("Segoe UI", 11), text_color=PALETTE["muted"]
        ).pack(side="left", padx=(0, 6))
        self.profile_seg = ctk.CTkSegmentedButton(
            prof_row,
            values=["Tự do", "Thuyết trình"],
            variable=self.profile_var,
            height=26,
            font=("Segoe UI", 11, "bold"),
            selected_color=PALETTE["accent"],
            selected_hover_color=PALETTE["accent_hover"],
            unselected_color=PALETTE["soft"],
            unselected_hover_color=PALETTE["soft_hover"],
            text_color="#FFFFFF",
            command=self._on_profile_change,
        )
        self.profile_seg.pack(side="right", fill="x", expand=True)

        ml_row = ctk.CTkFrame(op_card, fg_color="transparent")
        ml_row.pack(fill="x", padx=9, pady=(0, 8))
        self.clf_menu = ctk.CTkOptionMenu(
            ml_row,
            variable=self.classifier_var,
            values=["Luật hình học", "Học máy (ML)"],
            height=26,
            width=142,
            corner_radius=8,
            font=("Segoe UI", 11),
            dropdown_font=("Segoe UI", 11),
            fg_color="#F8FAFC",
            button_color=PALETTE["soft_hover"],
            button_hover_color=PALETTE["border_strong"],
            text_color=PALETTE["ink"],
            dropdown_fg_color=PALETTE["card"],
            dropdown_text_color=PALETTE["ink"],
            command=self._on_classifier_change,
        )
        self.clf_menu.pack(side="left", fill="x", expand=True, padx=(0, 4))
        ctk.CTkButton(
            ml_row,
            text="Train ML",
            width=76,
            height=26,
            corner_radius=8,
            font=("Segoe UI", 11, "bold"),
            fg_color=PALETTE["soft"],
            hover_color=PALETTE["soft_hover"],
            text_color=PALETTE["ink"],
            border_width=1,
            border_color=PALETTE["border_strong"],
            command=self._open_ml_trainer,
        ).pack(side="right")

        # Card 2: Cải thiện hình ảnh Camera (ứng dụng tiền xử lý Chương 2)
        prep_card = self._make_card(ctrl_col, "2. Cải thiện hình ảnh Camera", bottom_pad=6)
        self.prep_menu = ctk.CTkOptionMenu(
            prep_card,
            variable=self.prep_var,
            values=list(PREPROCESS_OPTIONS.keys()),
            height=30,
            corner_radius=8,
            font=("Segoe UI", 11),
            dropdown_font=("Segoe UI", 11),
            fg_color="#F8FAFC",
            button_color=PALETTE["soft_hover"],
            button_hover_color=PALETTE["border_strong"],
            text_color=PALETTE["ink"],
            dropdown_fg_color=PALETTE["card"],
            dropdown_text_color=PALETTE["ink"],
            dropdown_hover_color=PALETTE["accent_tint"],
            command=lambda val: self._set_action_msg(f"Chế độ ảnh camera: {val}"),
        )
        self.prep_menu.pack(fill="x", padx=9, pady=(0, 8))

        # Card 3: Bút vẽ lên màn hình
        brush_card = ctk.CTkFrame(
            ctrl_col,
            fg_color=PALETTE["card"],
            corner_radius=12,
            border_width=1,
            border_color=PALETTE["border"],
        )
        brush_card.pack(fill="x", pady=(0, 6))

        brush_head = ctk.CTkFrame(brush_card, fg_color="transparent")
        brush_head.pack(fill="x", padx=9, pady=(6, 4))
        ctk.CTkLabel(
            brush_head, text="3. Bút vẽ lên màn hình", font=("Segoe UI", 12, "bold"), text_color=PALETTE["ink"]
        ).pack(side="left")
        self.btn_draw_mode = ctk.CTkButton(
            brush_head,
            text="Bật bút vẽ (F8)",
            width=112,
            height=24,
            corner_radius=999,
            font=("Segoe UI", 11, "bold"),
            fg_color=PALETTE["soft"],
            hover_color=PALETTE["soft_hover"],
            text_color=PALETTE["ink"],
            border_width=1,
            border_color=PALETTE["border_strong"],
            command=self._toggle_draw_mode,
        )
        self.btn_draw_mode.pack(side="right")

        self.brush_label = ctk.CTkLabel(
            brush_card, text="Màu: Đỏ · 1 ngón vẽ | 2 ngón nhấc bút", font=("Segoe UI", 10), text_color=PALETTE["muted"]
        )
        self.brush_label.pack(anchor="w", padx=9, pady=(0, 4))

        swatch_row = ctk.CTkFrame(brush_card, fg_color="transparent")
        swatch_row.pack(fill="x", padx=9, pady=(0, 6))

        for cname, _label_vn, hex_col, hover_col in BRUSH_SWATCHES:
            btn = ctk.CTkButton(
                swatch_row,
                text="",
                width=26,
                height=26,
                corner_radius=13,
                fg_color=hex_col,
                hover_color=hover_col,
                border_width=0,
                border_color=PALETTE["ink"],
                command=lambda n=cname: self._select_brush(n),
            )
            btn.pack(side="left", padx=(0, 8))
            self.swatch_buttons[cname] = btn

        self.btn_laser = ctk.CTkButton(
            swatch_row,
            text="Laser",
            width=54,
            height=26,
            corner_radius=8,
            font=("Segoe UI", 11, "bold"),
            fg_color=PALETTE["soft"],
            hover_color=PALETTE["red_tint"],
            text_color=PALETTE["red"],
            border_width=1,
            border_color=PALETTE["border_strong"],
            command=lambda: self._select_brush("Laser"),
        )
        self.btn_laser.pack(side="left", padx=(0, 6))
        self.swatch_buttons["Laser"] = self.btn_laser

        self.btn_eraser = ctk.CTkButton(
            swatch_row,
            text="Tẩy",
            width=64,
            height=26,
            corner_radius=8,
            font=("Segoe UI", 11, "bold"),
            fg_color=PALETTE["soft"],
            hover_color=PALETTE["soft_hover"],
            text_color=PALETTE["ink"],
            border_width=1,
            border_color=PALETTE["border_strong"],
            command=self._toggle_eraser,
        )
        self.btn_eraser.pack(side="right")
        self.swatch_buttons["Tay"] = self.btn_eraser

        # Thanh kéo chỉnh độ dày nét bút (2–14 px)
        slider_head = ctk.CTkFrame(brush_card, fg_color="transparent")
        slider_head.pack(fill="x", padx=9)
        ctk.CTkLabel(
            slider_head, text="Độ dày nét bút", font=("Segoe UI", 11), text_color=PALETTE["muted"]
        ).pack(side="left")
        self.size_label = ctk.CTkLabel(
            slider_head, text="5 px", font=("Consolas", 11, "bold"), text_color=PALETTE["ink"]
        )
        self.size_label.pack(side="right")

        self.size_slider = ctk.CTkSlider(
            brush_card,
            from_=2,
            to=14,
            number_of_steps=12,
            height=14,
            progress_color=PALETTE["accent"],
            button_color=PALETTE["accent"],
            button_hover_color=PALETTE["accent_hover"],
            fg_color=PALETTE["border_strong"],
            command=self._on_thickness_change,
        )
        self.size_slider.set(self.unified_ctrl.canvas_ctrl.brush_thickness)
        self.size_slider.pack(fill="x", padx=9, pady=(2, 6))

        tool_row = ctk.CTkFrame(brush_card, fg_color="transparent")
        tool_row.pack(fill="x", padx=9, pady=(0, 8))
        tool_row.grid_columnconfigure((0, 1, 2), weight=1)

        ctk.CTkButton(
            tool_row,
            text="Hoàn tác",
            height=28,
            corner_radius=8,
            font=("Segoe UI", 11),
            fg_color="#F8FAFC",
            hover_color=PALETTE["soft_hover"],
            text_color=PALETTE["ink"],
            border_width=1,
            border_color=PALETTE["border_strong"],
            command=self._undo_stroke,
        ).grid(row=0, column=0, sticky="ew", padx=(0, 3))

        ctk.CTkButton(
            tool_row,
            text="Xóa nét",
            height=28,
            corner_radius=8,
            font=("Segoe UI", 11),
            fg_color="#F8FAFC",
            hover_color=PALETTE["soft_hover"],
            text_color=PALETTE["ink"],
            border_width=1,
            border_color=PALETTE["border_strong"],
            command=self._clear_strokes,
        ).grid(row=0, column=1, sticky="ew", padx=3)

        ctk.CTkButton(
            tool_row,
            text="Lưu ảnh",
            height=28,
            corner_radius=8,
            font=("Segoe UI", 11, "bold"),
            fg_color=PALETTE["accent_tint"],
            hover_color="#DBEAFE",
            text_color=PALETTE["accent_hover"],
            border_width=1,
            border_color=PALETTE["accent_border"],
            command=self._save_screen,
        ).grid(row=0, column=2, sticky="ew", padx=(3, 0))

        # Card 4: Bảng cử chỉ thống nhất (tự highlight live)
        hint_card = self._make_card(ctrl_col, "4. Bảng cử chỉ thống nhất", bottom_pad=0)
        list_wrap = ctk.CTkFrame(hint_card, fg_color="transparent")
        list_wrap.pack(fill="x", padx=7, pady=(0, 6))

        for key, left_txt, right_txt in GESTURE_ROWS:
            row_fr = ctk.CTkFrame(list_wrap, fg_color="transparent", corner_radius=6, height=20)
            row_fr.pack(fill="x", pady=1)
            lbl_l = ctk.CTkLabel(
                row_fr, text=left_txt, font=("Segoe UI", 11, "bold"), text_color=PALETTE["ink"]
            )
            lbl_l.pack(side="left", padx=(6, 0), pady=0)
            lbl_r = ctk.CTkLabel(
                row_fr, text=right_txt, font=("Segoe UI", 11), text_color=PALETTE["muted"]
            )
            lbl_r.pack(side="right", padx=(0, 6), pady=0)
            self.gesture_row_widgets[key] = (row_fr, lbl_l, lbl_r)

        # 3) Thanh trạng thái đáy cửa sổ
        bottom_bar = ctk.CTkFrame(
            self.root,
            fg_color=PALETTE["card"],
            corner_radius=0,
            border_width=1,
            border_color=PALETTE["border"],
        )
        bottom_bar.pack(fill="x", side="bottom")

        bot_inner = ctk.CTkFrame(bottom_bar, fg_color="transparent")
        bot_inner.pack(fill="x", padx=12, pady=5)

        ctk.CTkLabel(
            bot_inner, text="Hành động:", font=("Segoe UI", 11, "bold"), text_color=PALETTE["ink"]
        ).pack(side="left", padx=(0, 6))

        self.action_label = ctk.CTkLabel(
            bot_inner,
            text="Chưa bật camera | Nhấn 'Bật Camera' để bắt đầu",
            font=("Segoe UI", 11),
            text_color=PALETTE["muted"],
        )
        self.action_label.pack(side="left")

        ctk.CTkLabel(
            bot_inner,
            text="F8: Bật/Tắt bút vẽ · F9: Tạm dừng nhanh",
            font=("Consolas", 10),
            text_color=PALETTE["muted"],
        ).pack(side="right")

    def _make_card(self, parent, title: str, bottom_pad: int = 6) -> ctk.CTkFrame:
        card = ctk.CTkFrame(
            parent,
            fg_color=PALETTE["card"],
            corner_radius=12,
            border_width=1,
            border_color=PALETTE["border"],
        )
        card.pack(fill="x", pady=(0, bottom_pad))
        ctk.CTkLabel(
            card, text=title, font=("Segoe UI", 12, "bold"), text_color=PALETTE["ink"]
        ).pack(anchor="w", padx=9, pady=(6, 4))
        return card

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
        """Gắn cờ Win32 WS_EX_NOACTIVATE để bấm nút trên Mini Bar không làm PowerPoint mất focus."""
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
        win.configure(bg=PALETTE["border_strong"])
        # Chống Zombie Window: nếu bấm Alt+F4 khi thanh Mini mở thì quay về cửa sổ chính
        win.protocol("WM_DELETE_WINDOW", self._exit_mini_mode)

        bar = ctk.CTkFrame(
            win,
            fg_color=PALETTE["card"],
            corner_radius=12,
            border_width=1,
            border_color=PALETTE["border_strong"],
        )
        bar.pack(fill="both", expand=True, padx=1, pady=1)

        inner = ctk.CTkFrame(bar, fg_color="transparent")
        inner.pack(fill="x", padx=10, pady=6)

        # Cho phép kéo thả thanh Mini Bar bằng chuột ở vùng nền trống
        for widget in (bar, inner):
            widget.bind("<ButtonPress-1>", self._start_drag_mini)
            widget.bind("<B1-Motion>", self._do_drag_mini)

        self.mini_badge = ctk.CTkLabel(
            inner,
            text="OFF · Camera tắt",
            font=("Segoe UI", 11, "bold"),
            text_color=PALETTE["muted"],
            fg_color=PALETTE["soft"],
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
            fg_color=PALETTE["soft"],
            hover_color=PALETTE["soft_hover"],
            text_color=PALETTE["ink"],
            border_width=1,
            border_color=PALETTE["border_strong"],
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
            fg_color=PALETTE["soft"],
            hover_color=PALETTE["red_tint"],
            text_color=PALETTE["red"],
            border_width=1,
            border_color=PALETTE["border_strong"],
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
            fg_color=PALETTE["soft"],
            hover_color=PALETTE["soft_hover"],
            text_color=PALETTE["ink"],
            border_width=1,
            border_color=PALETTE["border_strong"],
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
            fg_color=PALETTE["soft"],
            hover_color=PALETTE["soft_hover"],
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
            fg_color=PALETTE["soft"],
            hover_color=PALETTE["soft_hover"],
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
            fg_color=PALETTE["soft"],
            hover_color=PALETTE["soft_hover"],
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

        # Đồng bộ ngay trạng thái badge hiện tại lên Mini Bar (tránh lệch PAUSED vs OFF)
        self._last_badge_key = None
        st, gs, custom = self._current_badge_args
        self._update_status_badge(st, gs, custom_text=custom)

        # Canh giữa mép trên màn hình để không che slide PowerPoint & gắn WS_EX_NOACTIVATE
        win.update_idletasks()
        self._apply_noactivate(win)
        bar_w = win.winfo_reqwidth()
        screen_w = self.root.winfo_screenwidth()
        pos_x = max(20, (screen_w - bar_w) // 2)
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

    # ------------------------------------------------------------------
    # TƯƠNG TÁC NGƯỜI DÙNG & CẬP NHẬT TRẠNG THÁI
    # ------------------------------------------------------------------
    def _set_action_msg(self, msg: str) -> None:
        self.action_label.configure(text=msg)

    def _sync_swatch_visuals(self) -> None:
        is_erasing = self.selected_brush == "Tay"
        is_laser = self.selected_brush == "Laser"
        for cname, btn in self.swatch_buttons.items():
            if cname == "Tay":
                if is_erasing:
                    btn.configure(
                        text="Đang tẩy",
                        border_width=2,
                        border_color=PALETTE["ink"],
                        fg_color=PALETTE["amber_tint"],
                        text_color=PALETTE["amber_text"],
                    )
                else:
                    btn.configure(
                        text="Tẩy",
                        border_width=1,
                        border_color=PALETTE["border_strong"],
                        fg_color=PALETTE["soft"],
                        text_color=PALETTE["ink"],
                    )
            elif cname == "Laser":
                btn.configure(
                    border_width=2 if is_laser else 1,
                    border_color=PALETTE["red"] if is_laser else PALETTE["border_strong"],
                    fg_color=PALETTE["red_tint"] if is_laser else PALETTE["soft"],
                )
            else:
                btn.configure(border_width=3 if self.selected_brush == cname else 0)

        for cname, btn in self.mini_swatch_buttons.items():
            btn.configure(border_width=2 if self.selected_brush == cname else 0)

        if self.mini_btn_laser is not None and self.mini_win is not None and self.mini_win.winfo_exists():
            self.mini_btn_laser.configure(
                border_width=2 if is_laser else 1,
                border_color=PALETTE["red"] if is_laser else PALETTE["border_strong"],
                fg_color=PALETTE["red_tint"] if is_laser else PALETTE["soft"],
            )

        if self.mini_btn_eraser is not None and self.mini_win is not None and self.mini_win.winfo_exists():
            if is_erasing:
                self.mini_btn_eraser.configure(
                    text="Đang tẩy",
                    border_width=2,
                    border_color=PALETTE["ink"],
                    fg_color=PALETTE["amber_tint"],
                    text_color=PALETTE["amber_text"],
                )
            else:
                self.mini_btn_eraser.configure(
                    text="Tẩy",
                    border_width=1,
                    border_color=PALETTE["border_strong"],
                    fg_color=PALETTE["soft"],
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
        self._set_action_msg(f"Đã chọn bút vẽ: {label_map.get(name, name)}")

    def _on_profile_change(self, val: str) -> None:
        prof = "present" if val == "Thuyết trình" else "free"
        self.unified_ctrl.set_profile(prof)
        msg = "Profile Thuyết trình: đã khóa chuột, chỉ giữ Slide & Vẽ/Laser" if prof == "present" else "Profile Tự do: mở toàn bộ chức năng"
        self._set_action_msg(msg)

    def _on_classifier_change(self, val: str) -> None:
        if val == "Học máy (ML)" and not self.ml_clf.is_ready():
            messagebox.showinfo(
                "Chưa có mô hình Học máy",
                "Chưa tìm thấy file mô hình đã huấn luyện.\n"
                "Hãy bấm nút 'Train ML' để ghi mẫu tay thật và huấn luyện RandomForest / MLP trước,\n"
                "hoặc hệ thống sẽ tạm dùng Luật hình học.",
            )
            self.classifier_var.set("Luật hình học")
            return
        self.stabilizer.reset_counter()
        self._set_action_msg(f"Đã chuyển bộ nhận diện sang: {val}")

    def _open_ml_trainer(self) -> None:
        """Mở cửa sổ thu thập mẫu 21 điểm mốc (42 chiều) & huấn luyện RandomForest / MLP."""
        if self._ml_win is not None and self._ml_win.winfo_exists():
            self._ml_win.focus()
            return

        win = ctk.CTkToplevel(self.root)
        win.title("Thu thập mẫu & Huấn luyện Học máy (Chương 7)")
        win.geometry("420x340")
        win.configure(fg_color=PALETTE["bg"])
        win.attributes("-topmost", True)
        self._ml_win = win

        card = ctk.CTkFrame(
            win, fg_color=PALETTE["card"], corner_radius=12, border_width=1, border_color=PALETTE["border"]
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
            fg_color=PALETTE["soft"], button_color=PALETTE["soft_hover"], text_color=PALETTE["ink"],
            dropdown_fg_color=PALETTE["card"], dropdown_text_color=PALETTE["ink"],
        ).pack(side="right")

        row2 = ctk.CTkFrame(card, fg_color="transparent")
        row2.pack(fill="x", padx=12, pady=4)
        ctk.CTkLabel(row2, text="Thuật toán:", font=("Segoe UI", 11), text_color=PALETTE["muted"]).pack(side="left")
        ctk.CTkOptionMenu(
            row2, variable=model_var, values=["RandomForest (nhanh, ổn định)", "MLP Neural Net (góc nghiêng)"],
            width=210, height=28, fg_color=PALETTE["soft"], button_color=PALETTE["soft_hover"],
            text_color=PALETTE["ink"], dropdown_fg_color=PALETTE["card"], dropdown_text_color=PALETTE["ink"],
        ).pack(side="right")

        self._ml_status_lbl = ctk.CTkLabel(
            card,
            text=self._format_ml_summary(),
            font=("Consolas", 11),
            text_color=PALETTE["ink"],
            fg_color=PALETTE["soft"],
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
                messagebox.showwarning("Chưa bật camera", "Hãy bấm 'Bật Camera' trước khi ghi mẫu tay.")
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
            font=("Segoe UI", 12, "bold"), fg_color=PALETTE["green"], hover_color="#15803D",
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
                hover_color="#FEF3C7",
                text_color=PALETTE["amber_text"],
                border_color="#FCD34D",
            )
        else:
            self.btn_draw_mode.configure(
                text="Bật bút vẽ (F8)",
                fg_color=PALETTE["soft"],
                hover_color=PALETTE["soft_hover"],
                text_color=PALETTE["ink"],
                border_color=PALETTE["border_strong"],
            )
        if self.mini_btn_draw is not None and self.mini_win is not None and self.mini_win.winfo_exists():
            if is_draw:
                self.mini_btn_draw.configure(
                    text="Đang vẽ",
                    fg_color=PALETTE["amber_tint"],
                    text_color=PALETTE["amber_text"],
                    border_color="#FCD34D",
                )
            else:
                self.mini_btn_draw.configure(
                    text="Bút vẽ",
                    fg_color=PALETTE["soft"],
                    text_color=PALETTE["ink"],
                    border_color=PALETTE["border_strong"],
                )

    def _toggle_draw_mode(self) -> None:
        enabled = self.unified_ctrl.toggle_draw_mode()
        self._sync_draw_mode_visuals()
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
        self._set_action_msg("Đã xóa toàn bộ nét vẽ trên màn hình")

    def _save_screen(self) -> None:
        out = self.unified_ctrl.canvas_ctrl.save_image(self.last_frame_bgr)
        self._set_action_msg(f"Đã lưu ảnh màn hình: {out}")

    def _sync_pause_visuals(self) -> None:
        if self.is_paused:
            self.btn_pause.configure(
                text="Tiếp tục (F9)",
                fg_color=PALETTE["amber_tint"],
                hover_color="#FEF3C7",
                text_color=PALETTE["amber_text"],
                border_color="#FCD34D",
            )
            if self.mini_win is not None and self.mini_win.winfo_exists():
                self.mini_btn_pause.configure(
                    text="Tiếp tục",
                    fg_color=PALETTE["amber_tint"],
                    text_color=PALETTE["amber_text"],
                )
        else:
            self.btn_pause.configure(
                text="Tạm dừng (F9)",
                fg_color=PALETTE["soft"],
                hover_color=PALETTE["soft_hover"],
                text_color=PALETTE["ink"],
                border_color=PALETTE["border_strong"],
            )
            if self.mini_win is not None and self.mini_win.winfo_exists():
                self.mini_btn_pause.configure(
                    text="Tạm dừng",
                    fg_color=PALETTE["soft"],
                    text_color=PALETTE["ink"],
                )

    def _on_toggle_desktop_hud(self) -> None:
        show = bool(self.desktop_hud_var.get()) and self.camera_running
        self.overlay.set_hud_visible(show)
        self._set_action_msg(
            "Đã bật thẻ HUD nổi ngoài màn hình" if self.desktop_hud_var.get() else "Đã tắt thẻ HUD nổi ngoài màn hình"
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
            self._set_action_msg("Đang tạm dừng toàn bộ lệnh điều khiển (F9 để mở lại)")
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
        """Mở webcam trên luồng nền (daemon thread) + fallback DSHOW/MSMF để không bao giờ treo giao diện."""
        if self.camera_opening or self.camera_running:
            return
        self.camera_opening = True
        self.btn_cam.configure(text="Đang mở...", state="disabled")
        self._set_action_msg("Đang kết nối webcam (nếu Zalo/Zoom đang gọi video hãy tắt camera bên đó)...")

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
                # Thử đọc tối đa 5 khung để chờ driver webcam ổn định sau khi release()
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
            # Trên Windows chỉ thử CAP_DSHOW rồi fallback CAP_MSMF (bỏ None trùng lặp để báo lỗi bận nhanh hơn)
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
                text="Bật Camera",
                state="normal",
                fg_color=PALETTE["accent"],
                hover_color=PALETTE["accent_hover"],
            )
            self._clear_video_image(
                "Không thể mở webcam\n"
                "Camera có thể đang được ứng dụng khác (Zalo, Zoom, Meet...) sử dụng.\n"
                "Hãy tắt camera ở ứng dụng kia rồi bấm 'Bật Camera' lại."
            )
            self._update_status_badge("OFF", "Camera bận")
            self._set_action_msg("Không mở được webcam — đang bận bởi ứng dụng khác (Zalo/Zoom...)")
            return

        self.cam_reader = LatestFrameCamera(cap)
        self._last_frame_seq = 0
        self.camera_running = True
        self._pending_count = 0
        self._was_pinching = False
        self.prev_time = time.perf_counter()
        self.btn_cam.configure(
            text="Tắt Camera",
            state="normal",
            fg_color=PALETTE["red"],
            hover_color=PALETTE["red_hover"],
        )
        self.overlay.set_hud_visible(bool(self.desktop_hud_var.get()))
        self._update_frame()

    def _clear_video_image(self, text: str) -> None:
        """Xóa hẳn ảnh cũ trên tk.Label hiển thị webcam."""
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
            text="Bật Camera",
            state="normal",
            fg_color=PALETTE["accent"],
            hover_color=PALETTE["accent_hover"],
        )
        self._clear_video_image(
            reason or "Camera đã tắt\nNhấn 'Bật Camera' ở bảng bên phải để khởi chạy"
        )
        self._update_status_badge("OFF", "Camera tắt")
        self._highlight_gesture_row(None)
        self.fps_label.configure(text="0.0 FPS · 0.0 ms")
        self._set_action_msg(reason or "Camera đã tắt")

    def _update_status_badge(self, status: str, gesture: str, custom_text: str | None = None) -> None:
        self._current_badge_args = (status, gesture, custom_text)
        key = (status, gesture, custom_text)
        if key == self._last_badge_key:
            return
        self._last_badge_key = key

        if status == "OFF":
            dot, bg, fg, txt = PALETTE["muted"], PALETTE["soft"], PALETTE["muted"], f"OFF · {gesture}"
        elif status == "PAUSED" or self.is_paused:
            dot, bg, fg, txt = PALETTE["amber"], PALETTE["amber_tint"], PALETTE["amber_text"], "PAUSED · Tạm dừng"
        elif gesture == "FIST":
            dot, bg, fg, txt = PALETTE["red"], PALETTE["red_tint"], PALETTE["red"], "LOCKED · Nắm tay"
        elif gesture == "DRAW_SIGN":
            dot, bg, fg, txt = PALETTE["amber"], PALETTE["amber_tint"], PALETTE["amber_text"], "DRAWING · Đang vẽ"
        elif custom_text:
            dot, bg, fg, txt = PALETTE["amber"], PALETTE["amber_tint"], PALETTE["amber_text"], custom_text
        elif status == "TRIGGERED":
            dot, bg, fg, txt = PALETTE["accent"], PALETTE["accent_tint"], PALETTE["accent_hover"], f"CMD · {gesture}"
        elif status == "CONTINUOUS":
            dot, bg, fg, txt = PALETTE["green"], PALETTE["green_tint"], PALETTE["green_text"], f"ACTIVE · {gesture}"
        else:
            dot, bg, fg, txt = PALETTE["muted"], PALETTE["soft"], PALETTE["muted"], f"IDLE · {gesture}"

        self.status_dot.configure(fg_color=dot)
        self.badge_state.configure(text=txt, fg_color=bg, text_color=fg)
        if self.mini_win is not None and self.mini_win.winfo_exists():
            self.mini_badge.configure(text=txt, fg_color=bg, text_color=fg)

    def _highlight_gesture_row(self, gesture: str | None) -> None:
        # Quy đổi cử chỉ thực tế về khóa hàng hiển thị trong bảng
        row_key = gesture
        if gesture in ("THREE_FINGERS", "FOUR_FINGERS"):
            row_key = "SLIDE"
        elif gesture in ("THUMB_UP", "THUMB_DOWN"):
            row_key = "VOLUME"
        elif row_key not in self.gesture_row_widgets:
            row_key = None

        if row_key == self._last_highlight_key:
            return

        # Tắt highlight hàng cũ
        if self._last_highlight_key in self.gesture_row_widgets:
            fr, ll, lr = self.gesture_row_widgets[self._last_highlight_key]
            fr.configure(fg_color="transparent")
            ll.configure(text_color=PALETTE["ink"])
            lr.configure(text_color=PALETTE["muted"])

        # Bật highlight hàng mới
        if row_key in self.gesture_row_widgets:
            fr, ll, lr = self.gesture_row_widgets[row_key]
            if row_key == "FIST":
                bg, fg = PALETTE["red_tint"], PALETTE["red"]
            elif row_key == "DRAW_SIGN":
                bg, fg = PALETTE["amber_tint"], PALETTE["amber_text"]
            else:
                bg, fg = PALETTE["accent_tint"], PALETTE["accent_hover"]
            fr.configure(fg_color=bg)
            ll.configure(text_color=fg)
            lr.configure(text_color=fg)

        self._last_highlight_key = row_key

    # ------------------------------------------------------------------
    # VÒNG LẶP XỬ LÝ KHUNG HÌNH KHÔNG BLOCK GUI (BÙ ĐỘ TRỄ TỐI ƯU FPS)
    # ------------------------------------------------------------------
    def _update_frame(self) -> None:
        self._after_id = None
        if not self.camera_running or self.cam_reader is None or self._closing:
            return

        if self.cam_reader.disconnected:
            self._stop_camera("Mất tín hiệu webcam (camera bị ngắt hoặc bị ứng dụng khác chiếm quyền).")
            return

        t_start = time.perf_counter()
        raw_frame, seq = self.cam_reader.read_latest()
        if raw_frame is None or seq == self._last_frame_seq:
            # Chưa có khung mới từ luồng webcam -> nhường CPU cho Windows & app khác
            self._after_id = self.root.after(10, self._update_frame)
            return
        self._last_frame_seq = seq

        denoise_mode, light_mode = PREPROCESS_OPTIONS[self.prep_var.get()]
        frame_bgr, frame_rgb = preprocess_pipeline(raw_frame, denoise_mode, light_mode)

        # Cập nhật hiệu ứng Laser tự tan (xóa dần các đoạn quá 0.6s)
        self.overlay.tick_laser(0.6)

        landmarks_px = self.tracker.detect(frame_rgb)
        features = None
        raw_gesture = None
        if landmarks_px is not None:
            # Nếu đang bật ghi mẫu ML -> lưu vector 42 chiều vào CSV
            if self._ml_capture_remaining > 0 and self._ml_capture_label:
                self.ml_clf.append_sample(self._ml_capture_label, landmarks_px)
                self._ml_capture_remaining -= 1
                if self._ml_capture_remaining == 0 and self._ml_status_lbl is not None and self._ml_win is not None and self._ml_win.winfo_exists():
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

        # Điều phối lệnh thống nhất theo Lưu đồ Hình 3.2 (có vùng đệm PENDING_GRACE_FRAMES & chống crash FAILSAFE)
        action_msg = "Đang chờ thao tác"
        try:
            if res.should_reset:
                self._pending_count = 0
                self._was_pinching = False
                self.unified_ctrl.reset()
                if self.is_paused:
                    action_msg = "Đang tạm dừng lệnh (F9 để mở lại)"
                elif raw_gesture == "FIST":
                    action_msg = "Khóa lệnh bằng cử chỉ Nắm tay"
                else:
                    action_msg = "Không phát hiện bàn tay trong khung hình"
            elif res.status == "PENDING":
                self._pending_count += 1
                # Chỉ xả kéo thả / ngắt nét khi nhiễu kéo dài >= PENDING_GRACE_FRAMES (5 khung ~150 ms)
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
            # An toàn tuyệt đối nếu con trỏ chạm góc màn hình -> tự bật Pause thay vì treo app
            self.is_paused = True
            self._pending_count = 0
            self._was_pinching = False
            self.unified_ctrl.reset()
            self._sync_pause_visuals()
            action_msg = "Đã kích hoạt tự bảo vệ góc màn hình — tạm dừng lệnh (F9 để mở lại)"

        t_now = time.perf_counter()
        latency_ms = (t_now - t_start) * 1000.0
        fps = 1.0 / max(t_now - self.prev_time, 1e-6)
        self.prev_time = t_now

        # Cập nhật badge trạng thái & Floating Desktop HUD ngoài màn hình (luôn chạy kể cả khi ẩn app chính)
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
            # Loại bỏ tọa độ chuột (x, y) đổi từng pixel để giữ nguyên cache HUD (0 ms khi rê chuột)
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

        # Ghi sự kiện vào nhật ký HUD
        self.ar_hud.log_event(action_msg)

        # Chỉ render khung hình webcam khi cửa sổ chính thực sự đang mở (bỏ qua khi Mini Mode hoặc bấm Minimize '-')
        try:
            is_window_visible = (not self.is_mini_mode) and (self.root.state() == "normal")
        except Exception:
            is_window_visible = not self.is_mini_mode

        if is_window_visible:
            self.last_frame_bgr = frame_bgr.copy()
            if self.ar_hud_var.get():
                self.ar_hud.draw(
                    frame_bgr=frame_bgr,
                    landmarks_px=landmarks_px,
                    features=features,
                    status=badge_status,
                    gesture="DRAW_SIGN" if (draw_mode_on and res.gesture == "ONE_FINGER") else res.gesture,
                    fps=fps,
                    clear_ratio=max(clear_ratio, hold_ratio),
                    brush_color_bgr=self.unified_ctrl.canvas_ctrl.brush_color,
                )
            else:
                if features is not None and draw_mode_on and res.gesture in ("ONE_FINGER", "TWO_FINGERS"):
                    p8 = (int(features["index_tip"][0]), int(features["index_tip"][1]))
                    cv2.circle(frame_bgr, p8, 8, self.unified_ctrl.canvas_ctrl.brush_color, 2)
                self.tracker.draw_overlay(frame_bgr, landmarks_px, draw_roi=True)

            display_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            photo = ImageTk.PhotoImage(image=Image.fromarray(display_rgb))
            self._current_photo = photo
            self.video_label.configure(image=photo, text="")

            self.fps_label.configure(text=f"{fps:4.1f} FPS · {latency_ms:4.1f} ms")
            self._highlight_gesture_row(raw_gesture if not self.is_paused else None)
            self._set_action_msg(action_msg)

        # Luôn chừa tối thiểu 12 ms cho Windows message queue (khớp nhịp webcam ~30 Hz, không bao giờ gây đơ UI)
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
