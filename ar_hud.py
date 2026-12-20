"""
ar_hud.py — Lớp hiển thị AR HUD bán trong suốt & hiệu ứng dây cung Bezier cho khung hình webcam.
Ứng dụng thuần OpenCV + NumPy (không dùng engine 3D nặng):
  - Phép trộn Alpha Blending (cv2.addWeighted): I_out = alpha * I_hud + (1 - alpha) * I_frame.
  - Đường cong Bezier bậc 2: B(t) = (1 - t)^2 * P0 + 2(1 - t)t * P1 + t^2 * P2 nối 5 đầu ngón tay tới bảng HUD.
  - Vòng tròn tiến độ (cv2.ellipse) quanh lòng bàn tay khi giữ xòe 5 ngón (0.8s) để xóa toàn bộ nét vẽ.
"""

from collections import deque
from datetime import datetime

import cv2
import numpy as np

from hand_tracker import HAND_CONNECTIONS, HandTracker

FINGERTIP_INDICES = (4, 8, 12, 16, 20)

# Tọa độ tham số t cố định [0..1] (16 bước) tính sẵn 1 lần để vẽ Bezier cực nhanh
_BEZIER_T = np.linspace(0.0, 1.0, 16, dtype=np.float32)[:, None]
_BEZIER_W0 = (1.0 - _BEZIER_T) ** 2
_BEZIER_W1 = 2.0 * (1.0 - _BEZIER_T) * _BEZIER_T
_BEZIER_W2 = _BEZIER_T ** 2


def quadratic_bezier_points(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
) -> np.ndarray:
    """Tính tập điểm đường cong Bezier bậc 2 (shape N×1×2 kiểu int32 cho cv2.polylines)."""
    a = np.array(p0, dtype=np.float32)
    b = np.array(p1, dtype=np.float32)
    c = np.array(p2, dtype=np.float32)
    pts = _BEZIER_W0 * a + _BEZIER_W1 * b + _BEZIER_W2 * c
    return pts.astype(np.int32).reshape((-1, 1, 2))


def _to_ascii_log(text: str) -> str:
    """Chuẩn hóa chuỗi log sang ASCII ngắn gọn để cv2.putText hiển thị sắc nét không lỗi dấu."""
    repl = str.maketrans(
        "àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ"
        "ÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ",
        "aaaaaaaaaaaaaaaaaeeeeeeeeeeeiiiiiooooooooooooooooouuuuuuuuuuuyyyyyd"
        "AAAAAAAAAAAAAAAAAEEEEEEEEEEEIIIIIOOOOOOOOOOOOOOOOOUUUUUUUUUUUYYYYYD",
    )
    cleaned = text.translate(repl).encode("ascii", "ignore").decode("ascii").strip()
    return cleaned[:29]


class ARHudOverlay:
    """Bộ vẽ AR HUD kính mờ + khung xương phát sáng + dây cong Bezier trên khung webcam 640×480."""

    def __init__(self, max_logs: int = 4):
        self._logs: deque[str] = deque(maxlen=max_logs)
        self._last_raw_event: str | None = None
        self._logs.append("hud ready // unified mode")

    def log_event(self, event_text: str) -> None:
        """Ghi nhận sự kiện mới vào nhật ký cuộn của HUD (bỏ qua trùng lặp liên tiếp & rê chuột)."""
        if not event_text:
            return
        ascii_msg = _to_ascii_log(event_text)
        if not ascii_msg:
            return
        # Không spam log từng pixel khi đang rê chuột hoặc đang chờ
        lower = ascii_msg.lower()
        if lower.startswith(("re chuot", "dang cho", "khong phat hien", "giu 2 ngon")):
            return
        if ascii_msg == self._last_raw_event:
            return
        self._last_raw_event = ascii_msg
        ts = datetime.now().strftime("%H:%M:%S")
        self._logs.append(f"> {ts[3:]} {ascii_msg[:22]}")

    def draw(
        self,
        frame_bgr: np.ndarray,
        landmarks_px: list[tuple[float, float]] | None,
        features: dict | None,
        status: str,
        gesture: str,
        fps: float,
        clear_ratio: float = 0.0,
        brush_color_bgr: tuple[int, int, int] = (0, 0, 255),
    ) -> np.ndarray:
        """Vẽ toàn bộ lớp AR HUD lên frame_bgr (sửa trực tiếp tại chỗ để tiết kiệm bộ nhớ)."""
        h, w = frame_bgr.shape[:2]

        # 1. Vẽ 4 góc đánh dấu vùng ROI mảnh nhẹ thay cho khung xám cứng
        x1, y1, x2, y2 = HandTracker.get_roi_rect(w, h)
        corner_len = 16
        corner_col = (210, 220, 235)
        for cx, cy, dx, dy in (
            (x1, y1, 1, 1),
            (x2, y1, -1, 1),
            (x1, y2, 1, -1),
            (x2, y2, -1, -1),
        ):
            cv2.line(frame_bgr, (cx, cy), (cx + dx * corner_len, cy), corner_col, 1, cv2.LINE_AA)
            cv2.line(frame_bgr, (cx, cy), (cx, cy + dy * corner_len), corner_col, 1, cv2.LINE_AA)

        # Tọa độ bảng HUD kính mờ gọn ở góc trên-phải (không che vùng trung tâm ROI)
        px1, py1, px2, py2 = w - 232, 12, w - 12, 152

        # 2. Nếu có bàn tay: vẽ dây cong Bezier vàng nối 5 đầu ngón tới bảng HUD + khung xương phát sáng
        if landmarks_px is not None:
            glow_layer = frame_bgr.copy()

            # 5 dây cong Bezier vàng mảnh nối từ đầu 5 ngón tay tới 5 cổng neo bên mép trái HUD
            for i, tip_idx in enumerate(FINGERTIP_INDICES):
                tx, ty = landmarks_px[tip_idx]
                anchor_x = float(px1)
                anchor_y = float(py1 + 34 + i * 22)
                # Điểm điều khiển uốn cong tự nhiên xuống nhẹ giống sợi dây ánh sáng
                ctrl_x = (tx + anchor_x) * 0.5
                ctrl_y = max(ty, anchor_y) + 28.0 - i * 5.0
                curve = quadratic_bezier_points((tx, ty), (ctrl_x, ctrl_y), (anchor_x, anchor_y))
                cv2.polylines(glow_layer, [curve], False, (90, 205, 255), 1, cv2.LINE_AA)
                # Điểm neo nhỏ trên mép trái khung HUD
                cv2.circle(glow_layer, (int(anchor_x), int(anchor_y)), 2, (120, 220, 255), -1, cv2.LINE_AA)

            # Khung xương bàn tay mảnh màu bạc sáng + vầng sáng quanh 5 đầu ngón
            for a, b in HAND_CONNECTIONS:
                pa = (int(landmarks_px[a][0]), int(landmarks_px[a][1]))
                pb = (int(landmarks_px[b][0]), int(landmarks_px[b][1]))
                cv2.line(glow_layer, pa, pb, (215, 225, 235), 1, cv2.LINE_AA)

            for tip_idx in FINGERTIP_INDICES:
                pt = (int(landmarks_px[tip_idx][0]), int(landmarks_px[tip_idx][1]))
                cv2.circle(glow_layer, pt, 8, (110, 210, 255), -1, cv2.LINE_AA)

            # Trộn lớp phát sáng (alpha = 0.55)
            cv2.addWeighted(glow_layer, 0.55, frame_bgr, 0.45, 0, dst=frame_bgr)

            # Tâm trắng sắc nét tại 5 đầu ngón + vòng màu bút khi đang vẽ DRAW_SIGN
            for tip_idx in FINGERTIP_INDICES:
                pt = (int(landmarks_px[tip_idx][0]), int(landmarks_px[tip_idx][1]))
                cv2.circle(frame_bgr, pt, 3, (255, 255, 255), -1, cv2.LINE_AA)

            if gesture == "DRAW_SIGN":
                p8 = (int(landmarks_px[8][0]), int(landmarks_px[8][1]))
                cv2.circle(frame_bgr, p8, 11, brush_color_bgr, 2, cv2.LINE_AA)

            # Vòng tròn tiến độ quanh lòng bàn tay P9 khi đang giữ lệnh rời rạc hoặc giữ xòe 5 ngón xóa nét
            if clear_ratio > 0.0:
                center = (int(landmarks_px[9][0]), int(landmarks_px[9][1]))
                angle = int(360 * min(1.0, max(0.0, clear_ratio)))
                cv2.circle(frame_bgr, center, 28, (90, 90, 100), 2, cv2.LINE_AA)
                cv2.ellipse(
                    frame_bgr, center, (28, 28), -90, 0, angle, (70, 200, 255), 3, cv2.LINE_AA
                )
                ring_label = "CLEAR" if gesture == "OPEN_PALM" else "HOLD"
                cv2.putText(
                    frame_bgr,
                    f"{ring_label} {int(min(1.0, clear_ratio) * 100)}%",
                    (center[0] - 32, center[1] - 36),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (120, 225, 255),
                    1,
                    cv2.LINE_AA,
                )

        # 3. Vẽ bảng HUD Terminal kính mờ ở góc trên-phải (chỉ blend đúng vùng cắt để tối ưu CPU)
        roi = frame_bgr[py1:py2, px1:px2]
        glass = np.full_like(roi, (22, 24, 30))
        cv2.addWeighted(glass, 0.56, roi, 0.44, 0, dst=roi)
        cv2.rectangle(frame_bgr, (px1, py1), (px2, py2), (215, 222, 232), 1, cv2.LINE_AA)

        # Dòng tiêu đề + FPS
        cv2.putText(
            frame_bgr,
            f"gesture-hud // {fps:4.1f}fps",
            (px1 + 8, py1 + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.39,
            (95, 200, 255),
            1,
            cv2.LINE_AA,
        )

        # Dòng trạng thái theo dõi bàn tay
        if status == "LOCKED" or gesture == "FIST":
            st_txt, st_col = f"[!!] locked: {gesture}", (110, 120, 255)
        elif landmarks_px is not None:
            st_txt, st_col = f"[ok] {gesture}", (130, 235, 160)
        else:
            st_txt, st_col = "[--] waiting hand", (185, 192, 202)

        cv2.putText(
            frame_bgr, st_txt[:27], (px1 + 8, py1 + 33),
            cv2.FONT_HERSHEY_SIMPLEX, 0.40, st_col, 1, cv2.LINE_AA,
        )

        # Dòng thông số đặc trưng Chương 6 (S, d_norm, 5 bit ngón)
        if features is not None:
            bits = "".join(str(b) for b in features["fingers"])
            feat_txt = f"S={int(features['palm_size'])}px d={features['pinch_dist']:.2f} [{bits}]"
        else:
            feat_txt = "S=---  d=----  [-----]"
        cv2.putText(
            frame_bgr, feat_txt, (px1 + 8, py1 + 49),
            cv2.FONT_HERSHEY_SIMPLEX, 0.36, (215, 222, 232), 1, cv2.LINE_AA,
        )

        # Đường kẻ phân cách
        cv2.line(frame_bgr, (px1 + 8, py1 + 57), (px2 - 8, py1 + 57), (120, 130, 145), 1)

        # 4 dòng nhật ký lệnh cuộn gần nhất
        for idx, line in enumerate(self._logs):
            ly = py1 + 74 + idx * 17
            col = (240, 244, 248) if idx == len(self._logs) - 1 else (185, 195, 208)
            cv2.putText(
                frame_bgr, line, (px1 + 8, ly),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1, cv2.LINE_AA,
            )

        return frame_bgr
