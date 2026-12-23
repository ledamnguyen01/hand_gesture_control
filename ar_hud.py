"""
ar_hud.py — Lớp vẽ khung xương bàn tay tối giản, 4 góc ROI, vòng tiến độ giữ lệnh và nhật ký sự kiện.
Ứng dụng thuần OpenCV, vẽ trực tiếp tại chỗ (không copy/blend toàn khung) để đạt FPS cao trên CPU.
"""

from collections import deque
from datetime import datetime

import cv2
import numpy as np

from hand_tracker import HAND_CONNECTIONS, HandTracker

FINGERTIP_INDICES = (4, 8, 12, 16, 20)


def _to_ascii_log(text: str) -> str:
    """Chuẩn hóa chuỗi log sang ASCII ngắn gọn để hiển thị đồng nhất trên HUD."""
    repl = str.maketrans(
        "àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ"
        "ÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ",
        "aaaaaaaaaaaaaaaaaeeeeeeeeeeeiiiiiooooooooooooooooouuuuuuuuuuuyyyyyd"
        "AAAAAAAAAAAAAAAAAEEEEEEEEEEEIIIIIOOOOOOOOOOOOOOOOOUUUUUUUUUUUYYYYYD",
    )
    cleaned = text.translate(repl).encode("ascii", "ignore").decode("ascii").strip()
    return cleaned[:29]


class ARHudOverlay:
    """Bộ vẽ khung xương trắng bạc tối giản + 4 góc ROI + vòng tròn tiến độ giữ lệnh + log HUD."""

    def __init__(self, max_logs: int = 4):
        self._logs: deque[str] = deque(maxlen=max_logs)
        self._last_raw_event: str | None = None
        self._logs.append("hud ready // unified mode")

    def get_recent_logs(self, count: int = 3) -> list[str]:
        """Trả về tối đa `count` dòng log gần nhất để hiển thị trên bảng HUD kính mờ."""
        items = list(self._logs)
        return items[-count:]

    def log_event(self, event_text: str) -> None:
        """Ghi nhận sự kiện mới vào nhật ký cuộn của HUD (bỏ qua trùng lặp liên tiếp & rê chuột)."""
        if not event_text:
            return
        ascii_msg = _to_ascii_log(event_text)
        if not ascii_msg:
            return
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
        gesture: str,
        clear_ratio: float = 0.0,
        brush_color_bgr: tuple[int, int, int] = (0, 0, 255),
    ) -> np.ndarray:
        """Vẽ 4 góc ROI, khung xương bàn tay tối giản và vòng tròn tiến độ giữ lệnh lên frame_bgr."""
        h, w = frame_bgr.shape[:2]

        # 1. Vẽ 4 góc đánh dấu vùng ROI mảnh nhẹ
        x1, y1, x2, y2 = HandTracker.get_roi_rect(w, h)
        corner_len = 16
        corner_col = (225, 232, 240)
        for cx, cy, dx, dy in (
            (x1, y1, 1, 1),
            (x2, y1, -1, 1),
            (x1, y2, 1, -1),
            (x2, y2, -1, -1),
        ):
            cv2.line(frame_bgr, (cx, cy), (cx + dx * corner_len, cy), corner_col, 1, cv2.LINE_AA)
            cv2.line(frame_bgr, (cx, cy), (cx, cy + dy * corner_len), corner_col, 1, cv2.LINE_AA)

        # 2. Vẽ khung xương mảnh + đầu ngón tay gọn
        if landmarks_px is not None:
            for a, b in HAND_CONNECTIONS:
                pa = (int(landmarks_px[a][0]), int(landmarks_px[a][1]))
                pb = (int(landmarks_px[b][0]), int(landmarks_px[b][1]))
                cv2.line(frame_bgr, pa, pb, (220, 232, 245), 1, cv2.LINE_AA)

            for idx, (lx, ly) in enumerate(landmarks_px):
                pt = (int(lx), int(ly))
                if idx in FINGERTIP_INDICES:
                    cv2.circle(frame_bgr, pt, 5, (255, 225, 160), 1, cv2.LINE_AA)
                    cv2.circle(frame_bgr, pt, 3, (255, 255, 255), -1, cv2.LINE_AA)
                else:
                    cv2.circle(frame_bgr, pt, 2, (240, 245, 250), -1, cv2.LINE_AA)

            if gesture == "DRAW_SIGN":
                p8 = (int(landmarks_px[8][0]), int(landmarks_px[8][1]))
                cv2.circle(frame_bgr, p8, 10, brush_color_bgr, 2, cv2.LINE_AA)

            # 3. Vòng tròn tiến độ quanh lòng bàn tay P9 khi giữ lệnh rời rạc hoặc giữ xòe 5 ngón xóa nét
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

        return frame_bgr
