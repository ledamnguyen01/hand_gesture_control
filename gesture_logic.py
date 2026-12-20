"""
gesture_logic.py — Trích xuất đặc trưng chuẩn hóa (Chương 6), phân loại bằng luật (Chương 7)
và bộ lọc tách luồng chống kích hoạt nhầm (khớp Lưu đồ Hình 3.2).
Phụ trách: Phan Thế Quân.
"""

import math
import time
from dataclasses import dataclass

import config

# Cặp chỉ số (đầu ngón TIP, khớp giữa PIP) cho 4 ngón: Trỏ, Giữa, Áp út, Út
FOUR_FINGER_PAIRS = [
    (8, 6),    # Ngón trỏ (Index)
    (12, 10),  # Ngón giữa (Middle)
    (16, 14),  # Ngón áp út (Ring)
    (20, 18),  # Ngón út (Pinky)
]


def euclidean_dist(p1: tuple[float, float], p2: tuple[float, float]) -> float:
    """Tính khoảng cách Euclidean giữa 2 điểm trên mặt phẳng tọa độ pixel."""
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def compute_features(landmarks_px: list[tuple[float, float]]) -> dict:
    """
    Trích xuất bộ đặc trưng bất biến tỉ lệ từ 21 điểm mốc pixel (Công thức 3.1):
      - palm_size S = ||P0 - P9||_2: độ dài tham chiếu lòng bàn tay.
      - pinch_dist = ||P4 - P8||_2 / S: khoảng cách chụm ngón cái–trỏ chuẩn hóa.
      - fingers: mảng 5 bit [Cái, Trỏ, Giữa, Áp út, Út] (1 = duỗi, 0 = gập).
      - thumb_dir: hướng trục dọc ngón cái ("up" nếu y4 < y2, "down" nếu y4 > y2).
    """
    p0 = landmarks_px[0]    # Cổ tay (WRIST)
    p2 = landmarks_px[2]    # Khớp MCP ngón cái
    p3 = landmarks_px[3]    # Khớp IP ngón cái
    p4 = landmarks_px[4]    # Đầu ngón cái (THUMB_TIP)
    p8 = landmarks_px[8]    # Đầu ngón trỏ (INDEX_TIP)
    p9 = landmarks_px[9]    # Khớp gốc ngón giữa (MIDDLE_MCP)
    p17 = landmarks_px[17]  # Khớp gốc ngón út (PINKY_MCP)

    # Độ dài lòng bàn tay S (tránh chia cho 0 bằng ngưỡng nhỏ 1e-6)
    palm_size = max(euclidean_dist(p0, p9), 1e-6)

    # Công thức (3.1): khoảng cách Euclidean chuẩn hóa giữa ngón cái và ngón trỏ
    pinch_dist = euclidean_dist(p4, p8) / palm_size

    # 1) Trạng thái ngón cái: so sánh tương đối dist(P4, P17) > dist(P3, P17)
    # Ổn định hơn ngưỡng cứng khi bàn tay xoay sang góc nghiêng bên
    thumb_extended = 1 if euclidean_dist(p4, p17) > euclidean_dist(p3, p17) else 0

    # 2) Trạng thái 4 ngón còn lại: dist(TIP, P0) > 1.1 * dist(PIP, P0)
    # Hệ số biên 1.1 giúp hạn chế nhấp nháy 0/1 khi ngón gập hờ
    fingers = [thumb_extended]
    for tip_id, pip_id in FOUR_FINGER_PAIRS:
        d_tip = euclidean_dist(landmarks_px[tip_id], p0)
        d_pip = euclidean_dist(landmarks_px[pip_id], p0)
        fingers.append(1 if d_tip > config.FINGER_EXTEND_RATIO * d_pip else 0)

    # 3) Hướng trục dọc của ngón cái (trong ảnh trục y hướng xuống dưới)
    dy_thumb = p4[1] - p2[1]
    if abs(dy_thumb) < 0.15 * palm_size:
        thumb_dir = "neutral"
    elif dy_thumb < 0:
        thumb_dir = "up"    # y4 < y2 -> ngón cái hướng lên
    else:
        thumb_dir = "down"  # y4 > y2 -> ngón cái hướng xuống

    return {
        "palm_size": palm_size,
        "pinch_dist": pinch_dist,
        "fingers": fingers,
        "thumb_dir": thumb_dir,
        "index_tip": p8,
    }


def classify_raw_gesture(features: dict, was_pinching: bool = False) -> str:
    """
    Phân loại cử chỉ sơ bộ bằng bộ luật hình học (if–elif) theo Chương 7.
    Bộ cử chỉ thống nhất (mỗi cử chỉ 1 chức năng riêng, không xung đột):
      - FIST          : [0,0,0,0,0] -> Khóa / tạm dừng lệnh chung
      - PINCH         : d_norm < 0.36 (có hysteresis giữ tới 0.42) -> Click trái / Kéo thả
      - THUMB_UP/DOWN : [1,0,0,0,0] -> Tăng / giảm âm lượng Windows
      - DRAW_SIGN     : [*,1,0,0,1] (trỏ + út) -> Vẽ trực tiếp lên màn hình thật
      - ONE_FINGER    : [*,1,0,0,0] -> Rê con trỏ chuột (EMA)
      - TWO_FINGERS   : [*,1,1,0,0] -> Cuộn trang lên / xuống
      - THREE_FINGERS : [*,1,1,1,0] -> Chuyển Slide kế (Right)
      - FOUR_FINGERS  : [0,1,1,1,1] -> Lùi Slide trước (Left)
      - OPEN_PALM     : [1,1,1,1,1] -> Giữ 0.8s xóa toàn bộ nét vẽ màn hình
    """
    fingers = features["fingers"]          # [thumb, index, middle, ring, pinky]
    pinch_dist = features["pinch_dist"]
    thumb_dir = features["thumb_dir"]

    # 1. Chụm ngón cái + ngón trỏ (có hysteresis khi đang giữ chụm để không bị FIST nuốt mất khi kéo thả)
    if fingers[2:] == [0, 0, 0]:
        if was_pinching and pinch_dist < config.PINCH_RELEASE_THRESHOLD:
            return "PINCH"
        if pinch_dist < config.PINCH_THRESHOLD and (fingers[0] == 1 or fingers[1] == 1):
            return "PINCH"

    # 2. Nắm tay (5 ngón đều gập) -> trạng thái khóa lệnh chung
    if fingers == [0, 0, 0, 0, 0]:
        return "FIST"

    # 3. Chỉ giơ ngón cái -> phân biệt hướng lên (tăng âm lượng) và hướng xuống (giảm âm lượng)
    # Nếu ngón cái nằm ngang (neutral) -> trả về UNKNOWN để tránh tự tăng âm lượng ngoài ý muốn
    if fingers == [1, 0, 0, 0, 0]:
        if thumb_dir == "up":
            return "THUMB_UP"
        if thumb_dir == "down":
            return "THUMB_DOWN"
        return "UNKNOWN"

    # 4. Ký hiệu vẽ (giơ ngón trỏ + ngón út, gập ngón giữa & áp út) -> vẽ trực tiếp lên màn hình
    if fingers[1:] == [1, 0, 0, 1]:
        return "DRAW_SIGN"

    # 5. Giơ 1 ngón trỏ -> rê con trỏ chuột
    if fingers[1:] == [1, 0, 0, 0]:
        return "ONE_FINGER"

    # 6. Giơ 2 ngón (trỏ + giữa) -> cuộn trang
    if fingers[1:] == [1, 1, 0, 0]:
        return "TWO_FINGERS"

    # 7. Giơ 3 ngón (trỏ + giữa + áp út) -> Slide kế (Right)
    if fingers[1:] == [1, 1, 1, 0]:
        return "THREE_FINGERS"

    # 8. Giơ 4 ngón (gập ngón cái) -> Slide trước (Left)
    if fingers == [0, 1, 1, 1, 1]:
        return "FOUR_FINGERS"

    # 9. Xòe cả 5 ngón -> giữ 0.8s để xóa nét vẽ trên màn hình
    if fingers == [1, 1, 1, 1, 1]:
        return "OPEN_PALM"

    return "UNKNOWN"


@dataclass
class StabilizerResult:
    """Kết quả sau khi đi qua lưu đồ kiểm tra khóa & tách luồng (Hình 3.2)."""
    status: str            # "LOCKED" | "CONTINUOUS" | "TRIGGERED" | "PENDING"
    gesture: str           # Nhãn cử chỉ hiện tại (hoặc "NONE" / "FIST")
    should_reset: bool     # True chỉ khi mất tay, bật Pause hoặc khóa Nắm tay (reset EMA & prev_point)
    hold_progress: float = 0.0  # Tiến độ giữ lệnh rời rạc [0.0 .. 1.0] để vẽ thanh/vòng đếm ngược


class GestureStabilizer:
    """
    Cài đặt đúng Lưu đồ Hình 3.2 (nâng cấp hỗ trợ giữ theo thời gian hold_sec):
      1. Kiểm tra mất tay / Pause / cử chỉ Nắm tay -> LOCKED + should_reset=True.
      2. Tách nhánh:
         - Thao tác liên tục (continuous_gestures) -> chạy ngay mỗi khung, KHÔNG áp cooldown.
         - Lệnh rời rạc -> yêu cầu ổn định STABILITY_FRAMES khung liên tiếp + giữ đủ hold_sec giây + hết cooldown.
           Khi chưa đạt thì trả về PENDING kèm hold_progress [0..1] để hiển thị đếm ngược trên HUD.
    """

    def __init__(
        self,
        stability_frames: int = config.STABILITY_FRAMES,
        cooldown_sec: float = config.COOLDOWN_SEC,
        hold_sec: float = 0.0,
    ):
        self.stability_frames = stability_frames
        self.cooldown_sec = cooldown_sec
        self.hold_sec = max(0.0, float(hold_sec))
        self._candidate_gesture: str | None = None
        self._candidate_start: float | None = None
        self._stable_count: int = 0
        self._last_trigger_time: float = 0.0

    def reset_counter(self) -> None:
        self._candidate_gesture = None
        self._candidate_start = None
        self._stable_count = 0

    def update(
        self,
        raw_gesture: str | None,
        is_paused: bool = False,
        continuous_gestures: set[str] | None = None,
        now: float | None = None,
    ) -> StabilizerResult:
        now = time.monotonic() if now is None else now
        continuous_gestures = continuous_gestures or set()

        # Nhánh 1: Không có bàn tay hoặc người dùng đang bấm nút Tạm dừng
        if raw_gesture is None or is_paused:
            self.reset_counter()
            return StabilizerResult(status="LOCKED", gesture="NONE", should_reset=True)

        # Nhánh 2: Cử chỉ Nắm tay -> khóa lệnh chung & reset EMA / prev_point
        if raw_gesture == "FIST":
            self.reset_counter()
            return StabilizerResult(status="LOCKED", gesture="FIST", should_reset=True)

        # Nhánh 3: Thao tác liên tục (rê chuột, vẽ, cuộn, xòe 5 ngón) -> không áp cooldown
        if raw_gesture in continuous_gestures:
            self.reset_counter()
            return StabilizerResult(status="CONTINUOUS", gesture=raw_gesture, should_reset=False)

        # Nhánh 4: Lệnh rời rạc -> nếu UNKNOWN hoặc còn trong cooldown thì chưa đếm
        if raw_gesture == "UNKNOWN":
            self.reset_counter()
            return StabilizerResult(status="PENDING", gesture="UNKNOWN", should_reset=False)

        if (now - self._last_trigger_time) < self.cooldown_sec:
            self.reset_counter()
            return StabilizerResult(status="PENDING", gesture=raw_gesture, should_reset=False)

        if raw_gesture == self._candidate_gesture:
            self._stable_count += 1
        else:
            self._candidate_gesture = raw_gesture
            self._candidate_start = now
            self._stable_count = 1

        # Tính tiến độ giữ theo thời gian (nếu hold_sec > 0) hoặc theo số khung ổn định
        held = now - (self._candidate_start if self._candidate_start is not None else now)
        if self.hold_sec > 0.0:
            progress = min(1.0, max(0.0, held / self.hold_sec))
            ready = (self._stable_count >= self.stability_frames) and (held >= self.hold_sec)
        else:
            progress = min(1.0, self._stable_count / max(1, self.stability_frames))
            ready = self._stable_count >= self.stability_frames

        if not ready:
            return StabilizerResult(
                status="PENDING",
                gesture=raw_gesture,
                should_reset=False,
                hold_progress=progress,
            )

        # Đạt cả hai điều kiện -> kích hoạt lệnh rời rạc và đặt lại mốc cooldown
        self._last_trigger_time = now
        self.reset_counter()
        return StabilizerResult(status="TRIGGERED", gesture=raw_gesture, should_reset=False, hold_progress=1.0)
