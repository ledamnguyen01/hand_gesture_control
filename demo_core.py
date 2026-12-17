"""
demo_core.py — Chương trình chạy thử Chặng 1 (3 module lõi) trực tiếp trên webcam.
Hiển thị qua Tkinter + Pillow (root.after) nên chạy mượt kể cả khi môi trường cài
opencv-python-headless do MediaPipe kéo theo.
Phụ trách: Nguyễn Võ Mạnh Tiến (tích hợp & kiểm thử).

Phím tắt điều khiển khi chạy:
  1: Ảnh gốc (không tiền xử lý)
  2: Lọc Gaussian (GaussianBlur)
  3: Lọc trung vị (medianBlur)
  4: Tăng sáng Gamma (trên kênh sáng Y)
  5: Cân bằng CLAHE (trên kênh sáng Y)
  6: Kết hợp Gaussian + CLAHE
  p: Bật / Tắt nút Tạm dừng (Pause)
  q: Thoát chương trình
"""

import time
import tkinter as tk
import cv2
from PIL import Image, ImageTk

import config
from preprocess import preprocess_pipeline
from hand_tracker import HandTracker
from gesture_logic import compute_features, classify_raw_gesture, GestureStabilizer

PRESETS = {
    "1": ("none", "none", "1: Anh goc"),
    "2": ("gaussian", "none", "2: GaussianBlur"),
    "3": ("median", "none", "3: medianBlur"),
    "4": ("none", "gamma", "4: Gamma (YCrCb)"),
    "5": ("none", "clahe", "5: CLAHE (YCrCb)"),
    "6": ("gaussian", "clahe", "6: Gaussian + CLAHE"),
}


def main():
    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

    if not cap.isOpened():
        print("Khong mo duoc webcam! Kiem tra lai camera hoac CAMERA_INDEX trong config.py.")
        return

    tracker = HandTracker()
    stabilizer = GestureStabilizer()
    demo_continuous = {"ONE_FINGER"}

    state = {
        "denoise": "none",
        "light": "none",
        "label": PRESETS["1"][2],
        "paused": False,
        "prev_time": time.perf_counter(),
        "running": True,
    }

    root = tk.Tk()
    root.title("Nhom 12 - Demo Chang 1 (Nhan 1-6 doi tien xu ly, p tam dung, q thoat)")
    root.resizable(False, False)

    video_label = tk.Label(root)
    video_label.pack()

    def on_close():
        state["running"] = False
        tracker.close()
        cap.release()
        root.destroy()

    def on_key(event):
        k = event.char.lower()
        if k == "q":
            on_close()
        elif k == "p":
            state["paused"] = not state["paused"]
        elif k in PRESETS:
            state["denoise"], state["light"], state["label"] = PRESETS[k]

    root.bind("<Key>", on_key)
    root.protocol("WM_DELETE_WINDOW", on_close)

    print("Dang chay demo Chang 1 (Tkinter). Nhan 1-6 doi tien xu ly, 'p' tam dung, 'q' thoat.")

    def update_frame():
        if not state["running"]:
            return

        t_start = time.perf_counter()
        ok, raw_frame = cap.read()
        if not ok:
            root.after(30, update_frame)
            return

        # Bước 1 & 2: Thu nhận & Tiền xử lý ảnh số (Chương 1 & 2)
        frame_bgr, frame_rgb = preprocess_pipeline(raw_frame, state["denoise"], state["light"])

        # Bước 3: Phát hiện bàn tay & 21 điểm mốc tọa độ pixel
        landmarks_px = tracker.detect(frame_rgb)
        tracker.draw_overlay(frame_bgr, landmarks_px, draw_roi=True)

        # Bước 4 & 5: Trích xuất đặc trưng, phân loại cử chỉ & tách luồng chống nhiễu
        raw_gesture = None
        info_line_1 = "Fingers: -- | d_norm: -- | Thumb: --"
        if landmarks_px is not None:
            feats = compute_features(landmarks_px)
            raw_gesture = classify_raw_gesture(feats)
            info_line_1 = (
                f"Fingers: {feats['fingers']} | "
                f"d_norm: {feats['pinch_dist']:.2f} | "
                f"Thumb: {feats['thumb_dir']}"
            )

        res = stabilizer.update(
            raw_gesture=raw_gesture,
            is_paused=state["paused"],
            continuous_gestures=demo_continuous,
        )

        # Tính FPS và độ trễ xử lý khung hình (ms)
        t_now = time.perf_counter()
        latency_ms = (t_now - t_start) * 1000.0
        fps = 1.0 / max(t_now - state["prev_time"], 1e-6)
        state["prev_time"] = t_now

        # Vẽ thanh thông tin ở phía trên khung hình
        cv2.rectangle(frame_bgr, (0, 0), (config.FRAME_WIDTH, 76), (25, 25, 25), -1)
        cv2.putText(
            frame_bgr,
            f"FPS: {fps:4.1f} | Latency: {latency_ms:4.1f} ms | Mode: {state['label']}",
            (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA,
        )
        cv2.putText(
            frame_bgr,
            info_line_1,
            (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 230, 255), 1, cv2.LINE_AA,
        )
        status_color = (0, 220, 120) if res.status in ("CONTINUOUS", "TRIGGERED") else (0, 180, 255)
        if res.status == "LOCKED":
            status_color = (80, 80, 255)
        cv2.putText(
            frame_bgr,
            f"Raw: {raw_gesture} | State: {res.status} ({res.gesture}) | Pause: {state['paused']}",
            (10, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.50, status_color, 1, cv2.LINE_AA,
        )

        # Chuyển BGR -> RGB -> PhotoImage để hiển thị trong Tkinter (không cần cv2.imshow)
        display_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img_tk = ImageTk.PhotoImage(image=Image.fromarray(display_rgb))
        video_label.img_tk = img_tk
        video_label.configure(image=img_tk)

        root.after(15, update_frame)

    update_frame()
    root.mainloop()


if __name__ == "__main__":
    main()
