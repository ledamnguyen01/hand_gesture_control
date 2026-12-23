"""
evaluate.py — Công cụ đo số liệu thực nghiệm điền trực tiếp Bảng 4.1 & Bảng 4.2.
Phụ trách: Nguyễn Võ Mạnh Tiến & Lê Đàm Nguyên.

Cách dùng:
  1) Đo FPS & độ trễ trung bình cho 4 cấu hình tiền xử lý (Bảng 4.2):
       python evaluate.py --mode preprocess --frames 100
  2) Đo độ lệch chuẩn rung con trỏ (px) trước và sau lọc EMA trong 5 giây giữ tay cố định:
       python evaluate.py --mode jitter --seconds 5
"""

import argparse
import csv
import os
import sys
import time

import cv2
import numpy as np

import config
from preprocess import preprocess_pipeline
from hand_tracker import HandTracker
from controllers import MouseController


def _open_eval_camera() -> cv2.VideoCapture:
    cap = (
        cv2.VideoCapture(config.CAMERA_INDEX, cv2.CAP_DSHOW)
        if sys.platform == "win32"
        else cv2.VideoCapture(config.CAMERA_INDEX)
    )
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def run_preprocess_benchmark(num_frames: int = 100, output_csv: str = "outputs/eval_preprocess.csv") -> None:
    """Đo FPS trung bình, độ trễ (ms) và tỷ lệ phát hiện bàn tay cho 4 cấu hình Bảng 4.2."""
    configs = [
        ("Khong ap dung tien xu ly (anh goc)", "none", "none"),
        ("Co loc nhieu (GaussianBlur)", "gaussian", "none"),
        ("Co cai thien sang (CLAHE)", "none", "clahe"),
        ("Ket hop loc nhieu va cai thien sang", "gaussian", "clahe"),
    ]

    cap = _open_eval_camera()
    if not cap.isOpened():
        print("Khong mo duoc webcam!")
        return

    tracker = HandTracker()
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    rows = []

    try:
        print(f"Giu 1 ban tay on dinh truoc webcam. Dang do {num_frames} khung cho moi cau hinh...")
        for label, d_mode, l_mode in configs:
            latencies = []
            detected = 0
            t_batch_start = time.perf_counter()
            for _ in range(num_frames):
                ok, frame = cap.read()
                if not ok:
                    continue
                t0 = time.perf_counter()
                _, rgb = preprocess_pipeline(frame, denoise_mode=d_mode, light_mode=l_mode)
                lms = tracker.detect(rgb)
                latencies.append((time.perf_counter() - t0) * 1000.0)
                if lms is not None:
                    detected += 1
            elapsed = max(time.perf_counter() - t_batch_start, 1e-6)
            avg_fps = len(latencies) / elapsed
            avg_ms = float(np.mean(latencies)) if latencies else 0.0
            det_rate = (detected / max(len(latencies), 1)) * 100.0
            rows.append((label, f"{avg_fps:.2f}", f"{avg_ms:.2f}", f"{det_rate:.1f}"))
            print(f"  - {label:42s} | FPS: {avg_fps:5.2f} | Latency: {avg_ms:5.2f} ms | Detect: {det_rate:5.1f}%")
    finally:
        tracker.close()
        cap.release()

    with open(output_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["Cau hinh tien xu ly", "FPS trung binh", "Do tre TB (ms)", "Ty le phat hien tay (%)"])
        w.writerows(rows)
    print("Da luu ket qua tai:", output_csv)


def run_jitter_benchmark(seconds: float = 5.0, output_csv: str = "outputs/eval_jitter.csv") -> None:
    """Đo độ lệch chuẩn rung con trỏ (px) khi giữ tay đứng yên trong N giây (trước vs sau lọc EMA)."""
    cap = _open_eval_camera()
    if not cap.isOpened():
        print("Khong mo duoc webcam!")
        return

    tracker = HandTracker()
    mouse = MouseController(screen_size=(1920, 1080))
    raw_pts, smooth_pts = [], []

    print(f"Giu ngon tro co dinh trong vung ROI trong {seconds:.0f} giay...")
    t_end = time.perf_counter() + seconds
    try:
        while time.perf_counter() < t_end:
            ok, frame = cap.read()
            if not ok:
                continue
            _, rgb = preprocess_pipeline(frame)
            lms = tracker.detect(rgb)
            if lms is None:
                continue
            p8 = lms[8]
            x1, y1, x2, y2 = HandTracker.get_roi_rect()
            rx = float(np.interp(p8[0], [x1, x2], [0, mouse.screen_w - 1]))
            ry = float(np.interp(p8[1], [y1, y2], [0, mouse.screen_h - 1]))
            sx, sy = mouse._map_and_smooth(p8)
            raw_pts.append((rx, ry))
            smooth_pts.append((sx, sy))
    finally:
        tracker.close()
        cap.release()

    if len(raw_pts) < 5:
        print("Khong thu duoc du mau ban tay. Hay thu lai trong vung ROI.")
        return

    raw_arr = np.array(raw_pts)
    smooth_arr = np.array(smooth_pts)
    raw_std = float(np.hypot(np.std(raw_arr[:, 0]), np.std(raw_arr[:, 1])))
    smooth_std = float(np.hypot(np.std(smooth_arr[:, 0]), np.std(smooth_arr[:, 1])))
    reduction = (1.0 - smooth_std / max(raw_std, 1e-6)) * 100.0

    print(f"So mau: {len(raw_pts)}")
    print(f"Do lech chuan rung RAW (px)          : {raw_std:.2f} px")
    print(f"Do lech chuan rung EMA+Dead-zone (px): {smooth_std:.2f} px (giam {reduction:.1f}%)")

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    with open(output_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["So mau", "Do lech chuan RAW (px)", "Do lech chuan EMA+Dead-zone (px)", "Muc giam rung (%)"])
        w.writerow([len(raw_pts), f"{raw_std:.2f}", f"{smooth_std:.2f}", f"{reduction:.1f}"])
    print("Da luu ket qua tai:", output_csv)


def main():
    parser = argparse.ArgumentParser(description="Cong cu do thuc nghiem Nhom 12 (Bang 4.1 - 4.2)")
    parser.add_argument("--mode", choices=["preprocess", "jitter"], default="preprocess")
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--seconds", type=float, default=5.0)
    args = parser.parse_args()

    if args.mode == "preprocess":
        run_preprocess_benchmark(num_frames=args.frames)
    else:
        run_jitter_benchmark(seconds=args.seconds)


if __name__ == "__main__":
    main()
