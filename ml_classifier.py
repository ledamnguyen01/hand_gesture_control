"""
ml_classifier.py — Thu thập mẫu 21 điểm mốc & huấn luyện mô hình Học máy nhẹ (Chương 7).
Hỗ trợ 2 bộ phân loại kinh điển trong scikit-learn:
  - RandomForestClassifier ("rf"): nhanh, ít nhạy nhiễu, không cần chuẩn hóa phương sai phức tạp.
  - MLPClassifier ("mlp"): mạng nơ-ron đa tầng nhẹ (64 -> 32), phân tách tốt các góc tay nghiêng.

Vector đặc trưng 42 chiều (bất biến tịnh tiến & tỉ lệ theo Chương 6):
  x_hat_i = (x_i - x_0) / S,   y_hat_i = (y_i - y_0) / S   (i = 0..20, S = ||P0 - P9||_2).
"""

import csv
import os
from collections import Counter

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

from gesture_logic import euclidean_dist

DEFAULT_DATA_PATH = os.path.join("data", "gestures.csv")
DEFAULT_MODEL_PATH = os.path.join("models", "gesture_model.pkl")

TRAINABLE_GESTURES = [
    "FIST",
    "ONE_FINGER",
    "PINCH",
    "TWO_FINGERS",
    "THREE_FINGERS",
    "FOUR_FINGERS",
    "THUMB_UP",
    "THUMB_DOWN",
    "DRAW_SIGN",
    "OPEN_PALM",
]


def extract_normalized_42(landmarks_px: list[tuple[float, float]]) -> list[float]:
    """Chuyển 21 điểm mốc pixel thành vector 42 chiều bất biến vị trí (P0) và tỉ lệ (S = ||P0 - P9||)."""
    p0x, p0y = landmarks_px[0]
    palm_size = max(euclidean_dist(landmarks_px[0], landmarks_px[9]), 1e-6)
    vec: list[float] = []
    for x, y in landmarks_px:
        vec.append((x - p0x) / palm_size)
        vec.append((y - p0y) / palm_size)
    return vec


class MLGestureClassifier:
    """Quản lý tập mẫu CSV, huấn luyện RandomForest / MLP và dự đoán cử chỉ thời gian thực."""

    def __init__(
        self,
        data_path: str = DEFAULT_DATA_PATH,
        model_path: str = DEFAULT_MODEL_PATH,
        conf_threshold: float = 0.60,
    ):
        self.data_path = data_path
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.model = None
        self.model_type: str = "rf"
        self.last_accuracy: float | None = None
        self.load_model()

    def is_ready(self) -> bool:
        return self.model is not None

    def load_model(self) -> bool:
        if os.path.exists(self.model_path):
            try:
                payload = joblib.load(self.model_path)
                if isinstance(payload, dict) and "model" in payload:
                    self.model = payload["model"]
                    self.model_type = payload.get("model_type", "rf")
                    self.last_accuracy = payload.get("accuracy")
                else:
                    self.model = payload
                return True
            except Exception:
                self.model = None
        return False

    def append_sample(self, label: str, landmarks_px: list[tuple[float, float]]) -> None:
        """Ghi thêm 1 mẫu (42 đặc trưng + nhãn) vào file CSV."""
        os.makedirs(os.path.dirname(self.data_path) or ".", exist_ok=True)
        file_exists = os.path.exists(self.data_path) and os.path.getsize(self.data_path) > 0
        feats = extract_normalized_42(landmarks_px)
        with open(self.data_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not file_exists:
                header = [f"f{i}" for i in range(42)] + ["label"]
                writer.writerow(header)
            writer.writerow([f"{v:.6f}" for v in feats] + [label])

    def get_sample_counts(self) -> dict[str, int]:
        """Đếm số mẫu hiện có theo từng nhãn trong file CSV."""
        counts: Counter[str] = Counter()
        if not os.path.exists(self.data_path):
            return {}
        with open(self.data_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if header is None:
                return {}
            for row in reader:
                if len(row) == 43:
                    counts[row[-1]] += 1
        return dict(counts)

    def load_dataset(self) -> tuple[np.ndarray, np.ndarray]:
        """Đọc toàn bộ dữ liệu CSV thành ma trận X (N×42) và vector nhãn y (N,)."""
        X_rows: list[list[float]] = []
        y_rows: list[str] = []
        with open(self.data_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader, None)
            for row in reader:
                if len(row) == 43:
                    X_rows.append([float(v) for v in row[:42]])
                    y_rows.append(row[42])
        if not X_rows:
            raise ValueError("Tập dữ liệu rỗng, chưa có mẫu nào để huấn luyện.")
        return np.array(X_rows, dtype=np.float32), np.array(y_rows)

    def train(self, model_type: str = "rf") -> dict:
        """Huấn luyện mô hình RandomForest hoặc MLP từ CSV và lưu ra file .pkl."""
        X, y = self.load_dataset()
        unique_labels = set(y.tolist())
        if len(unique_labels) < 2:
            raise ValueError("Cần ít nhất 2 loại cử chỉ khác nhau trong CSV để huấn luyện.")
        if len(y) < 10:
            raise ValueError("Cần tối thiểu 10 mẫu để huấn luyện mô hình.")

        if model_type == "mlp":
            clf = MLPClassifier(
                hidden_layer_sizes=(64, 32),
                max_iter=400,
                early_stopping=len(y) >= 40,
                random_state=42,
            )
        else:
            model_type = "rf"
            clf = RandomForestClassifier(
                n_estimators=80,
                max_depth=14,
                random_state=42,
            )

        # Đánh giá khách quan bằng chia tập train/test nếu đủ mẫu cho mỗi lớp
        counts = Counter(y.tolist())
        can_split = len(y) >= 20 and min(counts.values()) >= 3
        if can_split:
            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            clf.fit(X_tr, y_tr)
            acc = float(accuracy_score(y_te, clf.predict(X_te)))
            # Fit lại trên toàn bộ dữ liệu để suy luận thực tế tốt nhất
            clf.fit(X, y)
        else:
            clf.fit(X, y)
            acc = float(accuracy_score(y, clf.predict(X)))

        os.makedirs(os.path.dirname(self.model_path) or ".", exist_ok=True)
        payload = {
            "model": clf,
            "model_type": model_type,
            "accuracy": acc,
            "num_samples": int(len(y)),
            "classes": sorted(unique_labels),
        }
        joblib.dump(payload, self.model_path)

        self.model = clf
        self.model_type = model_type
        self.last_accuracy = acc
        return {
            "model_type": model_type,
            "accuracy": acc,
            "num_samples": int(len(y)),
            "num_classes": len(unique_labels),
        }

    def predict(self, landmarks_px: list[tuple[float, float]]) -> tuple[str, float]:
        """Dự đoán nhãn cử chỉ và xác suất tin cậy. Trả về ('UNKNOWN', conf) nếu dưới ngưỡng."""
        if self.model is None:
            return "UNKNOWN", 0.0
        vec = np.array([extract_normalized_42(landmarks_px)], dtype=np.float32)
        probs = self.model.predict_proba(vec)[0]
        best_idx = int(np.argmax(probs))
        conf = float(probs[best_idx])
        label = str(self.model.classes_[best_idx])
        if conf < self.conf_threshold:
            return "UNKNOWN", conf
        return label, conf


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Huấn luyện bộ phân loại cử chỉ tay (RF/MLP)")
    parser.add_argument("--data", default=DEFAULT_DATA_PATH)
    parser.add_argument("--out", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--model", choices=["rf", "mlp"], default="rf")
    args = parser.parse_args()

    mc = MLGestureClassifier(data_path=args.data, model_path=args.out)
    info = mc.train(model_type=args.model)
    print(f"Trained {info['model_type'].upper()}: {info['num_samples']} samples, "
          f"{info['num_classes']} classes, accuracy={info['accuracy']*100:.1f}%")
