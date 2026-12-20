"""
tests/test_ml_classifier.py — Unit test cho module Học máy nhẹ (ml_classifier.py).
Kiểm chứng:
  1. Vector đặc trưng 42 chiều bất biến với phép tịnh tiến và phóng to/thu nhỏ tỉ lệ.
  2. Quy trình ghi mẫu CSV -> Train RandomForest & MLP -> Lưu model .pkl -> Predict chính xác.
"""

import os
import tempfile
import unittest

from test_gesture_logic import make_synthetic_hand
from ml_classifier import extract_normalized_42, MLGestureClassifier


class TestMLClassifier(unittest.TestCase):
    def test_42_features_translation_and_scale_invariance(self):
        h1 = make_synthetic_hand((0, 1, 0, 0, 0), scale=1.0, angle_deg=0.0)
        h2_shifted_scaled = [(x * 1.7 + 140.0, y * 1.7 - 65.0) for (x, y) in h1]

        v1 = extract_normalized_42(h1)
        v2 = extract_normalized_42(h2_shifted_scaled)
        self.assertEqual(len(v1), 42)
        self.assertEqual(v1[0], 0.0)
        self.assertEqual(v1[1], 0.0)
        for a, b in zip(v1, v2):
            self.assertAlmostEqual(a, b, places=5)

    def test_csv_append_train_rf_and_mlp_predict(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "gestures.csv")
            model_path = os.path.join(tmpdir, "model.pkl")
            mc = MLGestureClassifier(data_path=csv_path, model_path=model_path, conf_threshold=0.55)

            # Tạo 15 mẫu FIST và 15 mẫu OPEN_PALM với scale khác nhau
            for i in range(15):
                s = 0.8 + i * 0.04
                mc.append_sample("FIST", make_synthetic_hand((0, 0, 0, 0, 0), scale=s))
                mc.append_sample("OPEN_PALM", make_synthetic_hand((1, 1, 1, 1, 1), scale=s))

            counts = mc.get_sample_counts()
            self.assertEqual(counts["FIST"], 15)
            self.assertEqual(counts["OPEN_PALM"], 15)

            for mtype in ("rf", "mlp"):
                info = mc.train(model_type=mtype)
                self.assertGreaterEqual(info["accuracy"], 0.9)
                self.assertTrue(mc.is_ready())

                pred_fist, conf_f = mc.predict(make_synthetic_hand((0, 0, 0, 0, 0), scale=1.3))
                pred_palm, conf_p = mc.predict(make_synthetic_hand((1, 1, 1, 1, 1), scale=1.3))
                self.assertEqual(pred_fist, "FIST")
                self.assertEqual(pred_palm, "OPEN_PALM")
                self.assertGreaterEqual(conf_f, 0.55)
                self.assertGreaterEqual(conf_p, 0.55)


if __name__ == "__main__":
    unittest.main()
