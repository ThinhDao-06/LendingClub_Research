"""Hiệu chỉnh xác suất (calibration) để dùng làm PD trong Expected Loss.

Các mô hình dùng class_weight="balanced" cho xác suất bị đẩy cao hơn tần suất thực tế.
Rank (AUC/AP) không đổi, nhưng PD thì sai nếu không hiệu chỉnh.
"""
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


class ProbabilityCalibrator:
    def __init__(self, method="isotonic"):
        if method not in {"isotonic", "sigmoid"}:
            raise ValueError("method phải là 'isotonic' hoặc 'sigmoid'")
        self.method = method

    @staticmethod
    def _logit(p):
        p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def fit(self, prob, y):
        if self.method == "isotonic":
            self.model_ = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(np.asarray(prob, float), y)
        else:
            self.model_ = LogisticRegression(C=1e6, max_iter=500).fit(self._logit(prob), y)
        return self

    def predict(self, prob):
        if self.method == "isotonic":
            return np.clip(self.model_.predict(np.asarray(prob, float)), 0.0, 1.0)
        return self.model_.predict_proba(self._logit(prob))[:, 1]


def expected_calibration_error(y, prob, n_bins=10):
    y = np.asarray(y); prob = np.asarray(prob)
    bins = np.minimum((prob * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - prob[m].mean())
    return float(ece)
