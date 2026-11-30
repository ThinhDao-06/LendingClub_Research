"""Mô hình đề xuất: MLP có theo dõi loss theo từng epoch và early stopping.

Early stopping dùng phần MỚI NHẤT (cuối) của tập huấn luyện làm validation nội bộ, vì dữ liệu đã sắp theo thời gian
(không xáo trộn, tránh dùng tương lai để dừng sớm). Trọng số tốt nhất (val loss thấp nhất) được khôi phục.
"""
import copy
import warnings
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import log_loss
from sklearn.neural_network import MLPClassifier


class EpochMLPClassifier(ClassifierMixin, BaseEstimator):   # mixin phải đứng trước BaseEstimator (sklearn >= 1.7)
    def __init__(self, hidden_layer_sizes=(128, 64), alpha=1e-4, learning_rate_init=1e-3, batch_size=2048,
                 max_epochs=30, patience=4, val_fraction=0.1, random_state=42):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = alpha
        self.learning_rate_init = learning_rate_init
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_fraction = val_fraction
        self.random_state = random_state

    @staticmethod
    def _loss(model, X, y):
        return float(log_loss(y, np.clip(model.predict_proba(X)[:, 1], 1e-7, 1 - 1e-7), labels=[0, 1]))

    def fit(self, X, y):
        y = np.asarray(y).astype(int)
        n_val = max(int(X.shape[0] * self.val_fraction), 1)
        Xtr, ytr, Xv, yv = X[:-n_val], y[:-n_val], X[-n_val:], y[-n_val:]
        self.classes_ = np.array([0, 1])
        mlp = MLPClassifier(hidden_layer_sizes=self.hidden_layer_sizes, alpha=self.alpha, solver="adam",
                            learning_rate_init=self.learning_rate_init, batch_size=int(self.batch_size),
                            max_iter=1, random_state=self.random_state)
        rng = np.random.default_rng(self.random_state)
        probe = rng.choice(Xtr.shape[0], min(Xtr.shape[0], 20000), replace=False)   # đo train loss trên mẫu cố định
        hist = {"epoch": [], "train_loss": [], "val_loss": []}
        best, best_epoch, best_state, wait = np.inf, 0, None, 0
        for ep in range(1, int(self.max_epochs) + 1):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mlp.partial_fit(Xtr, ytr, classes=self.classes_)
            tl, vl = self._loss(mlp, Xtr[probe], ytr[probe]), self._loss(mlp, Xv, yv)
            hist["epoch"].append(ep); hist["train_loss"].append(tl); hist["val_loss"].append(vl)
            if vl < best - 1e-5:
                best, best_epoch, wait = vl, ep, 0
                best_state = (copy.deepcopy(mlp.coefs_), copy.deepcopy(mlp.intercepts_))
            else:
                wait += 1
                if wait >= int(self.patience):
                    break
        mlp.coefs_, mlp.intercepts_ = best_state
        self.model_ = mlp
        self.history_ = {**hist, "best_epoch": best_epoch, "stopped_epoch": hist["epoch"][-1], "best_val_loss": best,
                         "loss_function": "binary cross-entropy (log-loss)", "optimizer": "adam",
                         "hidden_layer_sizes": list(self.hidden_layer_sizes)}
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
