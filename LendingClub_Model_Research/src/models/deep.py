"""Học sâu cho dữ liệu dạng bảng: mạng nơ-ron nhiều lớp ẩn viết bằng NumPy (không cần PyTorch/TensorFlow).

Thành phần học sâu: khởi tạo He, ReLU, Dropout, weight decay (AdamW), tối ưu Adam, mini-batch, cắt gradient theo chuẩn toàn cục,
hàm mất mát binary cross-entropy có trọng số lớp (xử lý mất cân bằng), giảm learning rate khi val loss đứng yên (ReduceLROnPlateau),
dừng sớm trên phần MỚI NHẤT của tập huấn luyện (dữ liệu đã sắp theo thời gian) và khôi phục trọng số tốt nhất.
Lớp đầu tiên nhận đầu vào one-hot nên tương đương lớp embedding cho biến phân loại.
Mỗi epoch ghi: train loss, validation loss, validation ROC-AUC, learning rate.
"""
import copy
import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import roc_auc_score


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


def _bce(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


class DeepTabularClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, hidden_layer_sizes=(256, 128, 64), dropout=0.2, weight_decay=1e-5, learning_rate_init=2e-3,
                 batch_size=2048, max_epochs=25, patience=4, lr_patience=2, lr_decay=0.5, clip_norm=5.0,
                 val_fraction=0.1, class_weight="balanced", max_train_rows=None, dtype="float32", random_state=42):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.dropout = dropout
        self.weight_decay = weight_decay
        self.learning_rate_init = learning_rate_init
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.lr_patience = lr_patience
        self.lr_decay = lr_decay
        self.clip_norm = clip_norm
        self.val_fraction = val_fraction
        self.class_weight = class_weight
        self.max_train_rows = max_train_rows
        self.dtype = dtype
        self.random_state = random_state

    # ------------------------------------------------------------ mạng
    def _dense(self, X, idx=None):
        part = X if idx is None else X[idx]
        part = part.toarray() if sparse.issparse(part) else np.asarray(part)
        return part.astype(self.dtype, copy=False)

    def _init_params(self, n_in, base_rate, rng):
        sizes = [n_in, *self.hidden_layer_sizes, 1]
        W = [rng.normal(0, np.sqrt(2.0 / a), size=(a, b)).astype(self.dtype) for a, b in zip(sizes[:-1], sizes[1:])]
        b = [np.zeros(s, dtype=self.dtype) for s in sizes[1:]]
        b[-1][:] = np.log(base_rate / (1 - base_rate))          # bắt đầu từ tỷ lệ vỡ nợ nền
        return W, b

    @staticmethod
    def _forward(W, b, Xb, dropout=0.0, rng=None):
        acts, masks, a = [Xb], [], Xb
        for i in range(len(W) - 1):
            a = np.maximum(a @ W[i] + b[i], 0)
            if dropout > 0:
                m = (rng.random(a.shape) >= dropout).astype(a.dtype) / (1 - dropout)
                a = a * m; masks.append(m)
            else:
                masks.append(None)
            acts.append(a)
        return acts, masks, (a @ W[-1] + b[-1]).ravel()

    def _loss_and_grads(self, W, b, Xb, yb, wb, rng=None, train=True):
        """Loss = mean(w * BCE) và gradient theo từng tham số. Tách riêng để kiểm tra bằng đạo hàm số."""
        drop = self.dropout if train else 0.0
        acts, masks, logit = self._forward(W, b, Xb, drop, rng)
        p = _sigmoid(logit); m = len(yb)
        pc = np.clip(p, 1e-7, 1 - 1e-7)
        loss = float(np.mean(wb * -(yb * np.log(pc) + (1 - yb) * np.log(1 - pc))))
        dz = (wb * (p - yb) / m).astype(Xb.dtype)[:, None]
        gW, gb = [None] * len(W), [None] * len(W)
        for i in range(len(W) - 1, -1, -1):
            gW[i] = acts[i].T @ dz; gb[i] = dz.sum(axis=0)
            if i > 0:
                da = dz @ W[i].T
                if masks[i - 1] is not None:
                    da = da * masks[i - 1]
                dz = da * (acts[i] > 0)
        return loss, gW, gb

    def _sample_weights(self, y):
        if self.class_weight == "balanced":
            n, n1 = len(y), max(int(y.sum()), 1)
            w = np.where(y == 1, n / (2 * n1), n / (2 * max(n - n1, 1)))
        else:
            w = np.ones(len(y))
        return w.astype(self.dtype)

    # ------------------------------------------------------------ huấn luyện
    def fit(self, X, y):
        y = np.asarray(y).astype(self.dtype)
        n_val = max(int(X.shape[0] * self.val_fraction), 1)
        Xtr, ytr, Xv, yv = X[:-n_val], y[:-n_val], X[-n_val:], y[-n_val:]
        if self.max_train_rows and Xtr.shape[0] > self.max_train_rows:       # giữ phần mới nhất để giới hạn thời gian
            Xtr, ytr = Xtr[-int(self.max_train_rows):], ytr[-int(self.max_train_rows):]
        n = Xtr.shape[0]; rng = np.random.default_rng(self.random_state)
        self.classes_ = np.array([0, 1])
        W, b = self._init_params(Xtr.shape[1], float(np.clip(ytr.mean(), 1e-4, 1 - 1e-4)), rng)
        mW, vW = [np.zeros_like(w) for w in W], [np.zeros_like(w) for w in W]
        mb, vb = [np.zeros_like(x) for x in b], [np.zeros_like(x) for x in b]
        wts = self._sample_weights(ytr)
        probe = rng.choice(n, min(n, 20000), replace=False); Xp, yp = self._dense(Xtr, probe), ytr[probe]
        Xv_d = self._dense(Xv)
        lr, step, b1, b2, eps = float(self.learning_rate_init), 0, 0.9, 0.999, 1e-8
        hist = {"epoch": [], "train_loss": [], "val_loss": [], "val_roc_auc": [], "lr": []}
        best, best_epoch, best_state, wait, lr_wait = np.inf, 0, None, 0, 0
        for ep in range(1, int(self.max_epochs) + 1):
            order = rng.permutation(n)
            for s in range(0, n, int(self.batch_size)):
                idx = np.sort(order[s:s + int(self.batch_size)])
                _, gW, gb = self._loss_and_grads(W, b, self._dense(Xtr, idx), ytr[idx], wts[idx], rng, True)
                norm = np.sqrt(sum(float((g ** 2).sum()) for g in gW + gb))
                scale = min(1.0, self.clip_norm / (norm + 1e-12)); step += 1
                c1, c2 = 1 - b1 ** step, 1 - b2 ** step
                for i in range(len(W)):
                    for p_, g_, m_, v_, decay in ((W, gW, mW, vW, True), (b, gb, mb, vb, False)):
                        g = g_[i] * scale
                        m_[i] = b1 * m_[i] + (1 - b1) * g; v_[i] = b2 * v_[i] + (1 - b2) * g * g
                        p_[i] = p_[i] - lr * (m_[i] / c1) / (np.sqrt(v_[i] / c2) + eps)
                        if decay:
                            p_[i] = p_[i] - lr * self.weight_decay * p_[i]          # AdamW: weight decay tách khỏi gradient
            tl = _bce(yp, _sigmoid(self._forward(W, b, Xp)[2]))
            pv = _sigmoid(self._forward(W, b, Xv_d)[2]); vl = _bce(yv, pv)
            auc = float(roc_auc_score(yv, pv)) if len(np.unique(yv)) == 2 else float("nan")
            for k, v in zip(hist, (ep, tl, vl, auc, lr)):
                hist[k].append(float(v) if k != "epoch" else int(v))
            if vl < best - 1e-5:
                best, best_epoch, wait, lr_wait = vl, ep, 0, 0
                best_state = (copy.deepcopy(W), copy.deepcopy(b))
            else:
                wait += 1; lr_wait += 1
                if lr_wait >= int(self.lr_patience):
                    lr *= float(self.lr_decay); lr_wait = 0
                if wait >= int(self.patience):
                    break
        self.W_, self.b_ = best_state
        self.history_ = {**hist, "best_epoch": best_epoch, "stopped_epoch": hist["epoch"][-1], "best_val_loss": float(best),
                         "hidden_layer_sizes": list(self.hidden_layer_sizes), "dropout": self.dropout,
                         "loss_function": "binary cross-entropy có trọng số lớp", "optimizer": "AdamW", "train_rows": int(n)}
        return self

    def predict_proba(self, X):
        out = []
        for s in range(0, X.shape[0], 50000):
            out.append(_sigmoid(self._forward(self.W_, self.b_, self._dense(X[s:s + 50000]))[2]))
        p = np.concatenate(out)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
