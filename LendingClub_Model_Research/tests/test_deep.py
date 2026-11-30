import numpy as np
from scipy.sparse import csr_matrix
from sklearn.base import clone, is_classifier
from sklearn.metrics import roc_auc_score
from src.models.deep import DeepTabularClassifier


def _toy(n=4000, seed=0):
    rng = np.random.default_rng(seed); X = rng.normal(size=(n, 8))
    p = 1 / (1 + np.exp(-(1.4 * X[:, 0] - X[:, 1] + 0.8 * X[:, 2] * X[:, 3] - 1.2)))
    return X, (rng.random(n) < p).astype(int)


def test_backprop_matches_numerical_gradient():
    m = DeepTabularClassifier(hidden_layer_sizes=(5, 4), dropout=0.0, dtype="float64")
    rng = np.random.default_rng(1); X = rng.normal(size=(12, 6)); y = (rng.random(12) < 0.4).astype(float); w = rng.uniform(0.5, 2, 12)
    W, b = m._init_params(6, 0.4, rng)
    W = [x + rng.normal(0, 0.1, x.shape) for x in W]; b = [x + rng.normal(0, 0.1, x.shape) for x in b]
    _, gW, gb = m._loss_and_grads(W, b, X, y, w, None, False)
    h = 1e-6
    for arrs, grads in ((W, gW), (b, gb)):
        for k in range(len(arrs)):
            it = np.nditer(arrs[k], flags=["multi_index"])
            for _ in it:
                ix = it.multi_index; old = arrs[k][ix]
                arrs[k][ix] = old + h; lp = m._loss_and_grads(W, b, X, y, w, None, False)[0]
                arrs[k][ix] = old - h; lm = m._loss_and_grads(W, b, X, y, w, None, False)[0]
                arrs[k][ix] = old
                assert abs((lp - lm) / (2 * h) - grads[k][ix]) < 1e-6


def test_deep_net_learns_and_logs_history():
    X, y = _toy()
    m = DeepTabularClassifier(hidden_layer_sizes=(32, 16), dropout=0.1, max_epochs=15, batch_size=256, patience=4).fit(X, y)
    h = m.history_
    assert is_classifier(m) and clone(m).get_params()["dropout"] == 0.1
    assert len(h["epoch"]) == len(h["train_loss"]) == len(h["val_loss"]) == len(h["val_roc_auc"]) == len(h["lr"])
    assert 1 <= h["best_epoch"] <= h["stopped_epoch"] and abs(min(h["val_loss"]) - h["best_val_loss"]) < 1e-9
    assert h["train_loss"][-1] < h["train_loss"][0]
    p = m.predict_proba(X)
    assert p.shape == (len(X), 2) and np.allclose(p.sum(axis=1), 1) and roc_auc_score(y, p[:, 1]) > 0.75


def test_deep_net_sparse_input_and_row_cap():
    X, y = _toy(2500)
    m = DeepTabularClassifier(hidden_layer_sizes=(8,), max_epochs=3, batch_size=256, max_train_rows=800).fit(csr_matrix(X), y)
    assert m.history_["train_rows"] == 800 and m.predict_proba(csr_matrix(X)).shape == (2500, 2)
