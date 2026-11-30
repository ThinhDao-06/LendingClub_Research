import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from src.models.neural import EpochMLPClassifier
from src.models.registry import build_models
from src.credit_risk import approval_strategy
from src.evaluation.metrics import metrics_by_period


def _toy(n=3000, seed=0):
    rng = np.random.default_rng(seed); X = rng.normal(size=(n, 6))
    p = 1 / (1 + np.exp(-(1.5 * X[:, 0] - X[:, 1] - 1.0)))
    return X, (rng.random(n) < p).astype(int)


def test_epoch_mlp_tracks_loss_and_restores_best():
    X, y = _toy()
    m = EpochMLPClassifier(hidden_layer_sizes=(16,), max_epochs=12, patience=3, batch_size=256).fit(X, y)
    h = m.history_
    assert len(h["epoch"]) == len(h["train_loss"]) == len(h["val_loss"]) >= 1
    assert 1 <= h["best_epoch"] <= h["stopped_epoch"] <= 12
    assert abs(min(h["val_loss"]) - h["best_val_loss"]) < 1e-9
    proba = m.predict_proba(X)
    assert proba.shape == (len(X), 2) and np.allclose(proba.sum(axis=1), 1)
    assert roc_auc_score(y, proba[:, 1]) > 0.7
    assert clone(m).get_params()["max_epochs"] == 12


def test_epoch_mlp_accepts_sparse_input():
    from scipy.sparse import csr_matrix
    X, y = _toy(1500)
    EpochMLPClassifier(hidden_layer_sizes=(8,), max_epochs=3, batch_size=256).fit(csr_matrix(X), y)


def test_registry_contains_proposed_model():
    cfg = {"project": {"random_state": 1}, "models": {"random_forest_n_estimators": 5, "include_xgboost": False, "include_lightgbm": False, "include_catboost": False, "include_mlp": True}}
    assert "ProposedMLP" in build_models(["a"], ["b"], cfg)
    cfg["models"]["include_mlp"] = False
    assert "ProposedMLP" not in build_models(["a"], ["b"], cfg)


def test_approval_strategy_monotonic_and_consistent():
    rng = np.random.default_rng(2); n = 5000; pd_ = rng.uniform(0.02, 0.5, n); y = (rng.random(n) < pd_).astype(int)
    t = approval_strategy(y, pd_, np.full(n, 1000.0), 0.9)
    assert t["approved_default_rate"].is_monotonic_increasing
    assert t["defaults_rejected_share"].is_monotonic_decreasing
    last = t.iloc[-1]
    assert last["approval_rate"] == 1.0 and abs(last["approved_default_rate"] - y.mean()) < 1e-9 and last["defaults_rejected_share"] == 0


def test_metrics_by_period():
    rng = np.random.default_rng(4); n = 4000
    dates = pd.date_range("2015-01-01", periods=n, freq="6h"); p = rng.uniform(size=n); y = (rng.random(n) < p).astype(int)
    out = metrics_by_period(dates, y, p, "Q")
    assert len(out) >= 4 and out["roc_auc"].between(0, 1).all() and (out["loans"] >= 200).all()


def test_epoch_mlp_is_recognised_as_classifier_by_sklearn():
    from sklearn.base import is_classifier
    from sklearn.model_selection import cross_val_score
    X, y = _toy(1200)
    assert is_classifier(EpochMLPClassifier())
    scores = cross_val_score(EpochMLPClassifier(hidden_layer_sizes=(8,), max_epochs=3, batch_size=256), X, y, cv=3, scoring="average_precision")
    assert len(scores) == 3 and np.all(scores > 0)
