import numpy as np
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score,
    precision_score, recall_score, f1_score, log_loss, brier_score_loss,
    confusion_matrix, classification_report)

def choose_threshold(y_true, prob, metric="f1"):
    best_t, best_score = 0.5, -1
    for t in np.linspace(0.05, 0.95, 91):
        pred = (prob >= t).astype(int)
        if metric == "recall":
            score = recall_score(y_true, pred, zero_division=0)
        elif metric == "precision":
            score = precision_score(y_true, pred, zero_division=0)
        else:
            score = f1_score(y_true, pred, zero_division=0)
        if score > best_score:
            best_t, best_score = float(t), float(score)
    return best_t, float(best_score)

def evaluate(y_true, prob, threshold=0.5):
    pred = (np.asarray(prob) >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y_true, prob)) if len(np.unique(y_true)) == 2 else None,
        "pr_auc_average_precision": float(average_precision_score(y_true, prob)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "log_loss": float(log_loss(y_true, np.clip(prob, 1e-7, 1-1e-7), labels=[0,1])),
        "brier_score": float(brier_score_loss(y_true, prob)),
        "confusion_matrix": confusion_matrix(y_true, pred, labels=[0,1]).tolist(),
        "classification_report": classification_report(y_true, pred, output_dict=True, zero_division=0),
    }

def bootstrap_auc_intervals(y_true, prob, n_bootstrap=200, random_state=42):
    """Percentile bootstrap intervals for ROC-AUC and Average Precision."""
    rng = np.random.default_rng(random_state)
    y = np.asarray(y_true); p = np.asarray(prob)
    roc_values, ap_values = [], []
    n = len(y)
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        roc_values.append(roc_auc_score(y[idx], p[idx]))
        ap_values.append(average_precision_score(y[idx], p[idx]))
    def interval(values):
        if not values: return [None, None]
        return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]
    return {"roc_auc_95ci": interval(roc_values), "average_precision_95ci": interval(ap_values), "successful_bootstrap_samples": len(roc_values), "requested_bootstrap_samples": n_bootstrap}


def metrics_by_period(dates, y_true, prob, freq="Q", min_rows=200):
    """ROC-AUC / PR-AUC theo quý (hoặc năm) cấp vay trong tập Test, để xem mô hình có ổn định theo thời gian không."""
    import pandas as pd
    d = pd.DataFrame({"period": pd.PeriodIndex(pd.to_datetime(dates), freq=freq).astype(str), "y": np.asarray(y_true), "p": np.asarray(prob)})
    rows = []
    for period, g in d.groupby("period"):
        if len(g) < min_rows or g["y"].nunique() < 2:
            continue
        rows.append({"period": period, "loans": len(g), "default_rate": float(g["y"].mean()), "mean_predicted": float(g["p"].mean()),
                     "roc_auc": float(roc_auc_score(g["y"], g["p"])), "pr_auc": float(average_precision_score(g["y"], g["p"]))})
    return pd.DataFrame(rows)
