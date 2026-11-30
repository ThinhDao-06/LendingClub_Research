from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay, ConfusionMatrixDisplay
from sklearn.calibration import CalibrationDisplay
from sklearn.inspection import permutation_importance

def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)

def plot_evaluation(y, probs, thresholds, outdir):
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, p in probs.items(): RocCurveDisplay.from_predictions(y, p, name=name, ax=ax)
    ax.set_title("ROC curves – Test set"); fig.tight_layout(); fig.savefig(outdir/"roc_curves_test.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, p in probs.items(): PrecisionRecallDisplay.from_predictions(y, p, name=name, ax=ax)
    ax.set_title("Precision–Recall curves – Test set"); fig.tight_layout(); fig.savefig(outdir/"pr_curves_test.png", dpi=160); plt.close(fig)
    best = max(probs, key=lambda k: thresholds[k]["validation_average_precision"])
    fig, ax = plt.subplots(figsize=(7, 6))
    CalibrationDisplay.from_predictions(y, probs[best], n_bins=10, ax=ax)
    ax.set_title(f"Calibration – {best}"); fig.tight_layout(); fig.savefig(outdir/"calibration_best_test.png", dpi=160); plt.close(fig)
    pred = (probs[best] >= thresholds[best]["threshold"]).astype(int)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(y, pred, display_labels=["Fully Paid", "Charged Off"], ax=ax, cmap="Blues")
    ax.set_title(f"Confusion matrix – {best}"); fig.tight_layout(); fig.savefig(outdir/"confusion_matrix_best_test.png", dpi=160); plt.close(fig)

def save_permutation_importance(model, X, y, path, max_rows=5000, random_state=42):
    if len(X) > max_rows:
        sample = np.random.default_rng(random_state).choice(len(X), max_rows, replace=False)
        X, y = X.iloc[sample], y.iloc[sample]
    result = permutation_importance(model, X, y, n_repeats=3, random_state=random_state, scoring="average_precision", n_jobs=1)
    imp = pd.DataFrame({"feature": X.columns, "importance_mean": result.importances_mean, "importance_std": result.importances_std}).sort_values("importance_mean", ascending=False)
    Path(path).parent.mkdir(parents=True, exist_ok=True); imp.to_csv(path, index=False)
    return imp


def save_training_curves(histories, json_path, fig_path):
    """histories: {"DeepNet (mặc định)": history_, ...}. Lưu JSON và biểu đồ loss (và ROC-AUC nếu có) theo epoch."""
    histories = {k: v for k, v in histories.items() if v}
    if not histories:
        return
    save_json(histories, json_path)
    fig, axes = plt.subplots(1, len(histories), figsize=(6.2 * len(histories), 4.4), squeeze=False)
    for ax, (name, h) in zip(axes[0], histories.items()):
        ax.plot(h["epoch"], h["train_loss"], marker="o", label="Train loss")
        ax.plot(h["epoch"], h["val_loss"], marker="o", label="Validation loss (nội bộ)")
        ax.axvline(h["best_epoch"], color="k", ls="--", lw=1, label=f"Epoch tốt nhất = {h['best_epoch']}")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Log-loss"); ax.set_title(name)
        if h.get("val_roc_auc"):
            ax2 = ax.twinx(); ax2.plot(h["epoch"], h["val_roc_auc"], color="green", ls=":", marker="s", ms=3, label="Validation ROC-AUC"); ax2.set_ylabel("ROC-AUC")
        ax.legend(loc="upper right")
    Path(fig_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(fig_path, dpi=150); plt.close(fig)
