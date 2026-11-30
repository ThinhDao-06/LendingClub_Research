"""Thang baseline (baseline ladder): từ mô hình ngây thơ đến mô hình đầy đủ, để chứng minh học máy phức tạp có thực sự đáng giá.

Mỗi bậc thêm một chút thông tin. Nếu mô hình cuối cùng chỉ hơn bậc "chỉ hạng tín dụng" rất ít thì độ phức tạp của nó khó biện minh.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
from sklearn.pipeline import Pipeline
from src.calibration import ProbabilityCalibrator
from src.credit_risk import ks_statistic
from src.features import make_preprocessor


class PriorBaseline:
    """Dự đoán mọi khoản vay bằng tỷ lệ vỡ nợ nền của tập Train."""
    def fit(self, X, y):
        self.rate_ = float(np.mean(y)); return self

    def predict_proba(self, X):
        p = np.full(len(X), self.rate_); return np.column_stack([1 - p, p])


class GradeTableBaseline:
    """Chấm điểm bằng bảng tỷ lệ vỡ nợ lịch sử theo hạng tín dụng (hạng của LendingClub dùng như một scorecard sẵn có)."""
    def fit(self, X, y):
        d = pd.DataFrame({"g": X["grade"].astype(str).to_numpy(), "y": np.asarray(y)})
        self.table_ = d.groupby("g")["y"].mean().to_dict(); self.rate_ = float(d["y"].mean()); return self

    def predict_proba(self, X):
        p = X["grade"].astype(str).map(self.table_).fillna(self.rate_).to_numpy(dtype=float); return np.column_stack([1 - p, p])


def _logit(num, cat):
    return Pipeline([("preprocess", make_preprocessor(num, cat)), ("model", LogisticRegression(max_iter=500, solver="lbfgs"))])


def rank_metrics(y, p):
    y = np.asarray(y); p = np.asarray(p, dtype=float)
    auc = float(roc_auc_score(y, p)) if len(np.unique(p)) > 1 else 0.5
    return {"roc_auc": auc, "gini": 2 * auc - 1, "pr_auc": float(average_precision_score(y, p)), "ks": ks_statistic(y, p) if len(np.unique(p)) > 1 else 0.0,
            "brier": float(brier_score_loss(y, np.clip(p, 0, 1))), "log_loss": float(log_loss(y, np.clip(p, 1e-7, 1 - 1e-7), labels=[0, 1]))}


def run_baseline_ladder(train, valid, test, numeric, categorical, final_model, final_features, final_calibrator=None,
                        full_logistic=None, target="loan_default"):
    have = set(train.columns)
    rungs = [("0. Tỷ lệ nền (không dùng biến nào)", [], PriorBaseline(), None)]
    if "grade" in have:
        rungs.append(("1. Chỉ hạng tín dụng (bảng tỷ lệ lịch sử)", ["grade"], GradeTableBaseline(), None))
    if "int_rate" in have:
        rungs.append(("2. Chỉ lãi suất", ["int_rate"], _logit(["int_rate"], []), None))
    if "dti" in have:
        rungs.append(("3. Chỉ DTI", ["dti"], _logit(["dti"], []), None))
    dti_exp = [c for c in ("dti", "emp_length_years") if c in have]
    if len(dti_exp) == 2:
        rungs.append(("4. DTI + kinh nghiệm làm việc", dti_exp, _logit(dti_exp, []), None))
    if "grade" in have and dti_exp:
        rungs.append(("5. Hạng + DTI + kinh nghiệm", dti_exp + ["grade"], _logit(dti_exp, ["grade"]), None))
    rows = []

    def add(name, cols, model, cal, n_feat=None):
        pv, pt = model.predict_proba(valid[cols] if cols else valid)[:, 1], model.predict_proba(test[cols] if cols else test)[:, 1]
        if cal is not None:
            pv, pt = cal.predict(pv), cal.predict(pt)
        mv, mt = rank_metrics(valid[target], pv), rank_metrics(test[target], pt)
        rows.append({"model": name, "n_features": len(cols) if n_feat is None else n_feat,
                     **{f"valid_{k}": v for k, v in mv.items() if k in ("roc_auc", "pr_auc")}, **{f"test_{k}": v for k, v in mt.items()}})

    for name, cols, model, _ in rungs:
        model.fit(train[cols] if cols else train, train[target]); add(name, cols, model, None)
    allf = numeric + categorical
    if full_logistic is None:
        full_logistic = _logit(numeric, categorical).fit(train[allf], train[target])
    cal_full = ProbabilityCalibrator("sigmoid").fit(full_logistic.predict_proba(valid[allf])[:, 1], valid[target])   # baseline dùng class_weight nên cần hiệu chỉnh để so Brier công bằng
    add("6. Logistic Regression đủ biến (baseline đề cương)", allf, full_logistic, cal_full)
    add("7. Mô hình cuối cùng (đã hiệu chỉnh)", final_features, final_model, final_calibrator)
    out = pd.DataFrame(rows)
    simple = out.iloc[1:-2]                                    # các bậc đơn giản trước Logistic đủ biến
    best_simple = float(simple["test_roc_auc"].max()) if len(simple) else float("nan")
    out["test_auc_gain_vs_best_simple"] = out["test_roc_auc"] - best_simple
    out["test_auc_gain_vs_logistic_full"] = out["test_roc_auc"] - float(out.loc[out["model"].str.startswith("6."), "test_roc_auc"].iloc[0])
    return out
