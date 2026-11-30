"""Phân tích chính sách theo DTI: stress test (DTI tăng) và ngưỡng DTI để duyệt hoặc từ chối."""
import numpy as np
import pandas as pd
from src.data import add_derived_features, HIGH_DTI_THRESHOLD
from src.scenarios import predict_pd


def dti_stress_test(model, calibrator, df, features, shifts=(0, 5, 10, 15), lgd=None, max_rows=200000, seed=42):
    """Điều gì xảy ra với PD và tổn thất kỳ vọng của danh mục nếu DTI của mọi khách hàng cùng tăng thêm X điểm %?"""
    d0 = df if len(df) <= max_rows else df.sample(max_rows, random_state=seed)
    d0 = d0.dropna(subset=["dti"])
    rows, by_grade = [], []
    base_pd = None
    for s in shifts:
        d = d0.copy()
        d["dti"] = (d["dti"] + s).clip(upper=100)
        d = add_derived_features(d)
        pdv = predict_pd(model, calibrator, d[features])[1]
        if base_pd is None:
            base_pd = pdv.mean()
        row = {"dti_shift_pp": s, "mean_dti": float(d["dti"].mean()), "share_dti_ge_36": float((d["dti"] >= HIGH_DTI_THRESHOLD).mean()),
               "mean_pd": float(pdv.mean()), "delta_pd_pp": float(100 * (pdv.mean() - base_pd))}
        if lgd is not None and "loan_amnt" in d.columns:
            row["expected_loss_rate"] = float((pdv * lgd * d["loan_amnt"].to_numpy()).sum() / d["loan_amnt"].sum())
        rows.append(row)
        if "grade" in d.columns:
            g = pd.DataFrame({"grade": d["grade"].to_numpy(), "pd": pdv}).groupby("grade")["pd"].mean().reset_index()
            by_grade.append(g.assign(dti_shift_pp=s))
    return pd.DataFrame(rows), (pd.concat(by_grade, ignore_index=True) if by_grade else pd.DataFrame())


def dti_cutoff_policy(df, target="loan_default", cutoffs=range(15, 56, 5)):
    """Nếu từ chối mọi hồ sơ có DTI >= ngưỡng thì giữ lại bao nhiêu khoản vay và chặn được bao nhiêu khoản xấu? (chỉ DTI, chưa xét biến khác)"""
    d = df.dropna(subset=["dti"]); y = d[target].to_numpy(); total_bad = max(int(y.sum()), 1); rows = []
    for c in cutoffs:
        ok = (d["dti"] < c).to_numpy()
        rows.append({"dti_cutoff": c, "approved_share": float(ok.mean()), "approved_default_rate": float(y[ok].mean()) if ok.any() else np.nan,
                     "rejected_default_rate": float(y[~ok].mean()) if (~ok).any() else np.nan, "defaults_rejected_share": float(y[~ok].sum() / total_bad)})
    out = pd.DataFrame(rows); out["lift_rejected_vs_approved"] = out["rejected_default_rate"] / out["approved_default_rate"]
    return out
