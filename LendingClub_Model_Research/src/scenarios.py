"""Kịch bản what-if: thay đổi DTI, kinh nghiệm làm việc, hạng tín dụng... và xem xác suất vỡ nợ (PD) thay đổi ra sao.

Dùng chung cho phân tích (run_analysis) và ứng dụng. Các biến không được chỉ định lấy giá trị trung vị/phổ biến của tập Train;
khi chọn hạng (grade), lãi suất và điểm FICO lấy theo trung vị của hạng đó trong tập Train để kịch bản nhất quán.
LƯU Ý: đây là mối liên hệ mà mô hình học được từ dữ liệu quan sát, không phải bằng chứng nhân quả.
"""
import numpy as np
import pandas as pd
from src.data import add_derived_features

DEFAULT_SCENARIOS = [
    {"name": "A1 · Hạng A, DTI thấp, làm việc lâu năm", "grade": "A", "dti": 8, "emp_length_years": 10},
    {"name": "A2 · Hạng A nhưng DTI cao", "grade": "A", "dti": 40, "emp_length_years": 10},
    {"name": "A3 · Hạng A, DTI cao, mới đi làm (< 1 năm)", "grade": "A", "dti": 40, "emp_length_years": 0},
    {"name": "A4 · Hạng A, DTI thấp nhưng mới đi làm", "grade": "A", "dti": 8, "emp_length_years": 0},
    {"name": "A5 · Hạng A nhưng vay lớn so với thu nhập", "grade": "A", "dti": 25, "emp_length_years": 5, "loan_amnt": 35000, "annual_inc": 45000},
    {"name": "C1 · Hạng C, DTI trung bình, 3 năm kinh nghiệm", "grade": "C", "dti": 20, "emp_length_years": 3},
    {"name": "D1 · Hạng D nhưng DTI rất thấp, làm việc lâu năm", "grade": "D", "dti": 5, "emp_length_years": 10},
    {"name": "E1 · Hạng E, DTI cao, 1 năm kinh nghiệm", "grade": "E", "dti": 35, "emp_length_years": 1},
    {"name": "G1 · Hạng G, DTI rất cao, mới đi làm", "grade": "G", "dti": 45, "emp_length_years": 0},
]
GRADE_LINKED = ("int_rate", "fico_mid")      # biến gắn chặt với hạng tín dụng


def installment(amount, rate_pct, months):
    r = rate_pct / 1200
    return amount / months if r == 0 else amount * r / (1 - (1 + r) ** -months)


def make_row(features, profile_json, overrides=None, grade=None):
    """Tạo 1 dòng đầu vào đầy đủ feature từ hồ sơ trung bình + hạng + các giá trị ghi đè."""
    P = profile_json["profile"]
    row = {c: v["median"] for c, v in P["numeric"].items()}
    row.update({c: v["mode"] for c, v in P["categorical"].items()})
    if grade is not None and "grade" in features:
        row["grade"] = grade
        for k, v in profile_json.get("by_grade", {}).get(grade, {}).items():
            if k in GRADE_LINKED:
                row[k] = v
        if "sub_grade" in features and f"{grade}3" in P["categorical"].get("sub_grade", {}).get("values", [f"{grade}3"]):
            row["sub_grade"] = f"{grade}3"
    row.update(overrides or {})
    if "fico_mid" in row:
        row["fico_range_low"], row["fico_range_high"] = row["fico_mid"] - 2, row["fico_mid"] + 2
    if "loan_amnt" in row:
        row["funded_amnt"] = row["funded_amnt_inv"] = row["loan_amnt"]
    if "installment" not in (overrides or {}) and {"loan_amnt", "int_rate"} <= set(row):
        row["installment"] = installment(row["loan_amnt"], row["int_rate"], float(row.get("term", 36)))
    df = add_derived_features(pd.DataFrame([row]))
    return df.reindex(columns=features)


def predict_pd(model, calibrator, X):
    raw = np.asarray(model.predict_proba(X)[:, 1], dtype=float)
    return raw, (np.asarray(calibrator.predict(raw), dtype=float) if calibrator is not None else raw)


def risk_level(pd_, base_rate):
    """Mức rủi ro tương đối so với tỷ lệ vỡ nợ trung bình của tập Train."""
    r = pd_ / max(base_rate, 1e-9)
    return "Thấp" if r < 0.5 else "Dưới trung bình" if r < 1.0 else "Trên trung bình" if r < 1.5 else "Cao" if r < 2.5 else "Rất cao"


def evaluate_scenarios(model, calibrator, features, profile_json, scenarios=None, lgd=None):
    base_rate = profile_json.get("train_default_rate", 0.2)
    grades = set(profile_json["profile"]["categorical"].get("grade", {}).get("values", []))
    rows = []
    for sc in (scenarios or DEFAULT_SCENARIOS):
        g = sc.get("grade")
        if g is not None and grades and g not in grades:
            continue
        over = {k: v for k, v in sc.items() if k not in ("name", "grade", "description")}
        X = make_row(features, profile_json, over, g)
        Xb = make_row(features, profile_json, {}, g)
        pd_ = float(predict_pd(model, calibrator, X)[1][0]); pd_g = float(predict_pd(model, calibrator, Xb)[1][0])
        amt = float(X["loan_amnt"].iloc[0]) if "loan_amnt" in X else np.nan
        rows.append({"scenario": sc["name"], "grade": g, "dti": float(X["dti"].iloc[0]) if "dti" in X else np.nan,
                     "emp_length_years": float(X["emp_length_years"].iloc[0]) if "emp_length_years" in X else np.nan,
                     "loan_amnt": amt, "annual_inc": float(X["annual_inc"].iloc[0]) if "annual_inc" in X else np.nan,
                     "pd": pd_, "pd_grade_baseline": pd_g, "delta_vs_grade_pp": 100 * (pd_ - pd_g),
                     "ratio_vs_portfolio": pd_ / max(base_rate, 1e-9), "risk_level": risk_level(pd_, base_rate),
                     "expected_loss": pd_ * lgd * amt if lgd is not None else np.nan})
    return pd.DataFrame(rows)


def dti_sweep(model, calibrator, features, profile_json, grades=("A", "C", "E"), experience=(0, 3, 10), dti_values=None):
    """PD theo DTI cho từng hạng và mức kinh nghiệm (các biến còn lại giữ ở mức điển hình của hạng)."""
    dti_values = np.arange(0, 60.1, 2.5) if dti_values is None else dti_values
    avail = set(profile_json["profile"]["categorical"].get("grade", {}).get("values", grades))
    meta, rows = [], []
    for g in [g for g in grades if g in avail]:
        for e in experience:
            for d in dti_values:
                meta.append((g, e, float(d))); rows.append(make_row(features, profile_json, {"dti": float(d), "emp_length_years": float(e)}, g))
    X = pd.concat(rows, ignore_index=True)
    raw, cal = predict_pd(model, calibrator, X)
    return pd.DataFrame(meta, columns=["grade", "emp_length_years", "dti"]).assign(pd_raw=raw, pd=cal)
