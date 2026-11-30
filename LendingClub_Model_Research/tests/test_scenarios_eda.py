import numpy as np
import pandas as pd
import pytest
from src.scenarios import make_row, predict_pd, evaluate_scenarios, dti_sweep, risk_level
from src.eda import dti_default_table, grade_dti_matrix, experience_dti_matrix

FEATURES = ["loan_amnt", "term", "int_rate", "installment", "annual_inc", "dti", "grade", "fico_mid", "emp_length_years", "dti_after_loan", "loan_to_income"]
PROFILE = {
    "features": FEATURES, "train_default_rate": 0.2,
    "profile": {"numeric": {c: {"median": m} for c, m in {"loan_amnt": 12000, "int_rate": 13.0, "installment": 400, "annual_inc": 65000, "dti": 18, "fico_mid": 690, "emp_length_years": 5}.items()},
                "categorical": {"term": {"mode": "36", "values": ["36", "60"]}, "grade": {"mode": "B", "values": list("ABCDEFG")}}},
    "by_grade": {"A": {"int_rate": 7.0, "fico_mid": 760.0}, "E": {"int_rate": 20.0, "fico_mid": 665.0}, "C": {"int_rate": 14.0, "fico_mid": 690.0}},
}


class StubModel:
    """PD tăng theo DTI, giảm theo kinh nghiệm và hạng tốt: để kiểm tra đường đi dữ liệu."""
    def predict_proba(self, X):
        z = -3 + 0.05 * X["dti"] - 0.05 * X["emp_length_years"] + 0.1 * X["int_rate"]
        p = 1 / (1 + np.exp(-z.to_numpy(dtype=float)))
        return np.column_stack([1 - p, p])


def test_make_row_propagates_overrides_and_grade():
    row = make_row(FEATURES, PROFILE, {"dti": 40.0, "emp_length_years": 0.0}, "A")
    assert list(row.columns) == FEATURES and len(row) == 1
    assert row["dti"].iloc[0] == 40 and row["emp_length_years"].iloc[0] == 0
    assert row["int_rate"].iloc[0] == 7.0 and row["fico_mid"].iloc[0] == 760 and row["grade"].iloc[0] == "A"
    assert row["dti_after_loan"].iloc[0] > 40                                  # DTI sau khi nhận khoản vay mới
    assert 300 < row["installment"].iloc[0] < 400                              # 12.000$ lãi 7%, 36 tháng
    assert make_row(FEATURES, PROFILE, {}, "E")["int_rate"].iloc[0] == 20.0


def test_scenarios_respond_to_dti_and_experience():
    t = evaluate_scenarios(StubModel(), None, FEATURES, PROFILE, lgd=0.9)
    assert {"scenario", "pd", "pd_grade_baseline", "delta_vs_grade_pp", "risk_level", "expected_loss"} <= set(t.columns)
    a = t.set_index("scenario")
    hi, lo = a.loc[a.index.str.startswith("A2")].iloc[0], a.loc[a.index.str.startswith("A1")].iloc[0]
    assert hi["pd"] > lo["pd"] and hi["delta_vs_grade_pp"] > 0 > lo["delta_vs_grade_pp"]
    assert a.loc[a.index.str.startswith("A3")].iloc[0]["pd"] > hi["pd"]         # DTI cao + ít kinh nghiệm rủi ro hơn
    assert risk_level(0.05, 0.2) == "Thấp" and risk_level(0.6, 0.2) == "Rất cao"


def test_dti_sweep_shape_and_monotonic():
    sw = dti_sweep(StubModel(), None, FEATURES, PROFILE, grades=("A", "E"), experience=(0, 10), dti_values=[0, 20, 40])
    assert len(sw) == 2 * 2 * 3
    for _, g in sw.groupby(["grade", "emp_length_years"]):
        assert g.sort_values("dti")["pd"].is_monotonic_increasing


def test_eda_tables():
    rng = np.random.default_rng(0); n = 6000
    df = pd.DataFrame({"dti": rng.uniform(0, 60, n), "grade": rng.choice(list("ABC"), n), "emp_length_years": rng.integers(0, 11, n).astype(float), "int_rate": 12.0})
    df["loan_default"] = (rng.random(n) < 0.1 + df["dti"] / 200).astype(int)
    t = dti_default_table(df)
    assert t["loans"].sum() == df["dti"].between(0, 100).sum() and t["default_rate"].is_monotonic_increasing is not None
    assert t.iloc[-1]["default_rate"] > t.iloc[0]["default_rate"]
    assert grade_dti_matrix(df).shape[0] == 3 and experience_dti_matrix(df).shape[0] == 5
    assert grade_dti_matrix(df, min_count=10**6).isna().all().all()


def test_optuna_tuning_runs_on_small_data():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from src.tuning import tune_model
    rng = np.random.default_rng(1); X = pd.DataFrame(rng.normal(size=(900, 4)), columns=list("abcd")); y = (rng.random(900) < 1 / (1 + np.exp(-X["a"]))).astype(int)
    pipe = Pipeline([("preprocess", StandardScaler()), ("model", LogisticRegression(max_iter=200))])
    best, meta = tune_model("LogisticRegression", pipe, X, y, "optuna", 3, 3, 0)
    assert meta["method"].startswith("Optuna") and "model__C" in meta["best_params"] and 0 < meta["best_cv_average_precision"] <= 1
    assert best.predict_proba(X).shape == (900, 2)
