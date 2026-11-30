import numpy as np
import pandas as pd
import pytest
from src.external import load_external, align_features, psi_numeric, psi_categorical, psi_status, feature_psi, validate_external


def test_psi_detects_shift():
    rng = np.random.default_rng(0); a = pd.Series(rng.normal(0, 1, 20000))
    assert psi_numeric(a, pd.Series(rng.normal(0, 1, 20000))) < 0.05
    assert psi_numeric(a, pd.Series(rng.normal(1.5, 1, 20000))) > 0.25
    c1 = pd.Series(rng.choice(list("AB"), 5000, p=[0.5, 0.5])); c2 = pd.Series(rng.choice(list("AB"), 5000, p=[0.9, 0.1]))
    assert psi_categorical(c1, c2) > 0.25 and psi_categorical(c1, c1) < 1e-6
    assert [psi_status(v) for v in (0.05, 0.15, 0.4)] == ["ổn định", "cần theo dõi", "lệch lớn"]


def test_load_external_maps_columns_and_transforms(tmp_path):
    p = tmp_path / "ext.csv"
    pd.DataFrame({"LoanStatus": ["Completed", "Defaulted", "Current", "Chargedoff"], "Orig": ["2018-03-01", "2018-04-01", "2018-05-01", "2018-06-01"],
                  "Amt": [5000, 8000, 3000, 9000], "Dti": [0.2, 0.45, 0.1, 0.3], "EmpMonths": [30, 500, 12, 0], "MonthlyInc": [4000, 5000, 3000, 6000]}).to_csv(p, index=False)
    entry = {"path": str(p), "date_format": "%Y-%m-%d", "column_map": {"LoanStatus": "loan_status", "Orig": "issue_d", "Amt": "loan_amnt", "Dti": "dti", "EmpMonths": "emp_length", "MonthlyInc": "annual_inc"},
             "status_map": {"Completed": 0, "Defaulted": 1, "Chargedoff": 1},
             "transforms": {"dti": {"multiply": 100}, "emp_length": {"multiply": 1 / 12, "clip": [0, 10]}, "annual_inc": {"multiply": 12}}}
    df = load_external(entry)
    assert len(df) == 3 and sorted(df["loan_default"]) == [0, 1, 1]               # dòng "Current" bị loại
    assert df["dti"].max() == pytest.approx(45) and df["annual_inc"].max() == 72000
    assert df["emp_length_years"].max() <= 10 and df["emp_length_years"].min() >= 0


def test_align_features_adds_missing_columns_with_right_dtype():
    df = pd.DataFrame({"a": [1.0, 2.0], "grade": ["A", "B"]})
    out, missing, cov = align_features(df, ["a", "b", "grade", "purpose"], ["grade", "purpose"])
    assert missing == ["b", "purpose"] and cov == 0.5 and out["purpose"].dtype == object and out["b"].isna().all()


def test_validate_external_returns_metrics_and_tables():
    rng = np.random.default_rng(1); n = 3000
    df = pd.DataFrame({"x": rng.normal(size=n), "issue_date": pd.date_range("2018-01-01", periods=n, freq="8h")})
    df["loan_default"] = (rng.random(n) < 1 / (1 + np.exp(-df["x"] - 1))).astype(int)

    class Stub:
        def predict_proba(self, X):
            p = 1 / (1 + np.exp(-(X["x"].to_numpy(dtype=float) + 1))); return np.column_stack([1 - p, p])
    res, tables = validate_external(df, Stub(), ["x", "y"], [], 0.3, None, df.assign(y=0.0), ["x"], {"roc_auc": 0.7, "pr_auc_average_precision": 0.4})
    assert res["missing_features"] == ["y"] and res["feature_coverage"] == 0.5 and res["metrics"]["roc_auc"] > 0.6
    assert "roc_auc_drop_vs_internal" in res and "score_psi" in res
    assert {"calibration_deciles", "metrics_by_quarter", "feature_psi"} <= set(tables)
