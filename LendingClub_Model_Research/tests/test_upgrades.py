import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from src.data import prepare_dataset, select_features, LEAKAGE_OR_POST_ORIGINATION, ANALYSIS_ONLY
from src.calibration import ProbabilityCalibrator, expected_calibration_error
from src.credit_risk import WoeBinner, basel_retail_k, estimate_lgd, expected_loss_table, vintage_by_quarter
from src.models.registry import build_models


@pytest.fixture
def risk_data():
    rng = np.random.default_rng(1); n = 6000
    x = rng.normal(size=n); cat = rng.choice(list("ABC"), n)
    p = 1 / (1 + np.exp(-(-1.5 + 1.2 * x + (cat == "C") * 0.8)))
    return pd.DataFrame({"x": x, "noise": rng.normal(size=n), "cat": cat}), (rng.random(n) < p).astype(int)


def test_derived_features_use_only_origination_data(synthetic_loans):
    df = synthetic_loans.assign(earliest_cr_line="Jan-2005", installment=300.0)
    out = prepare_dataset(df)
    num, cat = select_features(out)
    assert {"credit_history_years", "loan_to_income", "installment_to_income"} <= set(num)
    assert (out["credit_history_years"] > 0).all()
    assert not (set(num + cat) & (LEAKAGE_OR_POST_ORIGINATION | set(ANALYSIS_ONLY)))


def test_missing_strings_become_nan_not_pd_na(synthetic_loans):
    df = synthetic_loans.copy(); df["home_ownership"] = ["RENT", None, "OWN"] * (len(df) // 3)
    out = prepare_dataset(df)
    assert out["home_ownership"].isna().any() and not any(v is pd.NA for v in out["home_ownership"])


def test_max_issue_year_filters(synthetic_loans):
    out = prepare_dataset(synthetic_loans, max_issue_year=2014)
    assert out.issue_date.dt.year.max() <= 2014


def test_models_do_not_share_preprocessor():
    models = build_models(["a"], ["b"], {"project": {"random_state": 1}, "models": {"random_forest_n_estimators": 10, "include_xgboost": False, "include_lightgbm": False, "include_catboost": False}})
    preps = [id(m.named_steps["preprocess"]) for m in models.values()]
    assert len(set(preps)) == len(preps)


def test_woe_signs_and_iv(risk_data):
    X, y = risk_data
    b = WoeBinner(["x", "noise"], ["cat"]).fit(X, y)
    iv = b.iv_summary().set_index("variable")["iv"]
    assert iv["x"] > 0.3 and iv["noise"] < 0.02
    t = b.table_[b.table_.variable == "x"]
    assert t.sort_values("bad_rate").woe.is_monotonic_decreasing      # bad_rate cao -> WOE thấp
    assert b.transform(X).shape == (len(X), 3)


def test_calibrator_reduces_ece(risk_data):
    X, y = risk_data
    p_raw = np.clip(LogisticRegression().fit(X[["x"]], y).predict_proba(X[["x"]])[:, 1] ** 0.5, 0, 1)   # cố ý lệch
    for method in ("isotonic", "sigmoid"):
        cal = ProbabilityCalibrator(method).fit(p_raw, y)
        assert expected_calibration_error(y, cal.predict(p_raw)) < expected_calibration_error(y, p_raw)


def test_basel_k_properties():
    k = basel_retail_k(np.array([0.0001, 0.02, 0.1, 0.3]), lgd=0.45)
    assert (k > 0).all() and (k < 0.45).all()
    assert basel_retail_k(0.05, 0.9) == pytest.approx(2 * basel_retail_k(0.05, 0.45))   # K tỷ lệ thuận với LGD


def test_lgd_and_expected_loss():
    df = pd.DataFrame({"loan_default": [1, 1, 0, 0], "loan_amnt": [1000.0] * 4, "total_rec_prncp": [200, 400, 1000, 1000], "recoveries": [80, 60, 0, 0], "grade": list("AABB")})
    lgd, _ = estimate_lgd(df)
    assert lgd == pytest.approx(1 - 140 / 1400)
    table, total = expected_loss_table(df, np.array([0.5, 0.5, 0.1, 0.1]), lgd)
    assert total["expected_loss"] == pytest.approx(sum([0.5, 0.5, 0.1, 0.1]) * lgd * 1000)
    assert total["realized_loss"] == pytest.approx(720 + 540)


def test_vintage_by_quarter(synthetic_loans):
    out = vintage_by_quarter(prepare_dataset(synthetic_loans))
    assert out.loans.sum() == len(synthetic_loans) and out.default_rate.between(0, 1).all()


def test_dti_experience_and_delta_features(synthetic_loans):
    from src.data import symlog
    df = synthetic_loans.assign(installment=400.0, emp_length=["< 1 year", "3 years", "10+ years", "n/a"] * (len(synthetic_loans) // 4),
                                revol_bal=5000.0, dti=[10.0, 150.0, -5.0, 36.0] * (len(synthetic_loans) // 4))
    out = prepare_dataset(df)
    num, cat = select_features(out)
    assert {"emp_length_years", "dti_after_loan", "dti_increase", "symlog_disposable_income", "high_dti_flag", "log_annual_inc"} <= set(num)
    assert "emp_length" not in cat
    assert set(out["emp_length_years"].dropna().unique()) == {0.0, 3.0, 10.0}          # "n/a" -> thiếu
    assert out["dti"].isna().sum() > 0 and out["dti"].dropna().between(0, 100).all()   # DTI bất thường -> thiếu
    ok = out.dropna(subset=["dti_after_loan"])
    assert (ok["dti_after_loan"] > ok["dti"]).all() and (ok["dti_increase"] > 0).all()
    assert out.loc[out.dti == 36.0, "high_dti_flag"].eq(1.0).all() and out.loc[out.dti == 10.0, "high_dti_flag"].eq(0.0).all()
    assert symlog(-50) == -symlog(50) and symlog(0) == 0
