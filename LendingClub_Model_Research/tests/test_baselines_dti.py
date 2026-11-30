import numpy as np
import pandas as pd
from src.baselines import run_baseline_ladder, GradeTableBaseline, PriorBaseline
from src.dti_policy import dti_stress_test, dti_cutoff_policy
from src.scenarios import make_row


def _frames(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"grade": rng.choice(list("ABCDE"), n), "dti": np.clip(rng.normal(18, 9, n), 0, 60), "emp_length_years": rng.integers(0, 11, n).astype(float),
                      "int_rate": rng.uniform(6, 26, n), "annual_inc": rng.lognormal(11, 0.4, n), "loan_amnt": rng.integers(2000, 30000, n).astype(float), "installment": rng.uniform(100, 800, n)})
    z = -2.2 + 0.4 * d["grade"].map({"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}) + 0.03 * (d["dti"] - 18) - 0.03 * d["emp_length_years"]
    d["loan_default"] = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return d.iloc[:3600].reset_index(drop=True), d.iloc[3600:4800].reset_index(drop=True), d.iloc[4800:].reset_index(drop=True)


def test_baseline_ladder_orders_models_sensibly():
    tr, va, te = _frames()
    num, cat = ["dti", "emp_length_years", "int_rate", "annual_inc"], ["grade"]
    from src.baselines import _logit
    final = _logit(num, cat).fit(tr[num + cat], tr["loan_default"])
    t = run_baseline_ladder(tr, va, te, num, cat, final, num + cat, None, None, "loan_default")
    assert t["model"].iloc[0].startswith("0.") and t["model"].iloc[-1].startswith("7.")
    assert abs(t.iloc[0]["test_roc_auc"] - 0.5) < 1e-9                       # tỷ lệ nền: AUC = 0,5
    auc = t.set_index(t["model"].str[0])["test_roc_auc"]
    assert auc["1"] > 0.55 and auc["5"] > auc["3"] and auc["7"] >= auc["1"]   # thêm thông tin thì xếp hạng tốt hơn
    assert {"test_auc_gain_vs_best_simple", "test_ks", "test_brier"} <= set(t.columns)


def test_grade_table_and_prior():
    tr, _, te = _frames()
    p = GradeTableBaseline().fit(tr[["grade"]], tr["loan_default"]).predict_proba(te[["grade"]])[:, 1]
    assert p[te["grade"] == "E"].mean() > p[te["grade"] == "A"].mean()
    assert np.allclose(PriorBaseline().fit(tr, tr["loan_default"]).predict_proba(te)[:, 1], tr["loan_default"].mean())


class _Stub:
    def predict_proba(self, X):
        z = -3 + 0.05 * X["dti"].to_numpy(dtype=float); p = 1 / (1 + np.exp(-z)); return np.column_stack([1 - p, p])


def test_dti_stress_test_monotonic_and_cutoff_policy():
    _, _, te = _frames()
    st, by_g = dti_stress_test(_Stub(), None, te, ["dti"], shifts=(0, 5, 10), lgd=0.9)
    assert list(st["dti_shift_pp"]) == [0, 5, 10] and st["mean_pd"].is_monotonic_increasing and st.loc[0, "delta_pd_pp"] == 0
    assert st["share_dti_ge_36"].is_monotonic_increasing and "expected_loss_rate" in st and set(by_g["grade"]) == set("ABCDE")
    pol = dti_cutoff_policy(te)
    assert pol["approved_share"].is_monotonic_increasing and (pol["lift_rejected_vs_approved"].dropna() > 1).all()
