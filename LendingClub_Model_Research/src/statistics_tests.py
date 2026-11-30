"""Suy diễn thống kê: hồi quy logit (hệ số, p-value, OR), kiểm định từng biến, VIF."""
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.metrics import roc_auc_score


def logit_inference(df, numeric_cols, target="loan_default", max_rows=150000, seed=42):
    import statsmodels.api as sm
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    d = df if len(df) <= max_rows else df.sample(max_rows, random_state=seed)
    X = d[numeric_cols].apply(pd.to_numeric, errors="coerce")
    X = X.loc[:, X.notna().any()]
    X = X.fillna(X.median())
    X = X.loc[:, X.std() > 0]
    # Bỏ biến cộng tuyến gần hoàn hảo (|r| > 0.95), ví dụ loan_amnt/funded_amnt hoặc fico_range_low/high/mid.
    corr, dropped = X.corr().abs(), []
    for i, ci in enumerate(corr.columns):
        if ci in dropped:
            continue
        for cj in corr.columns[i + 1:]:
            if cj not in dropped and corr.loc[ci, cj] > 0.95:
                dropped.append(cj)
    X = X.drop(columns=dropped)
    Z = (X - X.mean()) / X.std()          # chuẩn hoá: hệ số = ảnh hưởng của +1 độ lệch chuẩn
    Zc = sm.add_constant(Z)
    res = sm.Logit(d[target].to_numpy(), Zc).fit(disp=0, maxiter=200)
    ci = res.conf_int()
    coef = pd.DataFrame({
        "variable": res.params.index, "coefficient": res.params.values, "std_error": res.bse.values,
        "z": res.tvalues.values, "p_value": res.pvalues.values,
        "odds_ratio_per_1sd": np.exp(res.params.values), "or_ci_low": np.exp(ci[0].values), "or_ci_high": np.exp(ci[1].values),
    })
    coef["significant_5pct"] = coef["p_value"] < 0.05
    vif = pd.DataFrame({"variable": Zc.columns[1:], "vif": [variance_inflation_factor(Zc.values, i + 1) for i in range(Z.shape[1])]})
    summary = {"n_obs": int(res.nobs), "pseudo_r2": float(res.prsquared), "log_likelihood": float(res.llf),
               "lr_test_p_value": float(res.llr_pvalue), "dropped_collinear": dropped, "converged": bool(res.mle_retvals.get("converged", True))}
    return coef, vif.sort_values("vif", ascending=False), summary


def univariate_tests(df, numeric_cols, categorical_cols, target="loan_default", max_rows=300000, seed=42):
    d = df if len(df) <= max_rows else df.sample(max_rows, random_state=seed)
    y = d[target].to_numpy(); rows = []
    for c in numeric_cols:
        s = pd.to_numeric(d[c], errors="coerce"); m = s.notna().to_numpy()
        if m.sum() < 100 or s[m].nunique() < 2 or len(np.unique(y[m])) < 2:
            continue
        auc = roc_auc_score(y[m], s[m])
        rows.append({"variable": c, "type": "numeric", "test": "univariate ROC-AUC", "statistic": float(auc),
                     "effect_size": float(abs(auc - 0.5) * 2), "p_value": np.nan})
    for c in categorical_cols:
        s = d[c].astype("object").where(d[c].notna(), "Missing").astype(str)
        tab = pd.crosstab(s, y)
        if tab.shape[0] < 2 or tab.shape[1] < 2:
            continue
        chi2, p, _, _ = chi2_contingency(tab)
        v = float(np.sqrt(chi2 / (tab.values.sum() * (min(tab.shape) - 1))))
        rows.append({"variable": c, "type": "categorical", "test": "chi-square", "statistic": float(chi2), "effect_size": v, "p_value": float(p)})
    return pd.DataFrame(rows).sort_values("effect_size", ascending=False)
