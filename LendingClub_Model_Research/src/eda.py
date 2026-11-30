"""EDA vai trò của DTI (tỷ lệ nợ trên thu nhập) và kinh nghiệm làm việc đối với khả năng vỡ nợ."""
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

DTI_BANDS = [0, 10, 15, 20, 25, 30, 35, 40, 50, 100.0001]
DTI_COARSE = [0, 10, 20, 30, 40, 100.0001]
EXP_BANDS = [-0.1, 0.9, 2.9, 5.9, 9.9, 10.1]
EXP_LABELS = ["< 1 năm", "1–2 năm", "3–5 năm", "6–9 năm", "≥ 10 năm"]


def _labels(bins):
    return [f"{int(a)}–{int(b)}" if b < 100 else f"{int(a)}+" for a, b in zip(bins[:-1], bins[1:])]


def dti_default_table(df, target="loan_default"):
    d = df.dropna(subset=["dti"]).assign(band=lambda x: pd.cut(x["dti"], DTI_BANDS, labels=_labels(DTI_BANDS), right=False))
    g = d.groupby("band", observed=True)
    out = g[target].agg(loans="count", default_rate="mean")
    if "int_rate" in d.columns:
        out["avg_int_rate"] = g["int_rate"].mean()
    return out.reset_index().rename(columns={"band": "dti_band"})


def _matrix(df, row_col, row_bins, row_labels, target, min_count):
    d = df.dropna(subset=["dti", row_col]).copy()
    d["dti_band"] = pd.cut(d["dti"], DTI_COARSE, labels=_labels(DTI_COARSE), right=False)
    if row_bins is not None:
        d[row_col] = pd.cut(d[row_col], row_bins, labels=row_labels)
    g = d.groupby([row_col, "dti_band"], observed=True)[target].agg(["mean", "count"]).reset_index()
    g.loc[g["count"] < min_count, "mean"] = np.nan
    return g.pivot(index=row_col, columns="dti_band", values="mean")


def grade_dti_matrix(df, target="loan_default", min_count=200):
    return _matrix(df, "grade", None, None, target, min_count) if "grade" in df.columns else pd.DataFrame()


def experience_dti_matrix(df, target="loan_default", min_count=200):
    return _matrix(df, "emp_length_years", EXP_BANDS, EXP_LABELS, target, min_count) if "emp_length_years" in df.columns else pd.DataFrame()


def correlations(df, numeric_cols, target="loan_default", max_rows=300000, seed=42):
    d = df if len(df) <= max_rows else df.sample(max_rows, random_state=seed)
    y = d[target].to_numpy(); rows = []
    for c in numeric_cols:
        x = pd.to_numeric(d[c], errors="coerce"); m = x.notna().to_numpy()
        if m.sum() < 100 or x[m].nunique() < 2:
            continue
        rp, pp = pearsonr(x[m], y[m]); rs, ps = spearmanr(x[m], y[m])
        rows.append({"variable": c, "pearson_r": float(rp), "pearson_p": float(pp), "spearman_rho": float(rs), "spearman_p": float(ps), "n": int(m.sum())})
    return pd.DataFrame(rows).sort_values("spearman_rho", key=lambda s: s.abs(), ascending=False)
