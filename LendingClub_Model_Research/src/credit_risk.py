"""Phân tích rủi ro tín dụng: WOE/IV + scorecard, vintage, LGD và Expected Loss theo khung Basel."""
import numpy as np
import pandas as pd
from scipy.stats import norm, ks_2samp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score


# ----------------------------------------------------------------- WOE / IV
def iv_strength(iv):
    if iv < 0.02: return "không có giá trị"
    if iv < 0.1: return "yếu"
    if iv < 0.3: return "trung bình"
    if iv < 0.5: return "mạnh"
    return "rất mạnh (cần kiểm tra leakage)"


class WoeBinner:
    """Chia bin theo phân vị (biến số) hoặc theo nhóm (biến phân loại), tính WOE = ln(%good / %bad)."""

    def __init__(self, numeric_cols, categorical_cols, n_bins=8, smoothing=0.5, min_cat_frac=0.02):
        self.numeric_cols, self.categorical_cols = list(numeric_cols), list(categorical_cols)
        self.n_bins, self.smoothing, self.min_cat_frac = n_bins, smoothing, min_cat_frac

    # --- helpers
    @staticmethod
    def _num_codes(s, edges):
        s = pd.to_numeric(s, errors="coerce")
        codes = np.searchsorted(edges, s.to_numpy(dtype=float), side="right")
        return pd.Series(np.where(s.isna(), -1, codes), index=s.index)

    @staticmethod
    def _num_label(code, edges):
        if code == -1: return "Missing"
        if len(edges) == 0: return "All"
        if code == 0: return f"< {edges[0]:.4g}"
        if code == len(edges): return f">= {edges[-1]:.4g}"
        return f"[{edges[code - 1]:.4g}, {edges[code]:.4g})"

    def _cat_codes(self, s, col):
        s = s.astype("object").where(s.notna(), "Missing").astype(str)
        return s.where(s.isin(self.cat_keep_[col]), "Other")

    def _woe(self, codes, y, good_total, bad_total):
        g = pd.DataFrame({"bin": codes.to_numpy(), "bad": y}).groupby("bin")["bad"].agg(["count", "sum"])
        bad = g["sum"].astype(float); good = g["count"] - bad; k = len(g)
        pct_good = (good + self.smoothing) / (good_total + self.smoothing * k)
        pct_bad = (bad + self.smoothing) / (bad_total + self.smoothing * k)
        woe = np.log(pct_good / pct_bad)
        return pd.DataFrame({"count": g["count"], "bad_rate": bad / g["count"], "woe": woe, "iv": (pct_good - pct_bad) * woe})

    # --- API
    def fit(self, X, y):
        y = np.asarray(y).astype(int)
        good_total, bad_total = float((y == 0).sum()), float((y == 1).sum())
        self.edges_, self.cat_keep_, self.woe_, self.label_, tables = {}, {}, {}, {}, []
        for c in self.numeric_cols:
            s = pd.to_numeric(X[c], errors="coerce")
            edges = np.unique(np.nanquantile(s, np.linspace(0, 1, self.n_bins + 1)[1:-1])) if s.notna().any() else np.array([])
            self.edges_[c] = edges
            t = self._woe(self._num_codes(s, edges), y, good_total, bad_total)
            self.woe_[c] = t["woe"].to_dict()
            self.label_[c] = {k: self._num_label(k, edges) for k in t.index}
            tables.append(t.assign(variable=c, bin=[self.label_[c][k] for k in t.index]))
        for c in self.categorical_cols:
            s = X[c].astype("object").where(X[c].notna(), "Missing").astype(str)
            freq = s.value_counts(normalize=True)
            self.cat_keep_[c] = set(freq[freq >= self.min_cat_frac].index)
            t = self._woe(self._cat_codes(X[c], c), y, good_total, bad_total)
            self.woe_[c] = t["woe"].to_dict()
            self.label_[c] = {k: str(k) for k in t.index}
            tables.append(t.assign(variable=c, bin=[str(k) for k in t.index]))
        self.table_ = pd.concat(tables).reset_index(drop=True)[["variable", "bin", "count", "bad_rate", "woe", "iv"]]
        return self

    def iv_summary(self):
        iv = self.table_.groupby("variable")["iv"].sum().sort_values(ascending=False).rename("iv").reset_index()
        iv["strength"] = iv["iv"].map(iv_strength)
        return iv

    def transform(self, X, columns=None):
        cols = columns or (self.numeric_cols + self.categorical_cols)
        out = {}
        for c in cols:
            if c in self.edges_:
                codes = self._num_codes(X[c], self.edges_[c])
            else:
                codes = self._cat_codes(X[c], c)
            out[c] = codes.map(self.woe_[c]).fillna(0.0).to_numpy()
        return pd.DataFrame(out, index=X.index)


def ks_statistic(y, score):
    y = np.asarray(y); score = np.asarray(score)
    return float(ks_2samp(score[y == 1], score[y == 0]).statistic)


def build_scorecard(binner, X_train, y_train, X_test, y_test, min_iv=0.02, max_vars=15, C=1.0,
                    base_score=600, base_odds=50, pdo=20, max_corr=0.85):
    """Logistic trên WOE -> điểm tín dụng. Điểm cao = rủi ro thấp (odds good/bad)."""
    summary = binner.iv_summary()
    candidates = summary[summary["iv"] >= min_iv]["variable"].tolist()
    if not candidates:
        raise ValueError("Không có biến nào đạt IV tối thiểu.")
    # Bỏ biến có WOE tương quan cao với biến đã chọn (vd. grade/sub_grade/int_rate, fico_low/high/mid).
    W_all = binner.transform(X_train, candidates); chosen, dropped = [], []
    for v in candidates:
        if len(chosen) >= max_vars:
            break
        corr = [abs(np.nan_to_num(np.corrcoef(W_all[v], W_all[k])[0, 1], nan=0.0)) for k in chosen]
        (dropped if corr and max(corr) >= max_corr else chosen).append(v)
    Wtr, Wte = binner.transform(X_train, chosen), binner.transform(X_test, chosen)
    lr = LogisticRegression(C=C, max_iter=1000).fit(Wtr, y_train)
    pd_test = lr.predict_proba(Wte)[:, 1]
    factor = pdo / np.log(2); offset = base_score - factor * np.log(base_odds)
    n = len(chosen); rows = []
    for coef, var in zip(lr.coef_[0], chosen):
        for code, woe in binner.woe_[var].items():
            points = -(coef * woe + lr.intercept_[0] / n) * factor + offset / n
            rows.append({"variable": var, "bin": binner.label_[var][code], "woe": woe, "coefficient": coef, "points": points})
    card = pd.DataFrame(rows)
    scores = offset - factor * lr.decision_function(Wte)
    metrics = {
        "variables": chosen, "n_variables": n, "dropped_for_collinearity": dropped,
        "test_roc_auc": float(roc_auc_score(y_test, pd_test)),
        "test_average_precision": float(average_precision_score(y_test, pd_test)),
        "test_ks": ks_statistic(y_test, pd_test), "test_gini": float(2 * roc_auc_score(y_test, pd_test) - 1),
        "score_min": float(scores.min()), "score_max": float(scores.max()), "score_mean": float(scores.mean()),
        "scaling": {"base_score": base_score, "base_odds_good_to_bad": base_odds, "pdo": pdo},
    }
    return card, metrics, scores


# ----------------------------------------------------------------- Vintage
def vintage_by_quarter(df, date_col="issue_date", target="loan_default"):
    q = df[date_col].dt.to_period("Q").astype(str)
    g = df.assign(vintage=q).groupby("vintage")
    out = g[target].agg(loans="count", default_rate="mean")
    if "int_rate" in df.columns:
        out["avg_int_rate"] = g["int_rate"].mean()
    return out.reset_index()


def vintage_curves(df, date_col="issue_date", target="loan_default", max_mob=60):
    """Tỷ lệ vỡ nợ lũy kế theo tháng kể từ ngày cấp vay (MOB), theo năm cấp.

    Gần đúng: thời điểm vỡ nợ lấy theo last_pymnt_d của khoản Charged Off (thực tế charge-off xảy ra sau đó vài tháng).
    """
    if "last_pymnt_d" not in df.columns:
        return pd.DataFrame()
    last = pd.to_datetime(df["last_pymnt_d"], format="mixed", errors="coerce")
    mob = ((last.dt.year - df[date_col].dt.year) * 12 + (last.dt.month - df[date_col].dt.month))
    d = pd.DataFrame({"cohort": df[date_col].dt.year, "bad": df[target].to_numpy(), "mob": mob.to_numpy()})
    rows = []
    for cohort, part in d.groupby("cohort"):
        size = len(part); bad_mob = part.loc[(part.bad == 1) & part.mob.notna(), "mob"]
        for k in range(0, max_mob + 1):
            rows.append({"cohort": int(cohort), "mob": k, "cumulative_default_rate": float((bad_mob <= k).sum() / size)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- LGD / Expected Loss / Basel
def estimate_lgd(df, target="loan_default", fallback=0.85):
    needed = {"loan_amnt", "total_rec_prncp", "recoveries"}
    if not needed.issubset(df.columns):
        return float(fallback), "fallback (thiếu cột recoveries/total_rec_prncp)"
    bad = df[df[target] == 1]
    ead = (bad["loan_amnt"] - bad["total_rec_prncp"]).clip(lower=0).sum()
    if ead <= 0:
        return float(fallback), "fallback (EAD khi vỡ nợ bằng 0)"
    return float(np.clip(1 - bad["recoveries"].fillna(0).sum() / ead, 0, 1)), "ước lượng từ các khoản Charged Off của tập Train"


def basel_retail_k(pd_, lgd, confidence=0.999, pd_floor=0.0003):
    """Yêu cầu vốn K (phần tổn thất bất ngờ) theo công thức IRB cho 'other retail' (Basel II)."""
    pd_ = np.clip(np.asarray(pd_, dtype=float), pd_floor, 0.9999)
    w = (1 - np.exp(-35 * pd_)) / (1 - np.exp(-35))
    r = 0.03 * w + 0.16 * (1 - w)
    k = lgd * (norm.cdf((norm.ppf(pd_) + np.sqrt(r) * norm.ppf(confidence)) / np.sqrt(1 - r)) - pd_)
    return np.clip(k, 0, None)


def expected_loss_table(test, pd_cal, lgd, group_col="grade", target="loan_default"):
    d = test.assign(pd=np.asarray(pd_cal), ead=test["loan_amnt"].astype(float))
    d["expected_loss"] = d["pd"] * lgd * d["ead"]
    d["capital_k"] = basel_retail_k(d["pd"], lgd) * d["ead"]
    if {"total_rec_prncp", "recoveries"}.issubset(d.columns):
        d["realized_loss"] = np.where(d[target] == 1, (d["ead"] - d["total_rec_prncp"].fillna(0) - d["recoveries"].fillna(0)).clip(lower=0), 0.0)
    if group_col not in d.columns:
        d[group_col] = "Tất cả"
    agg = {"loans": (target, "count"), "avg_pd": ("pd", "mean"), "observed_default_rate": (target, "mean"),
           "ead": ("ead", "sum"), "expected_loss": ("expected_loss", "sum"), "capital_requirement": ("capital_k", "sum")}
    if "realized_loss" in d.columns:
        agg["realized_loss"] = ("realized_loss", "sum")
    t = d.groupby(group_col).agg(**agg).reset_index().rename(columns={group_col: "group"})
    total = {c: t[c].sum() for c in ["loans", "ead", "expected_loss", "capital_requirement"] + (["realized_loss"] if "realized_loss" in t else [])}
    t["expected_loss_rate"] = t["expected_loss"] / t["ead"]
    if "realized_loss" in t:
        t["realized_loss_rate"] = t["realized_loss"] / t["ead"]
    total["expected_loss_rate"] = total["expected_loss"] / total["ead"]
    total["capital_rate"] = total["capital_requirement"] / total["ead"]
    if "realized_loss" in total:
        total["realized_loss_rate"] = total["realized_loss"] / total["ead"]
    return t, {k: float(v) for k, v in total.items()}


# ----------------------------------------------------------------- Chiến lược duyệt vay
def approval_strategy(y, pd_, loan_amnt=None, lgd=None, rates=None):
    """Nếu chỉ duyệt q% hồ sơ có PD thấp nhất thì tỷ lệ vỡ nợ của nhóm được duyệt là bao nhiêu và chặn được bao nhiêu khoản xấu?"""
    y = np.asarray(y).astype(int); pd_ = np.asarray(pd_, dtype=float)
    order = np.argsort(pd_, kind="stable"); y, pd_ = y[order], pd_[order]
    amt = None if loan_amnt is None else np.asarray(loan_amnt, dtype=float)[order]
    n, total_bad = len(y), max(int(y.sum()), 1)
    rows = []
    for q in (np.round(np.arange(0.30, 1.0001, 0.05), 2) if rates is None else rates):
        k = max(int(round(q * n)), 1)
        row = {"approval_rate": float(q), "approved_loans": k, "approved_default_rate": float(y[:k].mean()),
               "rejected_default_rate": float(y[k:].mean()) if k < n else np.nan,
               "defaults_rejected_share": float(1 - y[:k].sum() / total_bad), "max_approved_pd": float(pd_[k - 1])}
        if amt is not None and lgd is not None:
            row["approved_expected_loss_rate"] = float((pd_[:k] * lgd * amt[:k]).sum() / amt[:k].sum())
        rows.append(row)
    return pd.DataFrame(rows)
