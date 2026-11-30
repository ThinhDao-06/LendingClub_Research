"""Sinh dữ liệu GIẢ LẬP có định dạng giống LendingClub, CHỈ để kiểm tra pipeline chạy được (smoke test).
Kết quả chạy trên file này KHÔNG phải kết quả nghiên cứu và không được đưa vào báo cáo.

    python scripts/04_make_smoke_data.py --rows 40000 --out data/raw/smoke_test_synthetic.csv
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--rows", type=int, default=40000)
ap.add_argument("--out", default="data/raw/smoke_test_synthetic.csv")
a = ap.parse_args()
rng = np.random.default_rng(42); n = a.rows

issue = pd.to_datetime("2012-01-01") + pd.to_timedelta(rng.integers(0, 365 * 5, n), unit="D")
issue = issue.to_period("M").to_timestamp()
fico = np.clip(rng.normal(695, 30, n), 625, 850).round(-1) + 0
grade_idx = np.clip(((760 - fico) / 22 + rng.normal(0, 0.8, n)).round(), 0, 6).astype(int)
grade = np.array(list("ABCDEFG"))[grade_idx]
int_rate = 6 + 3.2 * grade_idx + rng.normal(0, 0.8, n)
term = rng.choice([36, 60], n, p=[0.75, 0.25])
loan = rng.integers(10, 400, n) * 100.0
income = rng.lognormal(11, 0.55, n); dti = np.clip(rng.normal(18, 8, n), 0, 60)
hist = rng.uniform(2, 30, n)
earliest = issue - pd.to_timedelta((hist * 365.25).astype(int), unit="D")
emp_years = rng.choice([0, 1, 3, 5, 10, -1], n, p=[0.1, 0.12, 0.2, 0.2, 0.33, 0.05])
emp_text = np.array(["< 1 year", "1 year", "3 years", "5 years", "10+ years", None], dtype=object)[np.where(emp_years < 0, 5, np.searchsorted([0, 1, 3, 5, 10], emp_years))]
logit = -2.2 - 0.03 * np.where(emp_years < 0, 4, emp_years) + 0.28 * (grade_idx - 2) + 0.025 * (dti - 18) - 0.5 * (np.log(income) - 11) + 0.35 * (term == 60) + 0.3 * rng.normal(size=n) - 0.01 * (hist - 15)
pdef = 1 / (1 + np.exp(-logit))
bad = rng.random(n) < pdef
status = np.where(bad, "Charged Off", "Fully Paid")
status = np.where((issue > "2016-06-01") & (rng.random(n) < 0.35), "Current", status)
monthly_rate = int_rate / 1200
installment = loan * monthly_rate / (1 - (1 + monthly_rate) ** -term)
paid_frac = np.where(bad, rng.uniform(0.05, 0.7, n), 1.0)
total_rec_prncp = loan * paid_frac
recoveries = np.where(bad, (loan - total_rec_prncp) * rng.uniform(0, 0.12, n), 0.0)
mob = np.where(bad, rng.integers(3, 40, n), term)
last_pay = (issue.to_series().reset_index(drop=True) + pd.to_timedelta(mob * 30, unit="D"))

df = pd.DataFrame({
    "id": np.arange(1, n + 1), "loan_status": status, "issue_d": issue.strftime("%b-%Y"),
    "earliest_cr_line": earliest.strftime("%b-%Y"), "last_pymnt_d": last_pay.dt.strftime("%b-%Y"),
    "recoveries": recoveries.round(2), "total_rec_prncp": total_rec_prncp.round(2), "total_pymnt": (total_rec_prncp * 1.1).round(2),
    "loan_amnt": loan, "funded_amnt": loan, "term": [f" {t} months" for t in term],
    "int_rate": [f"{r:.2f}%" for r in int_rate], "installment": installment.round(2), "grade": grade,
    "sub_grade": [f"{g}{rng.integers(1, 6)}" for g in grade],
    "emp_length": emp_text,
    "home_ownership": rng.choice(["RENT", "MORTGAGE", "OWN"], n, p=[0.45, 0.45, 0.10]),
    "annual_inc": income.round(0), "verification_status": rng.choice(["Verified", "Source Verified", "Not Verified"], n),
    "purpose": rng.choice(["debt_consolidation", "credit_card", "home_improvement", "other", "small_business"], n, p=[0.55, 0.2, 0.1, 0.1, 0.05]),
    "addr_state": rng.choice(["CA", "NY", "TX", "FL", "IL"], n), "dti": dti.round(2),
    "delinq_2yrs": rng.poisson(0.3, n), "fico_range_low": fico, "fico_range_high": fico + 4,
    "inq_last_6mths": rng.poisson(0.7, n), "open_acc": rng.integers(2, 30, n), "pub_rec": rng.poisson(0.15, n),
    "revol_bal": rng.lognormal(9, 1, n).round(0), "revol_util": [f"{u:.1f}%" for u in np.clip(rng.normal(50, 25, n), 0, 120)],
    "total_acc": rng.integers(5, 60, n), "mort_acc": rng.poisson(1, n), "pub_rec_bankruptcies": rng.poisson(0.1, n),
    "application_type": "Individual", "initial_list_status": rng.choice(["w", "f"], n),
})
out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True); df.to_csv(out, index=False)
print(f"Đã tạo {len(df):,} dòng GIẢ LẬP -> {out}")
