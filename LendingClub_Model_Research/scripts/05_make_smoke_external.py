"""Sinh tập dữ liệu NGOÀI GIẢ LẬP (khác tên cột và định dạng, lệch phân phối) CHỈ để kiểm tra bộ kiểm chứng ngoài chạy được.
Kết quả trên file này KHÔNG phải kết quả nghiên cứu.

    python scripts/05_make_smoke_external.py --rows 15000 --out data/external/smoke_external.csv
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("--rows", type=int, default=15000); ap.add_argument("--out", default="data/external/smoke_external.csv")
a = ap.parse_args(); rng = np.random.default_rng(7); n = a.rows
dates = pd.to_datetime("2017-01-01") + pd.to_timedelta(rng.integers(0, 730, n), unit="D")
fico = np.clip(rng.normal(680, 35, n), 600, 840)          # điểm tín dụng thấp hơn tập huấn luyện (lệch phân phối)
dti = np.clip(rng.normal(22, 9, n), 0, 60)                 # DTI cao hơn
months_emp = rng.integers(0, 200, n); income_m = rng.lognormal(8.4, 0.5, n); amount = rng.integers(10, 350, n) * 100.0
rate = np.clip(0.06 + (760 - fico) / 1000 + rng.normal(0, 0.01, n), 0.05, 0.35)
logit = -1.9 + 0.035 * (dti - 20) - 0.012 * (fico - 680) / 5 - 0.004 * np.minimum(months_emp / 12, 10) + 0.3 * rng.normal(size=n)
bad = rng.random(n) < 1 / (1 + np.exp(-logit))
status = np.where(bad, "Defaulted", "Completed"); status = np.where(rng.random(n) < 0.15, "Current", status)
pd.DataFrame({
    "LoanOriginationDate": dates.strftime("%Y-%m-%d"), "LoanStatus": status, "LoanOriginalAmount": amount, "Term": rng.choice([36, 60], n),
    "StatedMonthlyIncome": income_m.round(0), "DebtToIncomeRatio": (dti / 100).round(4), "EmploymentStatusDuration": months_emp,
    "CreditScoreRangeLower": fico.round(-1), "CreditScoreRangeUpper": fico.round(-1) + 19, "RevolvingCreditBalance": rng.lognormal(9, 1, n).round(0),
    "BankcardUtilization": np.clip(rng.normal(0.5, 0.25, n), 0, 1.2).round(3), "OpenCreditLines": rng.integers(2, 25, n),
    "InquiriesLast6Months": rng.poisson(0.8, n), "BorrowerRate": rate.round(4),
}).to_csv(Path(a.out), index=False) if Path(a.out).parent.mkdir(parents=True, exist_ok=True) is None else None
print(f"Đã tạo {n:,} dòng GIẢ LẬP -> {a.out}")
