import numpy as np
import pandas as pd
from src.data import load_raw, prepare_dataset
from src.splitting import temporal_split


def _csv(tmp_path, n=6000):
    rng = np.random.default_rng(3)
    months = pd.date_range("2012-01-01", "2016-12-01", freq="MS")
    d = pd.DataFrame({
        "id": np.arange(n), "loan_status": rng.choice(["Fully Paid", "Charged Off", "Current"], n, p=[0.6, 0.2, 0.2]),
        "issue_d": rng.choice(months, n).astype("datetime64[ns]"), "loan_amnt": rng.integers(1000, 30000, n),
        "int_rate": rng.uniform(5, 25, n), "annual_inc": rng.lognormal(11, 0.5, n), "grade": rng.choice(list("ABCDE"), n),
    }).sort_values("issue_d")                       # file sắp theo thời gian: lấy đầu file sẽ chỉ ra các năm đầu
    d["issue_d"] = d["issue_d"].dt.strftime("%b-%Y")
    p = tmp_path / "loans.csv"; d.to_csv(p, index=False); return p


def test_max_rows_is_random_sample_across_time(tmp_path):
    p = _csv(tmp_path)
    df = prepare_dataset(load_raw(p, max_rows=1500))
    years = df.issue_date.dt.year
    assert 1000 <= len(df) <= 1500
    assert years.min() <= 2012 and years.max() >= 2016          # trải đều, không chỉ đầu file
    tr, va, te = temporal_split(df, min_split_size=50)
    assert min(len(tr), len(va), len(te)) > 0


def test_split_survives_dominant_last_month():
    dates = list(pd.date_range("2014-01-01", periods=11, freq="MS").repeat(100)) + [pd.Timestamp("2014-12-01")] * 600
    df = pd.DataFrame({"issue_date": dates, "x": 1}).reset_index(drop=True)
    tr, va, te = temporal_split(df, min_split_size=50)
    assert len(te) > 0 and len(va) > 0
    assert tr.issue_date.max() < va.issue_date.min() <= va.issue_date.max() < te.issue_date.min()
