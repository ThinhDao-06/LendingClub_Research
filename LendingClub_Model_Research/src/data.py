from pathlib import Path
import pandas as pd
import numpy as np

TARGET_STATUSES = {"Fully Paid": 0, "Charged Off": 1}

# Features known at/near loan origination. Excludes repayment and post-origination fields.
NUMERIC_CANDIDATES = [
    "loan_amnt", "funded_amnt", "funded_amnt_inv", "int_rate", "installment",
    "annual_inc", "dti", "delinq_2yrs", "fico_range_low", "fico_range_high",
    "inq_last_6mths", "open_acc", "pub_rec", "revol_bal", "revol_util",
    "total_acc", "collections_12_mths_ex_med", "acc_now_delinq", "tot_coll_amt",
    "tot_cur_bal", "total_rev_hi_lim", "mort_acc", "pub_rec_bankruptcies",
    "tax_liens", "num_bc_tl", "num_op_rev_tl", "avg_cur_bal", "bc_util",
    "percent_bc_gt_75", "mo_sin_old_il_acct", "mo_sin_old_rev_tl_op",
]
CATEGORICAL_CANDIDATES = [
    "term", "grade", "sub_grade", "home_ownership",
    "verification_status", "purpose", "addr_state", "initial_list_status",
    "application_type", "disbursement_method",
]
# Biến suy ra từ dữ liệu tại thời điểm cấp vay (không dùng thông tin sau giải ngân).
DERIVED_NUMERIC = [
    "fico_mid", "emp_length_years", "credit_history_years", "loan_to_income", "installment_to_income",
    "dti_after_loan", "dti_increase", "symlog_disposable_income",           # đặc trưng chênh lệch (thu nhập - nghĩa vụ nợ)
    "log_annual_inc", "log_loan_amnt", "log_revol_bal", "symlog_revol_bal_minus_loan",   # biến đổi đối xứng
    "high_dti_flag",
]
HIGH_DTI_THRESHOLD = 36.0   # ngưỡng DTI 36% thường dùng trong thẩm định tín dụng tiêu dùng
# Chỉ đọc để phân tích (LGD, vintage, tuổi lịch sử tín dụng); KHÔNG bao giờ đưa vào X.
ANALYSIS_ONLY = ["id", "recoveries", "total_rec_prncp", "last_pymnt_d", "earliest_cr_line"]
LEAKAGE_OR_POST_ORIGINATION = {
    "loan_status", "issue_d", "earliest_cr_line", "last_pymnt_d", "last_pymnt_amnt",
    "next_pymnt_d", "last_credit_pull_d", "recoveries", "collection_recovery_fee",
    "total_pymnt", "total_pymnt_inv", "total_rec_prncp", "total_rec_int",
    "total_rec_late_fee", "out_prncp", "out_prncp_inv", "pymnt_plan",
    "settlement_status", "settlement_date", "settlement_amount", "settlement_percentage",
    "settlement_term", "debt_settlement_flag_date", "hardship_start_date",
    "hardship_end_date", "hardship_amount", "hardship_dpd", "hardship_loan_status",
    "hardship_payoff_balance_amount", "hardship_last_payment_amount",
}

def needed_columns():
    return set(NUMERIC_CANDIDATES) | set(CATEGORICAL_CANDIDATES) | set(ANALYSIS_ONLY) | {"loan_status", "issue_d", "emp_length"}

def read_header(path):
    return [str(c).strip().lower() for c in pd.read_csv(path, nrows=0).columns]

def _estimate_rows(path):
    import gzip
    opener = gzip.open if str(path).endswith(".gz") else open
    n = 0
    with opener(path, "rb") as f:
        while True:
            block = f.read(1 << 24)
            if not block:
                break
            n += block.count(b"\n")
    return max(n - 1, 1)

def load_raw(path, max_rows=0, all_columns=False, random_state=42, chunksize=200_000):
    """Đọc CSV. Mặc định chỉ đọc các cột cần thiết (file gốc ~150 cột).

    max_rows > 0: lấy MẪU NGẪU NHIÊN trải đều toàn file (không lấy đầu file), để khoản vay ở mọi
    thời điểm đều có mặt. Lấy đầu file làm lệch thời gian và có thể làm tập Test rỗng.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu: {path}\n"
            "Hãy tải accepted_2007_to_2018Q4.csv từ Kaggle LendingClub và đặt vào data/raw/."
        )
    usecols = None
    if not all_columns:
        wanted = needed_columns()
        header = pd.read_csv(path, nrows=0).columns
        usecols = [c for c in header if str(c).strip().lower() in wanted]
    if not max_rows:
        df = pd.read_csv(path, low_memory=False, usecols=usecols)
        df.columns = [str(c).strip().lower() for c in df.columns]
        return df
    max_rows = int(max_rows)
    # ~55% khoản vay là Fully Paid/Charged Off; lấy dư 50% rồi cắt về đúng max_rows ở cuối.
    frac = min(1.0, 1.5 * max_rows / (0.55 * _estimate_rows(path)))
    rng = np.random.default_rng(random_state)
    parts = []
    for chunk in pd.read_csv(path, low_memory=False, usecols=usecols, chunksize=chunksize):
        chunk.columns = [str(c).strip().lower() for c in chunk.columns]
        if frac < 1.0:
            chunk = chunk[rng.random(len(chunk)) < frac]
        parts.append(chunk)
    df = pd.concat(parts, ignore_index=True)
    if "loan_status" in df.columns:
        labeled = df["loan_status"].astype(str).str.strip().isin(TARGET_STATUSES)
        if labeled.sum() > max_rows:
            keep = df[labeled].sample(n=max_rows, random_state=random_state)
            df = pd.concat([keep, df[~labeled]]).sort_index().reset_index(drop=True)
    elif len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=random_state).reset_index(drop=True)
    return df

def symlog(x):
    """Biến đổi đối xứng (signed log): sign(x)*log(1+|x|). Giữ dấu, nén đuôi dài ở cả hai phía (dùng cho các đại lượng có thể âm)."""
    x = pd.to_numeric(x, errors="coerce")
    return np.sign(x) * np.log1p(np.abs(x))

def add_derived_features(df):
    """Đặc trưng suy ra, chỉ dùng thông tin có tại thời điểm cấp vay. Dùng chung cho huấn luyện, phân tích kịch bản và app."""
    cols = set(df.columns)
    if {"fico_range_low", "fico_range_high"} <= cols:
        df["fico_mid"] = (df["fico_range_low"] + df["fico_range_high"]) / 2
    if "emp_length" in cols:   # kinh nghiệm làm việc (năm): "< 1 year" -> 0, "10+ years" -> 10
        df["emp_length_years"] = pd.to_numeric(df["emp_length"], errors="coerce")
    if "annual_inc" in cols:
        income = df["annual_inc"].where(df["annual_inc"] > 0)
        monthly_income = income / 12
        df["log_annual_inc"] = np.log1p(df["annual_inc"].clip(lower=0))
        if "loan_amnt" in cols:
            df["loan_to_income"] = df["loan_amnt"] / income
        if "installment" in cols:
            df["installment_to_income"] = df["installment"] * 12 / income
        if "dti" in cols and "installment" in cols:
            existing_debt = df["dti"] / 100 * monthly_income                       # nghĩa vụ nợ hàng tháng hiện có
            df["dti_after_loan"] = (existing_debt + df["installment"]) / monthly_income * 100   # DTI sau khi nhận khoản vay mới
            df["dti_increase"] = df["dti_after_loan"] - df["dti"]
            df["symlog_disposable_income"] = symlog(monthly_income - existing_debt - df["installment"])   # thu nhập còn lại sau nợ
    if "dti" in cols:
        df["high_dti_flag"] = (df["dti"] >= HIGH_DTI_THRESHOLD).astype(float).where(df["dti"].notna())
    if "loan_amnt" in cols:
        df["log_loan_amnt"] = np.log1p(df["loan_amnt"].clip(lower=0))
    if "revol_bal" in cols:
        df["log_revol_bal"] = np.log1p(df["revol_bal"].clip(lower=0))
        if "loan_amnt" in cols:
            df["symlog_revol_bal_minus_loan"] = symlog(df["revol_bal"] - df["loan_amnt"])   # chênh lệch dư nợ quay vòng và khoản vay
    return df

def make_parquet_safe(df):
    """Parquet (pyarrow) không lưu được cột object lẫn số và chuỗi (vd. cột `id` của LendingClub có dòng chú thích cuối file).
    Cột như vậy được đổi toàn bộ sang chuỗi; giá trị thiếu giữ nguyên."""
    for c in df.columns[df.dtypes == "object"]:
        s = df[c]
        if not s.map(lambda v: isinstance(v, str) or pd.isna(v)).all():
            df[c] = s.where(s.isna(), s.astype(str))
    return df

def prepare_dataset(df, max_issue_year=None):
    df = df.copy()
    required = {"loan_status", "issue_d"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Thiếu cột bắt buộc: {sorted(missing)}")
    if "id" in df.columns:
        df["id"] = df["id"].astype(str)          # cột id có thể lẫn số và chuỗi giữa các khối đọc CSV
        df = df.drop_duplicates(subset=["id"], keep="first")
    else:
        df = df.drop_duplicates()
    df["loan_status"] = df["loan_status"].astype(str).str.strip()
    df = df[df["loan_status"].isin(TARGET_STATUSES)].copy()
    if df.empty:
        raise ValueError("Không còn bản ghi Fully Paid/Charged Off sau khi lọc.")
    df["loan_default"] = df["loan_status"].map(TARGET_STATUSES).astype("int8")
    df["issue_date"] = pd.to_datetime(df["issue_d"], format="mixed", errors="coerce")
    df = df.dropna(subset=["issue_date"]).sort_values("issue_date").reset_index(drop=True)
    if max_issue_year:
        df = df[df["issue_date"].dt.year <= int(max_issue_year)].reset_index(drop=True)
    # Normalize common percentage strings and numeric fields.
    for c in NUMERIC_CANDIDATES:
        if c in df.columns:
            s = df[c].astype(str).str.replace("%", "", regex=False).str.replace(",", "", regex=False)
            df[c] = pd.to_numeric(s, errors="coerce")
    if "term" in df.columns:
        df["term"] = df["term"].astype("string").str.extract(r"(\d+)", expand=False)
    if "emp_length" in df.columns:
        df["emp_length"] = df["emp_length"].astype("string").str.replace(" years", "", regex=False).str.replace(" year", "", regex=False).str.replace("< 1", "0", regex=False).str.replace("10+", "10", regex=False)
    if "dti" in df.columns:   # DTI âm hoặc > 100% là giá trị bất thường trong dữ liệu gốc: coi là thiếu
        df.loc[(df["dti"] < 0) | (df["dti"] > 100), "dti"] = np.nan
    if "earliest_cr_line" in df.columns:
        first_credit = pd.to_datetime(df["earliest_cr_line"], format="mixed", errors="coerce")
        df["credit_history_years"] = ((df["issue_date"] - first_credit).dt.days / 365.25).clip(lower=0)
    df = add_derived_features(df)
    for c in ("recoveries", "total_rec_prncp"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    # sklearn SimpleImputer không xử lý được pd.NA của dtype "string": đổi về object + np.nan.
    for c in CATEGORICAL_CANDIDATES:
        if c in df.columns:
            df[c] = df[c].astype("object").where(df[c].notna(), np.nan)
    return df

def select_features(df):
    numeric = [c for c in NUMERIC_CANDIDATES if c in df.columns]
    numeric += [c for c in DERIVED_NUMERIC if c in df.columns]
    categorical = [c for c in CATEGORICAL_CANDIDATES if c in df.columns]
    # Explicitly ensure no target/date or known post-outcome field enters X.
    forbidden = LEAKAGE_OR_POST_ORIGINATION | {"loan_default", "issue_date"}
    numeric = [c for c in numeric if c not in forbidden]
    categorical = [c for c in categorical if c not in forbidden]
    if not numeric and not categorical:
        raise ValueError("Không tìm thấy feature hợp lệ. Kiểm tra schema CSV.")
    return numeric, categorical
