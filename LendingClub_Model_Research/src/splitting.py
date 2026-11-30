import numpy as np

def temporal_split(df, date_col="issue_date", validation_fraction=0.15, test_fraction=0.15, min_split_size=100):
    # Split by unique issue dates, not row positions, so loans from the same issue month
    # cannot be scattered across train/validation/test.
    df = df.sort_values(date_col).reset_index(drop=True)
    date_counts = df[date_col].value_counts().sort_index()
    unique_dates = date_counts.index.to_list()
    if len(unique_dates) < 3:
        raise ValueError("Cần ít nhất 3 mốc issue_date khác nhau để chia theo thời gian.")
    cumulative = date_counts.cumsum().to_numpy()
    n = len(df)
    target_train = n * (1 - validation_fraction - test_fraction)
    target_val = n * (1 - test_fraction)
    # Mốc cắt gần nhất với mục tiêu (không phải mốc đầu tiên vượt mục tiêu): nếu tháng cuối rất lớn,
    # cách cũ làm Test rỗng. Luôn chừa tối thiểu 1 mốc ngày cho Validation và 1 cho Test.
    i_train = int(np.argmin(np.abs(cumulative - target_train)))
    i_val = int(np.argmin(np.abs(cumulative - target_val)))
    i_train = min(max(i_train, 0), len(unique_dates)-3)
    i_val = min(max(i_val, i_train+1), len(unique_dates)-2)
    train_dates = set(unique_dates[:i_train+1])
    valid_dates = set(unique_dates[i_train+1:i_val+1])
    test_dates = set(unique_dates[i_val+1:])
    train = df[df[date_col].isin(train_dates)].copy()
    valid = df[df[date_col].isin(valid_dates)].copy()
    test = df[df[date_col].isin(test_dates)].copy()
    if min(len(train), len(valid), len(test)) < min_split_size:
        raise ValueError(f"Temporal split tạo tập quá nhỏ: train={len(train)}, val={len(valid)}, test={len(test)}. Giảm min_split_size hoặc tăng dữ liệu. Nếu dùng max_rows, hãy tăng max_rows hoặc đặt max_rows: 0.")
    return train.reset_index(drop=True), valid.reset_index(drop=True), test.reset_index(drop=True)
