import numpy as np
import pandas as pd
from src.data import make_parquet_safe, prepare_dataset


def test_mixed_object_column_can_be_saved_to_parquet(tmp_path):
    df = pd.DataFrame({"id": [1, 2, "Total amount funded", 4], "grade": ["A", None, "B", np.nan], "x": [1.0, 2.0, 3.0, 4.0]}).astype({"id": object})
    make_parquet_safe(df).to_parquet(tmp_path / "t.parquet", index=False)
    back = pd.read_parquet(tmp_path / "t.parquet")
    assert back["id"].astype(str).tolist() == ["1", "2", "Total amount funded", "4"] and back["grade"].isna().sum() == 2


def test_prepare_dataset_output_is_parquet_ready(synthetic_loans, tmp_path):
    df = synthetic_loans.copy(); df["id"] = pd.Series(list(range(len(df))), dtype=object); df.loc[0, "id"] = "footer"
    out = make_parquet_safe(prepare_dataset(df)); out.to_parquet(tmp_path / "m.parquet", index=False)
    assert len(pd.read_parquet(tmp_path / "m.parquet")) == len(out)
