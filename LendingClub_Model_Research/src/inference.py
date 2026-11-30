from pathlib import Path
import json
import joblib
import pandas as pd
from src.data import add_derived_features, CATEGORICAL_CANDIDATES, NUMERIC_CANDIDATES


def prepare_inference_frame(df, features):
    """Normalize raw LendingClub rows and derive the same origination features as training."""
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    for col in NUMERIC_CANDIDATES:
        if col in df.columns:
            values = df[col].astype("string").str.replace("%", "", regex=False).str.replace(",", "", regex=False)
            df[col] = pd.to_numeric(values, errors="coerce")
    if "dti" in df.columns:
        df.loc[(df["dti"] < 0) | (df["dti"] > 100), "dti"] = pd.NA
    if "term" in df.columns:
        df["term"] = df["term"].astype("string").str.extract(r"(\d+)", expand=False)
    if "emp_length" in df.columns:
        df["emp_length"] = (df["emp_length"].astype("string")
            .str.replace(" years", "", regex=False).str.replace(" year", "", regex=False)
            .str.replace("< 1", "0", regex=False).str.replace("10+", "10", regex=False))
    if "issue_d" in df.columns and "earliest_cr_line" in df.columns:
        issue = pd.to_datetime(df["issue_d"], format="mixed", errors="coerce")
        first = pd.to_datetime(df["earliest_cr_line"], format="mixed", errors="coerce")
        df["credit_history_years"] = ((issue - first).dt.days / 365.25).clip(lower=0)
    df = add_derived_features(df)
    for col in CATEGORICAL_CANDIDATES:
        if col in df.columns:
            df[col] = df[col].astype("object").where(df[col].notna(), float("nan"))
    missing = [col for col in features if col not in df.columns]
    if missing:
        raise ValueError(f"Input is missing model features {missing}; provide their raw source columns where applicable.")
    return df

def load_final_model(root=None):
    root = Path(root) if root else Path(__file__).resolve().parents[1]
    model_path = root / "models/final/best_model.joblib"
    meta_path = root / "models/final/model_metadata.json"
    if not model_path.exists() or not meta_path.exists():
        raise FileNotFoundError("Chưa có model cuối cùng. Hãy chạy python -m src.run_pipeline trước.")
    model = joblib.load(model_path)
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    return model, metadata

def predict_file(input_csv, output_csv, root=None):
    model, meta = load_final_model(root)
    df = pd.read_csv(input_csv, low_memory=False)
    features = meta["features"]
    df = prepare_inference_frame(df, features)
    prob = model.predict_proba(df[features])[:, 1]
    threshold = float(meta["threshold"])
    result = df.copy()
    result["probability_charged_off"] = prob
    result["predicted_class"] = (prob >= threshold).astype(int)
    result["predicted_status"] = result["predicted_class"].map({0: "Fully Paid", 1: "Charged Off"})
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_csv, index=False)
    return result
