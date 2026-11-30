"""Kiểm chứng ngoài (external validation): đưa mô hình đã huấn luyện chấm điểm một tập dữ liệu HOÀN TOÀN MỚI và đo lại.

Mô hình không được huấn luyện lại hay chỉnh sửa gì trên dữ liệu ngoài. Có hai kiểu kiểm chứng điển hình:
  - ngoài thời gian (out-of-time): cùng nhà cho vay, giai đoạn mới hơn (vd. LendingClub 2019-2020);
  - ngoài nguồn (out-of-source): nhà cho vay khác (vd. Prosper). Khi đó hạng và lãi suất không tương đương nên dùng mô hình không biến định giá.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from src.calibration import expected_calibration_error
from src.credit_risk import ks_statistic
from src.data import prepare_dataset
from src.evaluation.metrics import evaluate, metrics_by_period


# ----------------------------------------------------------------- nạp và chuẩn hoá dữ liệu ngoài
def load_external(entry):
    """entry: một mục trong configs/external.yaml (path, column_map, status_map, transforms, ...). Trả về DataFrame đã qua prepare_dataset."""
    df = pd.read_csv(entry["path"], low_memory=False, nrows=(int(entry["max_rows"]) if entry.get("max_rows") else None), sep=entry.get("sep", ","))
    df.columns = [str(c).strip().lower() for c in df.columns]
    df = df.rename(columns={str(k).strip().lower(): v for k, v in (entry.get("column_map") or {}).items()})
    for col, mapping in (entry.get("value_map") or {}).items():
        if col in df.columns:
            df[col] = df[col].map(lambda v, m=mapping: m.get(v, v))
    for col, tf in (entry.get("transforms") or {}).items():
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce") * float(tf.get("multiply", 1.0))
            if "clip" in tf:
                df[col] = df[col].clip(tf["clip"][0], tf["clip"][1])
    if entry.get("date_format") and "issue_d" in df.columns:
        df["issue_d"] = pd.to_datetime(df["issue_d"], format=entry["date_format"], errors="coerce").dt.strftime("%b-%Y")
    if entry.get("target_column"):
        t = pd.to_numeric(df[entry["target_column"]], errors="coerce")
        df["loan_status"] = np.where(t == 1, "Charged Off", np.where(t == 0, "Fully Paid", None))
    elif entry.get("status_map"):
        m = entry["status_map"]
        df["loan_status"] = df["loan_status"].map(lambda v: "Charged Off" if m.get(v) == 1 else "Fully Paid" if m.get(v) == 0 else None)
    return prepare_dataset(df)


def align_features(df, features, categorical):
    """Thêm các feature còn thiếu (NaN) để mô hình vẫn chấm điểm được; trả về (DataFrame, danh sách feature thiếu hẳn, độ phủ)."""
    out = df.copy(); missing = []
    for f in features:
        if f not in out.columns or out[f].isna().all():
            missing.append(f)
            out[f] = pd.Series([np.nan] * len(out), index=out.index, dtype=object if f in categorical else float)
    return out, missing, 1 - len(missing) / max(len(features), 1)


# ----------------------------------------------------------------- PSI (độ lệch phân phối)
def psi_status(v):
    return "ổn định" if v < 0.1 else "cần theo dõi" if v < 0.25 else "lệch lớn"


def psi_numeric(expected, actual, bins=10):
    e, a = pd.to_numeric(expected, errors="coerce"), pd.to_numeric(actual, errors="coerce")
    edges = np.unique(np.nanquantile(e.dropna(), np.linspace(0, 1, bins + 1)[1:-1])) if e.notna().any() else np.array([])
    def dist(s):
        code = np.where(s.isna(), -1, np.searchsorted(edges, s.to_numpy(dtype=float), side="right"))
        return pd.Series(code).value_counts(normalize=True)
    pe, pa = dist(e), dist(a); keys = pe.index.union(pa.index)
    pe, pa = pe.reindex(keys, fill_value=0) + 1e-6, pa.reindex(keys, fill_value=0) + 1e-6
    return float(((pa - pe) * np.log(pa / pe)).sum())


def psi_categorical(expected, actual):
    pe = expected.astype("object").where(expected.notna(), "Missing").astype(str).value_counts(normalize=True)
    pa = actual.astype("object").where(actual.notna(), "Missing").astype(str).value_counts(normalize=True)
    keys = pe.index.union(pa.index)
    pe, pa = pe.reindex(keys, fill_value=0) + 1e-6, pa.reindex(keys, fill_value=0) + 1e-6
    return float(((pa - pe) * np.log(pa / pe)).sum())


def feature_psi(train, external, numeric, categorical):
    rows = []
    for c in numeric:
        if c in train.columns and c in external.columns and external[c].notna().any():
            rows.append({"variable": c, "type": "numeric", "psi": psi_numeric(train[c], external[c])})
    for c in categorical:
        if c in train.columns and c in external.columns and external[c].notna().any():
            rows.append({"variable": c, "type": "categorical", "psi": psi_categorical(train[c], external[c])})
    t = pd.DataFrame(rows)
    if len(t):
        t["status"] = t["psi"].map(psi_status); t = t.sort_values("psi", ascending=False)
    return t


# ----------------------------------------------------------------- đánh giá
def calibration_deciles(y, p, bins=10):
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    d["decile"] = pd.qcut(d["p"].rank(method="first"), bins, labels=False) + 1
    return d.groupby("decile").agg(loans=("y", "size"), mean_predicted=("p", "mean"), observed_default_rate=("y", "mean")).reset_index()


def score_metrics(y, p_raw, p_cal, threshold):
    y = np.asarray(y); m = evaluate(y, p_raw, threshold)
    out = {k: m[k] for k in ("roc_auc", "pr_auc_average_precision", "f1", "precision", "recall", "accuracy")}
    out.update({"brier_raw": m["brier_score"], "log_loss_raw": m["log_loss"], "ks": ks_statistic(y, p_raw), "gini": 2 * m["roc_auc"] - 1,
                "observed_default_rate": float(y.mean()), "mean_pd_raw": float(np.mean(p_raw))})
    if p_cal is not None:
        c = evaluate(y, p_cal, 0.5)
        out.update({"brier_calibrated": c["brier_score"], "log_loss_calibrated": c["log_loss"], "ece_calibrated": expected_calibration_error(y, p_cal),
                    "mean_pd_calibrated": float(np.mean(p_cal)), "calibration_gap_pp": float(100 * (np.mean(p_cal) - y.mean()))})
    return out


def validate_external(ext, model, features, categorical, threshold, calibrator=None, train=None, numeric=None, internal_test=None):
    """Chấm điểm và đánh giá một tập ngoài. Trả về (dict kết quả, dict các bảng)."""
    aligned, missing, coverage = align_features(ext, features, categorical)
    raw = model.predict_proba(aligned[features])[:, 1]
    cal = calibrator.predict(raw) if calibrator is not None else None
    y = aligned["loan_default"].to_numpy()
    res = {"rows": int(len(aligned)), "period": [str(aligned["issue_date"].min())[:10], str(aligned["issue_date"].max())[:10]],
           "feature_coverage": coverage, "missing_features": missing, "metrics": score_metrics(y, raw, cal, threshold)}
    if internal_test:
        res["internal_test_roc_auc"] = internal_test.get("roc_auc"); res["internal_test_pr_auc"] = internal_test.get("pr_auc_average_precision")
        res["roc_auc_drop_vs_internal"] = (internal_test.get("roc_auc") or np.nan) - res["metrics"]["roc_auc"]
    tables = {"calibration_deciles": calibration_deciles(y, cal if cal is not None else raw),
              "metrics_by_quarter": metrics_by_period(aligned["issue_date"], y, raw, "Q", min_rows=100)}
    if train is not None and numeric is not None:
        tables["feature_psi"] = feature_psi(train, aligned, [c for c in numeric if c not in missing], [c for c in categorical if c not in missing])
        tr_raw = model.predict_proba(train[features].tail(100000))[:, 1]
        res["score_psi"] = psi_numeric(pd.Series(tr_raw), pd.Series(raw)); res["score_psi_status"] = psi_status(res["score_psi"])
    return res, tables
