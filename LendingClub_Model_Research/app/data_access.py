"""Đọc kết quả do pipeline tạo ra. App không tự bịa số: thiếu file thì báo cần chạy pipeline."""
import json
import sys
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _mtime(rel):
    p = ROOT / rel
    return p.stat().st_mtime if p.exists() else 0.0


@st.cache_data(show_spinner=False)
def _json(rel, mtime):
    p = ROOT / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


@st.cache_data(show_spinner=False)
def _csv(rel, mtime):
    p = ROOT / rel
    return pd.read_csv(p) if p.exists() else None


def read_json(rel):
    return _json(rel, _mtime(rel))


def read_csv(rel):
    return _csv(rel, _mtime(rel))


def figure_path(name):
    p = ROOT / "reports" / "figures" / name
    return str(p) if p.exists() else None


def has_model():
    return (ROOT / "models/final/best_model.joblib").exists()


@st.cache_resource(show_spinner="Đang nạp mô hình...")
def load_artifacts(mtime):
    import joblib
    from src.inference import load_final_model
    model, meta = load_final_model(ROOT)
    cal_path = ROOT / "models/final/calibrator.joblib"
    calibrator = joblib.load(cal_path) if cal_path.exists() else None
    return model, meta, calibrator


def artifacts():
    return load_artifacts(_mtime("models/final/best_model.joblib"))


def need_pipeline(what="kết quả này"):
    st.info(f"Chưa có {what}. Hãy chạy `python -m src.run_pipeline` (hoặc `run_windows.bat`) rồi tải lại trang.")
