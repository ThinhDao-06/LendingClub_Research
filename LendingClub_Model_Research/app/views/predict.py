import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from app import data_access as da
from app.ui import pct, money, caution
from src.scenarios import make_row, predict_pd

KEY_SENSITIVITY = [("dti", "DTI"), ("int_rate", "Lãi suất"), ("fico_mid", "Điểm FICO"), ("annual_inc", "Thu nhập năm"), ("revol_util", "Mức dùng thẻ"), ("loan_amnt", "Khoản vay"), ("emp_length_years", "Kinh nghiệm làm việc")]


def _installment(amount, rate_pct, months):
    r = rate_pct / 1200
    return amount / months if r == 0 else amount * r / (1 - (1 + r) ** -months)


def render():
    st.title("Chấm điểm một hồ sơ vay")
    if not da.has_model():
        da.need_pipeline("mô hình cuối cùng"); return
    prof_json = da.read_json("models/final/feature_profile.json")
    if not prof_json:
        da.need_pipeline("hồ sơ feature (models/final/feature_profile.json)"); return
    model, meta, cal = da.artifacts()
    features, P = meta["features"], prof_json["profile"]
    PN, PC = P["numeric"], P["categorical"]

    def n_in(col, label, step=None, fmt=None, container=st):
        if col not in features or col not in PN:
            return None
        s = PN[col]
        return container.number_input(label, min_value=float(s["min"]), max_value=float(s["max"]), value=float(s["median"]), step=step, format=fmt)

    def c_in(col, label, container=st):
        if col not in features or col not in PC:
            return None
        vals = PC[col]["values"]
        return container.selectbox(label, vals, index=vals.index(PC[col]["mode"]))

    a, b, c = st.columns(3)
    inp = {
        "loan_amnt": n_in("loan_amnt", "Số tiền vay ($)", 500.0, "%.0f", a), "term": c_in("term", "Kỳ hạn (tháng)", a),
        "int_rate": n_in("int_rate", "Lãi suất (%)", 0.25, "%.2f", a), "grade": c_in("grade", "Hạng (grade)", a),
        "fico_mid": n_in("fico_mid", "Điểm FICO", 5.0, "%.0f", b), "annual_inc": n_in("annual_inc", "Thu nhập năm ($)", 1000.0, "%.0f", b),
        "dti": n_in("dti", "DTI (%)", 0.5, "%.1f", b), "revol_util": n_in("revol_util", "Mức dùng thẻ (%)", 1.0, "%.1f", b),
        "credit_history_years": n_in("credit_history_years", "Lịch sử tín dụng (năm)", 0.5, "%.1f", c),
        "emp_length_years": n_in("emp_length_years", "Kinh nghiệm làm việc (năm)", 1.0, "%.0f", c),
        "home_ownership": c_in("home_ownership", "Nhà ở", c), "purpose": c_in("purpose", "Mục đích vay", c),
        "verification_status": c_in("verification_status", "Xác minh thu nhập", c),
    }
    inp = {k: v for k, v in inp.items() if v is not None}

    def score(over=None):
        raw, cal_pd = predict_pd(model, cal, make_row(features, prof_json, {**inp, **(over or {})}))
        return float(raw[0]), float(cal_pd[0])

    raw, pdv = score()
    st.divider()
    g, r = st.columns([1, 1])
    fig = go.Figure(go.Indicator(mode="gauge+number", value=100 * pdv, number={"suffix": "%", "valueformat": ".1f"},
                                 title={"text": "Xác suất vỡ nợ (PD)" + ("" if cal is not None else " · chưa hiệu chỉnh")},
                                 gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#14213d"},
                                        "steps": [{"range": [0, 10], "color": "#cfe8e3"}, {"range": [10, 25], "color": "#f7e7bd"}, {"range": [25, 100], "color": "#f1c9c5"}]}))
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=0)); g.plotly_chart(fig)
    risky = raw >= meta["threshold"]
    r.subheader("Rủi ro cao" if risky else "Rủi ro thấp hơn ngưỡng")
    r.write(f"Mô hình **{meta['model_name']}** · ngưỡng phân loại {meta['threshold']:.2f} (chọn trên Validation).")
    el = da.read_json("experiments/11_expected_loss.json")
    if el and "loan_amnt" in inp:
        r.write(f"Tổn thất kỳ vọng ≈ **{money(pdv * el['lgd'] * inp['loan_amnt'])}** (PD × LGD {pct(el['lgd'])} × EAD {money(inp['loan_amnt'])}).")

    st.subheader("Yếu tố nào đẩy rủi ro lên hoặc xuống?")
    rows = []
    for col, label in KEY_SENSITIVITY:
        if col in PN and col in inp:
            lo, hi = score({col: PN[col]["p25"]})[1], score({col: PN[col]["p75"]})[1]
            rows.append({"Biến": label, "Giá trị hiện tại": inp[col], "PD nếu ở mức thấp (P25)": lo, "PD nếu ở mức cao (P75)": hi})
    if rows:
        t = pd.DataFrame(rows)
        t["PD nếu ở mức thấp (P25)"] = t["PD nếu ở mức thấp (P25)"].map(pct); t["PD nếu ở mức cao (P75)"] = t["PD nếu ở mức cao (P75)"].map(pct)
        st.dataframe(t, hide_index=True)
    caution("Mỗi dòng chỉ đổi MỘT biến, giữ nguyên các biến còn lại. Biến không nhập (số liệu tín dụng khác) lấy giá trị trung vị/phổ biến của tập Train.")
