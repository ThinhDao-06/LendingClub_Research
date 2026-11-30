import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from app import data_access as da
from app.ui import pct, num, caution


def render():
    st.title("Kiểm chứng bằng dữ liệu bên ngoài")
    st.write("Mô hình **không được huấn luyện lại**: chấm điểm một tập dữ liệu hoàn toàn mới rồi so với kết quả trên tập Test nội bộ. Kiểm chứng ngoài thời gian dùng cùng nhà cho vay ở giai đoạn mới; "
             "kiểm chứng ngoài nguồn dùng nhà cho vay khác.")
    res = da.read_json("experiments/13_external_validation.json")
    if not res:
        st.info("Chưa có kết quả kiểm chứng ngoài. Đặt file CSV vào `data/external/`, bật `enabled: true` trong `configs/external.yaml` rồi chạy `python -m src.run_external_validation`.")
        return
    name = st.selectbox("Tập dữ liệu ngoài", list(res))
    r = res[name]
    if "error" in r:
        st.error(r["error"]); return
    m = r["metrics"]
    st.caption(f"{r.get('description', '')} · {r.get('kind', '')} · {r['rows']:,} khoản vay · {r['period'][0]} → {r['period'][1]} · mô hình {r['model']}")
    c = st.columns(5)
    c[0].metric("ROC-AUC (ngoài)", num(m["roc_auc"]), f"{-r['roc_auc_drop_vs_internal']:+.3f} so với Test nội bộ" if "roc_auc_drop_vs_internal" in r else None)
    c[1].metric("PR-AUC (ngoài)", num(m["pr_auc_average_precision"]), f"tỷ lệ vỡ nợ {pct(m['observed_default_rate'])}")
    c[2].metric("Lệch calibration", f"{m.get('calibration_gap_pp', float('nan')):+.1f} điểm %", f"PD dự đoán {pct(m.get('mean_pd_calibrated'))}")
    c[3].metric("Độ phủ feature", pct(r["feature_coverage"], 0), f"thiếu {len(r['missing_features'])} biến")
    c[4].metric("PSI của điểm số", num(r.get("score_psi")), r.get("score_psi_status", ""))
    if r["feature_coverage"] < 0.7:
        caution("Độ phủ feature thấp: nhiều biến của mô hình không có trong dữ liệu ngoài và được thay bằng giá trị trung vị của tập huấn luyện, nên kết quả bị kéo xuống và khó diễn giải.")
    tab1, tab2, tab3, tab4 = st.tabs(["Calibration", "Theo quý", "Độ lệch phân phối (PSI)", "Mô hình không dùng biến định giá"])
    with tab1:
        d = da.read_csv(f"reports/tables/external_{name}_calibration_deciles.csv")
        if d is not None:
            fig = go.Figure(); fig.add_scatter(x=d["mean_predicted"], y=d["observed_default_rate"], mode="lines+markers", name="Dữ liệu ngoài", line_color="#b83227")
            mx = float(max(d["mean_predicted"].max(), d["observed_default_rate"].max())); fig.add_scatter(x=[0, mx], y=[0, mx], mode="lines", name="Hiệu chỉnh hoàn hảo", line=dict(color="gray", dash="dash"))
            fig.update_layout(height=360, margin=dict(l=0, r=0, t=10, b=0), xaxis_title="PD dự đoán (theo nhóm 10%)", yaxis_title="Tỷ lệ vỡ nợ thực tế", xaxis_tickformat=".0%", yaxis_tickformat=".0%")
            st.plotly_chart(fig); st.dataframe(d.round(4), hide_index=True)
    with tab2:
        q = da.read_csv(f"reports/tables/external_{name}_metrics_by_quarter.csv")
        if q is not None:
            fig = px.line(q, x="period", y=["roc_auc", "pr_auc"], markers=True, color_discrete_sequence=["#14213d", "#b83227"])
            fig.update_layout(height=340, margin=dict(l=0, r=0, t=10, b=0), xaxis_title="Quý cấp vay", yaxis_title=None, legend_title=None); st.plotly_chart(fig)
            st.dataframe(q.round(4), hide_index=True)
    with tab3:
        p = da.read_csv(f"reports/tables/external_{name}_feature_psi.csv")
        if p is not None:
            fig = px.bar(p.head(15).iloc[::-1], x="psi", y="variable", orientation="h", color="status",
                         color_discrete_map={"ổn định": "#1f7a6d", "cần theo dõi": "#c98a12", "lệch lớn": "#b83227"})
            fig.update_layout(height=450, margin=dict(l=0, r=0, t=10, b=0), xaxis_title="PSI (tập huấn luyện so với tập ngoài)", yaxis_title=None); st.plotly_chart(fig)
            st.caption("PSI < 0,1: ổn định · 0,1–0,25: cần theo dõi · > 0,25: lệch lớn. Biến lệch lớn là nguyên nhân thường gặp khiến mô hình giảm chất lượng ở dữ liệu mới.")
            st.dataframe(p.round(4), hide_index=True)
    with tab4:
        n = r.get("no_pricing_model")
        if not n:
            st.info("Chưa có mô hình không dùng biến định giá (chạy lại pipeline để bước ablation tạo ra).")
        else:
            a, b = st.columns(2)
            a.metric("ROC-AUC · mô hình đầy đủ", num(m["roc_auc"])); b.metric("ROC-AUC · không dùng grade/sub_grade/int_rate", num(n["metrics"]["roc_auc"]), f"độ phủ feature {pct(n['feature_coverage'], 0)}")
            caution("Với nhà cho vay khác, hạng và lãi suất không tương đương nên mô hình không dùng biến định giá là phép kiểm chứng công bằng hơn.")
