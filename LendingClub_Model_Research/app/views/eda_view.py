import pandas as pd
import streamlit as st
import plotly.express as px
from app import data_access as da
from app.ui import caution


def render():
    st.title("EDA: vai trò của DTI")
    bands = da.read_csv("reports/tables/eda_dti_bands.csv")
    if bands is None:
        da.need_pipeline("kết quả EDA"); return
    st.subheader("Tỷ lệ vỡ nợ theo nhóm DTI (tập Train)")
    fig = px.bar(bands, x="dti_band", y="default_rate", hover_data=["loans"], color_discrete_sequence=["#14213d"])
    fig.update_layout(height=340, yaxis_tickformat=".0%", margin=dict(l=0, r=0, t=10, b=0), xaxis_title="DTI (%)", yaxis_title="Tỷ lệ vỡ nợ"); st.plotly_chart(fig)
    a, b = st.columns(2)
    gm, em = da.read_csv("reports/tables/eda_grade_dti.csv"), da.read_csv("reports/tables/eda_experience_dti.csv")
    for col, df, title in ((a, gm, "Hạng tín dụng x DTI"), (b, em, "Kinh nghiệm làm việc x DTI")):
        if df is not None:
            m = df.set_index(df.columns[0])
            f = px.imshow(m, color_continuous_scale="Reds", aspect="auto", text_auto=".0%", labels={"color": "Tỷ lệ vỡ nợ"})
            f.update_layout(height=360, title=title, margin=dict(l=0, r=0, t=40, b=0)); col.plotly_chart(f)
    st.caption("Ô trống: nhóm có ít hơn 200 khoản vay nên không hiển thị để tránh nhiễu.")
    cor = da.read_csv("reports/tables/eda_correlations.csv")
    if cor is not None:
        st.subheader("Tương quan với nhãn vỡ nợ (Pearson / Spearman)")
        st.dataframe(cor.round(4), hide_index=True)
        caution("Tương quan chỉ cho biết chiều và độ mạnh của liên hệ đơn biến. Với mẫu rất lớn p-value luôn nhỏ, hãy đọc cùng hệ số.")
    p = da.figure_path("eda_dti_default_rate.png")
    if p: st.image(p)
