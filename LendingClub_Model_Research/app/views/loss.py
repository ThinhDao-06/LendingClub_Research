import streamlit as st
import plotly.graph_objects as go
from app import data_access as da
from app.ui import kpi, pct, money, caution


def render():
    st.title("Expected Loss theo khung Basel")
    el = da.read_json("experiments/11_expected_loss.json"); t = da.read_csv("reports/tables/expected_loss_by_grade.csv")
    if not el or t is None:
        da.need_pipeline("kết quả Expected Loss"); return
    p = el["portfolio"]
    c = st.columns(4)
    kpi(c[0], "EL = PD × LGD × EAD", pct(p["expected_loss_rate"]), money(p["expected_loss"]))
    kpi(c[1], "Tổn thất thực tế (Test)", pct(p.get("realized_loss_rate")), money(p.get("realized_loss")))
    kpi(c[2], "Vốn yêu cầu (IRB retail)", pct(p["capital_rate"]), money(p["capital_requirement"]))
    kpi(c[3], "LGD", pct(el["lgd"]), el["lgd_method"])
    fig = go.Figure()
    fig.add_bar(x=t["group"], y=t["expected_loss_rate"], name="Kỳ vọng", marker_color="#14213d")
    if "realized_loss_rate" in t: fig.add_bar(x=t["group"], y=t["realized_loss_rate"], name="Thực tế", marker_color="#b83227")
    fig.update_layout(barmode="group", height=360, yaxis_tickformat=".0%", xaxis_title="Hạng (grade)", yaxis_title="Tổn thất / EAD", margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig)
    st.dataframe(t.round(4), hide_index=True)
    st.markdown(f"**Giả định.** {el['ead_assumption']}. PD: {el['pd_source']}. Vốn: {el['basel']}.")
    caution("Tổn thất thực tế chỉ tính phần gốc (không tính lãi). Khoản vay cấp gần đây có thể chưa kết thúc hết, nên so sánh kỳ vọng và thực tế cần thận trọng.")
