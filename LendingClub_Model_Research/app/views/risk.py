import pandas as pd
import streamlit as st
import plotly.express as px
from app import data_access as da
from app.ui import num, pct, caution


def render():
    st.title("Phân tích rủi ro")
    tabs = st.tabs(["Information Value", "Scorecard", "Thống kê", "Vintage", "Ablation", "Chiến lược duyệt vay"])
    with tabs[0]:
        iv = da.read_csv("reports/tables/iv_summary.csv"); bins = da.read_csv("reports/tables/woe_iv_bins.csv")
        if iv is None: da.need_pipeline("bảng IV")
        else:
            fig = px.bar(iv.head(15).iloc[::-1], x="iv", y="variable", orientation="h", color_discrete_sequence=["#14213d"])
            fig.update_layout(height=430, margin=dict(l=0, r=0, t=10, b=0), xaxis_title="Information Value", yaxis_title=None); st.plotly_chart(fig)
            st.caption("IV < 0,02: không có giá trị · 0,02–0,1: yếu · 0,1–0,3: trung bình · 0,3–0,5: mạnh · > 0,5: nghi ngờ leakage.")
            var = st.selectbox("Xem WOE theo bin của biến", iv["variable"].tolist())
            t = bins[bins["variable"] == var]
            f2 = px.bar(t, x="bin", y="woe", color_discrete_sequence=["#b83227"]); f2.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), xaxis_title=None)
            st.plotly_chart(f2); st.dataframe(t.round(4), hide_index=True)
    with tabs[1]:
        m = da.read_json("experiments/09_scorecard.json"); card = da.read_csv("reports/tables/scorecard_points.csv")
        if not m: da.need_pipeline("scorecard")
        else:
            c = st.columns(4); c[0].metric("ROC-AUC (Test)", num(m["test_roc_auc"])); c[1].metric("KS (Test)", num(m["test_ks"]))
            c[2].metric("Gini (Test)", num(m["test_gini"])); c[3].metric("Số biến", m["n_variables"])
            s = m["scaling"]; st.write(f"Quy ước điểm: {s['base_score']} điểm tại odds good:bad = {s['base_odds_good_to_bad']}:1, cứ +{s['pdo']} điểm thì odds gấp đôi. Điểm cao = rủi ro thấp.")
            if m.get("dropped_for_collinearity"): st.caption("Biến bị loại vì tương quan WOE cao: " + ", ".join(m["dropped_for_collinearity"]))
            var = st.selectbox("Bảng điểm của biến", m["variables"]); st.dataframe(card[card["variable"] == var][["bin", "woe", "points"]].round(3), hide_index=True)
            sc = da.read_csv("reports/tables/scorecard_test_scores.csv")
            if sc is not None:
                sc["Nhãn"] = sc["loan_default"].map({0: "Fully Paid", 1: "Charged Off"})
                fig = px.histogram(sc, x="score", color="Nhãn", barmode="overlay", opacity=0.6, nbins=40, color_discrete_sequence=["#1f7a6d", "#b83227"])
                fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0)); st.plotly_chart(fig)
    with tabs[2]:
        coef = da.read_csv("reports/tables/logit_coefficients.csv"); inf = da.read_json("experiments/10_statistical_inference.json")
        if coef is None: da.need_pipeline("kết quả suy diễn thống kê")
        else:
            st.write(f"Hồi quy logit trên {inf['n_obs']:,} khoản vay Train, biến số đã chuẩn hoá (OR = tác động của +1 độ lệch chuẩn). Pseudo-R² = {inf['pseudo_r2']:.3f}.")
            if inf.get("dropped_collinear"): st.caption("Bỏ do cộng tuyến (|r| > 0,95): " + ", ".join(inf["dropped_collinear"]))
            c = coef[coef["variable"] != "const"].sort_values("odds_ratio_per_1sd")
            fig = px.scatter(c, x="odds_ratio_per_1sd", y="variable", error_x=c["or_ci_high"] - c["odds_ratio_per_1sd"], error_x_minus=c["odds_ratio_per_1sd"] - c["or_ci_low"], color="significant_5pct",
                             color_discrete_map={True: "#14213d", False: "#9aa5b8"})
            fig.add_vline(x=1, line_dash="dash"); fig.update_layout(height=480, margin=dict(l=0, r=0, t=10, b=0), xaxis_title="Odds ratio (khoảng tin cậy 95%)", yaxis_title=None)
            st.plotly_chart(fig); st.dataframe(coef.round(4), hide_index=True)
            uni = da.read_csv("reports/tables/univariate_tests.csv")
            if uni is not None:
                st.subheader("Kiểm định từng biến"); st.dataframe(uni.round(4), hide_index=True)
            caution("Với mẫu lớn, p-value gần như luôn rất nhỏ. Hãy đọc cùng độ lớn hiệu ứng (OR, Cramér's V, AUC đơn biến), không chỉ p-value.")
    with tabs[3]:
        q = da.read_csv("reports/tables/vintage_by_quarter.csv"); cur = da.read_csv("reports/tables/vintage_curves.csv")
        if q is None: da.need_pipeline("bảng vintage")
        else:
            fig = px.line(q, x="vintage", y="default_rate", markers=True, color_discrete_sequence=["#b83227"])
            fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0), yaxis_tickformat=".0%", xaxis_title="Quý cấp vay", yaxis_title="Tỷ lệ vỡ nợ"); st.plotly_chart(fig)
            if cur is not None and len(cur):
                cur["cohort"] = cur["cohort"].astype(str)
                f2 = px.line(cur, x="mob", y="cumulative_default_rate", color="cohort"); f2.update_layout(height=340, margin=dict(l=0, r=0, t=10, b=0), yaxis_tickformat=".0%", xaxis_title="Tháng kể từ khi cấp vay", yaxis_title="Vỡ nợ lũy kế")
                st.plotly_chart(f2); caution("Thời điểm vỡ nợ lấy gần đúng theo last_pymnt_d của khoản Charged Off. Khoản cấp gần đây chưa đủ thời gian trưởng thành nên đường cong còn thấp.")
    with tabs[4]:
        ab = da.read_csv("reports/tables/feature_ablation.csv")
        if ab is None: da.need_pipeline("kết quả ablation")
        else:
            st.write("Mô hình thắng được huấn luyện lại trên các nhóm biến khác nhau (cùng siêu tham số). `no_pricing_features` bỏ grade, sub_grade, int_rate.")
            st.dataframe(ab.round(4), hide_index=True)
    with tabs[5]:
        t = da.read_csv("reports/tables/approval_strategy.csv")
        if t is None: da.need_pipeline("phân tích chiến lược duyệt vay")
        else:
            st.write("Xếp hồ sơ Test theo PD đã hiệu chỉnh, chỉ duyệt phần có PD thấp nhất. Nhóm được duyệt có tỷ lệ vỡ nợ bao nhiêu và chặn được bao nhiêu khoản xấu?")
            fig = px.line(t, x="approval_rate", y=["approved_default_rate", "defaults_rejected_share"], markers=True, color_discrete_sequence=["#b83227", "#14213d"])
            fig.for_each_trace(lambda tr: tr.update(name={"approved_default_rate": "Tỷ lệ vỡ nợ nhóm được duyệt", "defaults_rejected_share": "Tỷ lệ khoản xấu bị chặn"}[tr.name]))
            fig.update_layout(height=360, margin=dict(l=0, r=0, t=10, b=0), xaxis_tickformat=".0%", yaxis_tickformat=".0%", xaxis_title="Tỷ lệ hồ sơ được duyệt", yaxis_title=None, legend_title=None)
            st.plotly_chart(fig)
            show = t.rename(columns={"approval_rate": "Tỷ lệ duyệt", "approved_loans": "Số hồ sơ duyệt", "approved_default_rate": "Vỡ nợ (duyệt)", "rejected_default_rate": "Vỡ nợ (từ chối)",
                                     "defaults_rejected_share": "Khoản xấu bị chặn", "max_approved_pd": "PD tối đa được duyệt", "approved_expected_loss_rate": "EL/EAD (duyệt)"})
            st.dataframe(show.round(4), hide_index=True)
            caution("Đây là phân tích trên các khoản vay đã được LendingClub duyệt, nên không cho biết điều gì về hồ sơ vốn đã bị từ chối. Ngưỡng duyệt thực tế phải cân nhắc lợi nhuận lãi vay, chi phí vốn và mục tiêu tăng trưởng.")
