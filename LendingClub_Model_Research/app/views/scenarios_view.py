import pandas as pd
import streamlit as st
import plotly.express as px
from app import data_access as da
from app.ui import pct, money, caution
from src.scenarios import make_row, predict_pd, evaluate_scenarios, dti_sweep, DEFAULT_SCENARIOS


def render():
    st.title("Kịch bản: DTI và kinh nghiệm làm việc")
    st.write("DTI (tỷ lệ nợ trên thu nhập) và kinh nghiệm làm việc là hai biến để thay đổi. Chọn hạng tín dụng, kéo DTI và số năm kinh nghiệm, xem xác suất vỡ nợ (PD) thay đổi thế nào.")
    prof = da.read_json("models/final/feature_profile.json")
    if not da.has_model() or not prof:
        da.need_pipeline("mô hình và hồ sơ feature"); return
    model, meta, cal = da.artifacts()
    features = meta["features"]
    grades = sorted(prof["profile"]["categorical"].get("grade", {}).get("values", []))
    base_rate, el = prof.get("train_default_rate", 0.2), da.read_json("experiments/11_expected_loss.json")
    lgd = el["lgd"] if el else None
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["Tự điều chỉnh", "Các tình huống mẫu", "PD theo DTI", "Stress test DTI", "Ngưỡng DTI"])

    with tab1:
        a, b, c = st.columns(3)
        grade = a.selectbox("Hạng tín dụng", grades, index=0) if grades else None
        dti = b.slider("DTI (%)", 0.0, 60.0, 20.0, 0.5)
        exp = c.slider("Kinh nghiệm làm việc (năm)", 0, 10, 5)
        d, e = st.columns(2)
        loan = d.number_input("Số tiền vay ($)", 1000.0, 40000.0, 12000.0, 500.0)
        inc = e.number_input("Thu nhập năm ($)", 10000.0, 500000.0, 65000.0, 1000.0)
        over = {"dti": dti, "emp_length_years": float(exp), "loan_amnt": loan, "annual_inc": inc}
        pd_ = float(predict_pd(model, cal, make_row(features, prof, over, grade))[1][0])
        pd_g = float(predict_pd(model, cal, make_row(features, prof, {}, grade))[1][0])
        k = st.columns(3)
        k[0].metric("Xác suất vỡ nợ (PD)", pct(pd_), f"{100 * (pd_ - pd_g):+.1f} điểm % so với hạng {grade} điển hình")
        k[1].metric("Gấp bao nhiêu lần mức trung bình", f"{pd_ / max(base_rate, 1e-9):.2f}x", f"trung bình Train {pct(base_rate)}")
        if lgd is not None: k[2].metric("Tổn thất kỳ vọng (EL)", money(pd_ * lgd * loan), f"LGD {pct(lgd)}")
        caution("Lãi suất và điểm FICO được lấy theo mức điển hình của hạng đã chọn. Kết quả là mối liên hệ mô hình học từ dữ liệu quan sát, không phải bằng chứng rằng đổi DTI sẽ làm thay đổi hành vi trả nợ.")

    with tab2:
        t = da.read_csv("reports/tables/scenario_cases.csv")
        if t is None:
            t = evaluate_scenarios(model, cal, features, prof, DEFAULT_SCENARIOS, lgd)
        show = t.rename(columns={"scenario": "Tình huống", "grade": "Hạng", "dti": "DTI (%)", "emp_length_years": "Kinh nghiệm (năm)", "pd": "PD",
                                 "pd_grade_baseline": "PD hạng điển hình", "delta_vs_grade_pp": "Chênh lệch (điểm %)", "ratio_vs_portfolio": "Gấp TB (x)",
                                 "risk_level": "Mức rủi ro", "expected_loss": "EL ($)", "loan_amnt": "Vay ($)", "annual_inc": "Thu nhập ($)"})
        fig = px.bar(show.sort_values("PD"), x="PD", y="Tình huống", orientation="h", color="Mức rủi ro", color_discrete_sequence=px.colors.sequential.Reds[2:])
        fig.update_layout(height=420, xaxis_tickformat=".0%", margin=dict(l=0, r=0, t=10, b=0), yaxis_title=None); st.plotly_chart(fig)
        st.dataframe(show.round(4), hide_index=True)
        st.caption("Cột 'Chênh lệch' so tình huống với một khách hàng cùng hạng nhưng có DTI và kinh nghiệm điển hình của tập Train. Mức rủi ro so với tỷ lệ vỡ nợ trung bình của tập Train.")

    with tab3:
        sw = da.read_csv("reports/tables/dti_sweep.csv")
        if sw is None:
            sw = dti_sweep(model, cal, features, prof)
        g1, g2 = st.columns(2)
        gsel = g1.multiselect("Hạng", sorted(sw["grade"].unique()), default=sorted(sw["grade"].unique()))
        esel = g2.multiselect("Kinh nghiệm (năm)", sorted(sw["emp_length_years"].unique()), default=sorted(sw["emp_length_years"].unique()))
        d = sw[sw["grade"].isin(gsel) & sw["emp_length_years"].isin(esel)].assign(Nhóm=lambda x: "Hạng " + x["grade"] + " · " + x["emp_length_years"].astype(int).astype(str) + " năm")
        fig = px.line(d, x="dti", y="pd", color="Nhóm", markers=False)
        fig.update_layout(height=420, yaxis_tickformat=".0%", margin=dict(l=0, r=0, t=10, b=0), xaxis_title="DTI (%)", yaxis_title="PD"); st.plotly_chart(fig)
        caution("Các đường cong cho thấy PD thay đổi thế nào khi chỉ DTI thay đổi (các biến khác giữ ở mức điển hình của hạng). Nếu các đường hầu như phẳng hoặc cắt nhau, đó là kết quả của dữ liệu, không phải lỗi hiển thị.")

    with tab4:
        st.write("Nếu DTI của **mọi** khách hàng trong tập Test cùng tăng thêm X điểm % (lãi suất tăng, thu nhập giảm, vay thêm...), PD và tổn thất kỳ vọng của danh mục thay đổi bao nhiêu?")
        stt, sg = da.read_csv("reports/tables/dti_stress_test.csv"), da.read_csv("reports/tables/dti_stress_by_grade.csv")
        if stt is None:
            da.need_pipeline("stress test DTI")
        else:
            c = st.columns(len(stt))
            for col, (_, r) in zip(c, stt.iterrows()):
                col.metric(f"DTI +{int(r['dti_shift_pp'])} điểm", pct(r["mean_pd"]), f"{r['delta_pd_pp']:+.1f} điểm % PD" if r["dti_shift_pp"] else "mốc gốc")
            fig = px.bar(stt, x="dti_shift_pp", y=["mean_pd", "share_dti_ge_36"], barmode="group", color_discrete_sequence=["#b83227", "#14213d"])
            fig.for_each_trace(lambda t: t.update(name={"mean_pd": "PD trung bình", "share_dti_ge_36": "Tỷ lệ khách có DTI từ 36%"}[t.name]))
            fig.update_layout(height=340, yaxis_tickformat=".0%", margin=dict(l=0, r=0, t=10, b=0), xaxis_title="DTI tăng thêm (điểm %)", yaxis_title=None, legend_title=None)
            st.plotly_chart(fig)
            if sg is not None:
                f2 = px.line(sg, x="dti_shift_pp", y="pd", color="grade", markers=True); f2.update_layout(height=320, yaxis_tickformat=".0%", margin=dict(l=0, r=0, t=10, b=0), xaxis_title="DTI tăng thêm (điểm %)", yaxis_title="PD trung bình")
                st.plotly_chart(f2)
            st.dataframe(stt.round(4), hide_index=True)
            caution("Stress test chỉ thay đổi DTI và các biến suy ra từ DTI; các biến khác giữ nguyên. Đây là kịch bản giả định, không phải dự báo.")
    with tab5:
        pol = da.read_csv("reports/tables/dti_cutoff_policy.csv")
        if pol is None:
            da.need_pipeline("phân tích ngưỡng DTI")
        else:
            st.write("Nếu từ chối mọi hồ sơ có DTI từ ngưỡng trở lên (chỉ xét DTI): giữ lại bao nhiêu hồ sơ, tỷ lệ vỡ nợ nhóm được duyệt là bao nhiêu và chặn được bao nhiêu khoản xấu?")
            fig = px.line(pol, x="dti_cutoff", y=["approved_share", "approved_default_rate", "defaults_rejected_share"], markers=True, color_discrete_sequence=["#14213d", "#b83227", "#1f7a6d"])
            fig.for_each_trace(lambda t: t.update(name={"approved_share": "Tỷ lệ hồ sơ được duyệt", "approved_default_rate": "Vỡ nợ nhóm được duyệt", "defaults_rejected_share": "Khoản xấu bị chặn"}[t.name]))
            fig.update_layout(height=360, yaxis_tickformat=".0%", margin=dict(l=0, r=0, t=10, b=0), xaxis_title="Ngưỡng DTI (%)", yaxis_title=None, legend_title=None)
            st.plotly_chart(fig); st.dataframe(pol.round(4), hide_index=True)
            caution("Chỉ phản ánh DTI trên khoản vay đã được LendingClub duyệt. Ngưỡng thực tế còn phụ thuộc lợi nhuận, quy định và các biến khác.")
