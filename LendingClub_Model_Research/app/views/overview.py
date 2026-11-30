import streamlit as st
import plotly.express as px
from app import data_access as da
from app.ui import kpi, pct, num, caution


def render():
    st.title("Hồ sơ vay này có vỡ nợ không, và vì sao?")
    st.write("Dự báo khả năng khoản vay LendingClub bị Charged Off bằng thông tin có tại thời điểm cấp vay, kèm hiệu chỉnh xác suất, scorecard và tổn thất kỳ vọng.")
    ev = da.read_json("experiments/06_final_evaluation.json")
    if not ev:
        da.need_pipeline("kết quả thực nghiệm"); return
    win = ev["selected_model"]; tm = ev["test_metrics"][win]; split = ev["split"]
    c = st.columns(4)
    kpi(c[0], "Mô hình được chọn", win.replace("_", " "), "chọn theo PR-AUC trên Validation")
    kpi(c[1], "ROC-AUC (Test)", num(tm["roc_auc"]), "")
    kpi(c[2], "PR-AUC (Test)", num(tm["pr_auc_average_precision"]), f"tỷ lệ vỡ nợ Test {pct(split['test']['default_rate'])}")
    kpi(c[3], "Số khoản vay Test", f"{split['test']['rows']:,}", f"{split['test']['start'][:7]} → {split['test']['end'][:7]}")
    cmp = da.read_csv("reports/tables/model_comparison.csv")
    if cmp is not None:
        st.subheader("So sánh trên cùng tập Test")
        d = cmp.melt(id_vars="model", value_vars=["test_roc_auc", "test_pr_auc"], var_name="metric", value_name="value")
        d["metric"] = d["metric"].map({"test_roc_auc": "ROC-AUC", "test_pr_auc": "PR-AUC"})
        fig = px.bar(d, x="value", y="model", color="metric", orientation="h", barmode="group", color_discrete_sequence=["#14213d", "#b83227"])
        fig.update_layout(height=420, yaxis={"categoryorder": "total ascending"}, margin=dict(l=0, r=0, t=10, b=0), xaxis_title=None, yaxis_title=None)
        st.plotly_chart(fig)
    st.subheader("Kết quả kiểm định")
    cal, abl, sc, el = (da.read_json("experiments/07_calibration.json"), da.read_json("experiments/08_feature_ablation.json"),
                        da.read_json("experiments/09_scorecard.json"), da.read_json("experiments/11_expected_loss.json"))
    c = st.columns(4)
    if cal: kpi(c[0], "Sai số calibration (ECE)", f"{cal['test_before']['ece']:.3f} → {cal['test_after']['ece']:.3f}", "trước → sau hiệu chỉnh")
    if abl:
        nop = next((r for r in abl if r["feature_set"] == "no_pricing_features"), None)
        if nop: kpi(c[1], "Bỏ grade/sub_grade/int_rate", f"{nop['delta_test_roc_auc_vs_full']:+.3f}", "thay đổi ROC-AUC trên Test")
    if sc: kpi(c[2], "Scorecard KS (Test)", num(sc["test_ks"]), f"{sc['n_variables']} biến WOE")
    if el: kpi(c[3], "Tỷ lệ tổn thất kỳ vọng", pct(el["portfolio"]["expected_loss_rate"]), f"thực tế {pct(el['portfolio'].get('realized_loss_rate'))}")
    caution("Dữ liệu chỉ gồm khoản vay đã kết thúc (Fully Paid / Charged Off) nên có thể lệch chọn mẫu. grade, sub_grade và int_rate phản ánh định giá của LendingClub.")
