import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from app import data_access as da
from app.ui import num


def render():
    st.title("So sánh mô hình")
    ev = da.read_json("experiments/06_final_evaluation.json")
    if not ev:
        da.need_pipeline("kết quả đánh giá"); return
    cmp = da.read_csv("reports/tables/model_comparison.csv")
    st.caption(f"Mô hình được chọn: **{ev['selected_model']}** (theo PR-AUC trên Validation). Test chỉ dùng để báo cáo cuối cùng.")
    if cmp is not None:
        show = cmp.rename(columns={"model": "Mô hình", "validation_average_precision": "PR-AUC Val", "threshold": "Ngưỡng", "test_pr_auc": "PR-AUC Test",
                                   "test_roc_auc": "ROC-AUC Test", "test_f1": "F1 Test", "test_brier": "Brier Test", "test_log_loss": "Log-loss Test"})
        keep = [c for c in ["Mô hình", "PR-AUC Val", "PR-AUC Test", "ROC-AUC Test", "F1 Test", "Brier Test", "Log-loss Test", "Ngưỡng"] if c in show.columns]
        st.dataframe(show[keep].round(4), hide_index=True)
    ci = ev.get("selected_model_test_bootstrap_ci")
    if ci and ci["roc_auc_95ci"][0] is not None:
        st.write(f"Khoảng tin cậy 95% (bootstrap) của mô hình được chọn: ROC-AUC {ci['roc_auc_95ci'][0]:.3f} – {ci['roc_auc_95ci'][1]:.3f}; "
                 f"PR-AUC {ci['average_precision_95ci'][0]:.3f} – {ci['average_precision_95ci'][1]:.3f}.")
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["Đường cong", "Mức độ quan trọng của biến", "Lỗi theo nhóm", "Học sâu", "Ổn định theo quý", "Thang baseline"])
    with tab1:
        a, b = st.columns(2)
        for col, name in ((a, "roc_curves_test.png"), (b, "pr_curves_test.png"), (a, "calibration_best_test.png"), (b, "confusion_matrix_best_test.png")):
            p = da.figure_path(name)
            if p: col.image(p)
        p = da.figure_path("calibration_before_after.png")
        if p: st.image(p, caption="Hiệu chỉnh xác suất (fit trên Validation, đo trên Test)")
    with tab2:
        imp = da.read_csv("reports/tables/permutation_importance.csv")
        if imp is not None:
            top = imp.head(15).iloc[::-1]
            fig = px.bar(top, x="importance_mean", y="feature", error_x="importance_std", orientation="h", color_discrete_sequence=["#14213d"])
            fig.update_layout(height=450, margin=dict(l=0, r=0, t=10, b=0), xaxis_title="Giảm PR-AUC khi xáo trộn biến", yaxis_title=None); st.plotly_chart(fig)
    with tab3:
        grp = st.selectbox("Nhóm theo", ["grade", "term", "purpose", "home_ownership"])
        t = da.read_csv(f"reports/tables/error_analysis_by_{grp}.csv")
        if t is not None: st.dataframe(t.round(4), hide_index=True)

    with tab4:
        h = da.read_json("experiments/12_training_curves.json")
        if not h:
            st.info("Chưa có đường cong học sâu. Đặt `include_deep: true` trong `configs/config.yaml` rồi chạy lại pipeline.")
        else:
            st.write("Mạng nơ-ron nhiều lớp ẩn (ReLU, Dropout, AdamW, hàm mất mát binary cross-entropy có trọng số lớp). Dừng sớm trên phần mới nhất của tập Train, "
                     "giảm learning rate khi validation loss đứng yên, và giữ trọng số ở epoch tốt nhất.")
            for name, hist in h.items():
                fig = go.Figure()
                fig.add_scatter(x=hist["epoch"], y=hist["train_loss"], mode="lines+markers", name="Train loss", line_color="#14213d")
                fig.add_scatter(x=hist["epoch"], y=hist["val_loss"], mode="lines+markers", name="Validation loss", line_color="#b83227")
                if hist.get("val_roc_auc"):
                    fig.add_scatter(x=hist["epoch"], y=hist["val_roc_auc"], mode="lines+markers", name="Validation ROC-AUC", line=dict(color="#1f7a6d", dash="dot"), yaxis="y2")
                fig.add_vline(x=hist["best_epoch"], line_dash="dash", annotation_text=f"tốt nhất: epoch {hist['best_epoch']}")
                fig.update_layout(height=340, title=f"{name} · lớp ẩn {hist['hidden_layer_sizes']}", xaxis_title="Epoch", yaxis_title="Log-loss",
                                  yaxis2=dict(title="ROC-AUC", overlaying="y", side="right", showgrid=False), margin=dict(l=0, r=0, t=50, b=0))
                st.plotly_chart(fig)
                i = hist["best_epoch"] - 1
                st.caption(f"Dừng ở epoch {hist['stopped_epoch']} (tốt nhất: {hist['best_epoch']}). Chênh lệch validation − train tại epoch tốt nhất: "
                           f"{hist['val_loss'][i] - hist['train_loss'][i]:+.4f} (càng lớn càng có dấu hiệu quá khớp)."
                           + (f" Dropout {hist['dropout']}, huấn luyện trên {hist['train_rows']:,} khoản vay." if "dropout" in hist else ""))
    with tab5:
        q = da.read_csv("reports/tables/metrics_by_quarter.csv")
        if q is None:
            da.need_pipeline("bảng metric theo quý")
        else:
            fig = px.line(q, x="period", y=["roc_auc", "pr_auc"], markers=True, color_discrete_sequence=["#14213d", "#b83227"])
            fig.update_layout(height=340, margin=dict(l=0, r=0, t=10, b=0), xaxis_title="Quý cấp vay (tập Test)", yaxis_title="Giá trị", legend_title=None)
            st.plotly_chart(fig); st.dataframe(q.round(4), hide_index=True)
            st.caption("Metric tính trên xác suất thô của mô hình được chọn. AUC dao động mạnh giữa các quý là dấu hiệu dữ liệu thay đổi theo thời gian (drift).")
    with tab6:
        t = da.read_csv("reports/tables/baseline_ladder.csv")
        if t is None:
            da.need_pipeline("thang baseline")
        else:
            st.write("Từng bậc thêm một ít thông tin. Mô hình phức tạp chỉ đáng giá nếu hơn rõ rệt các bậc đơn giản, đặc biệt bậc **chỉ hạng tín dụng** và **Logistic đủ biến**.")
            fig = px.bar(t, x="test_roc_auc", y="model", orientation="h", color_discrete_sequence=["#14213d"], text=t["test_roc_auc"].round(3))
            fig.add_vline(x=0.5, line_dash="dash", annotation_text="đoán ngẫu nhiên")
            fig.update_layout(height=420, yaxis=dict(autorange="reversed"), margin=dict(l=0, r=0, t=10, b=0), xaxis_title="ROC-AUC trên Test", yaxis_title=None)
            st.plotly_chart(fig)
            show = t.rename(columns={"model": "Bậc", "n_features": "Số biến", "valid_roc_auc": "ROC-AUC Val", "test_roc_auc": "ROC-AUC Test", "test_pr_auc": "PR-AUC Test",
                                     "test_ks": "KS Test", "test_gini": "Gini Test", "test_brier": "Brier Test", "test_log_loss": "Log-loss Test",
                                     "test_auc_gain_vs_best_simple": "Hơn bậc đơn giản nhất", "test_auc_gain_vs_logistic_full": "Hơn Logistic đủ biến"})
            keep = [c for c in ["Bậc", "Số biến", "ROC-AUC Val", "ROC-AUC Test", "PR-AUC Test", "KS Test", "Brier Test", "Hơn bậc đơn giản nhất", "Hơn Logistic đủ biến"] if c in show.columns]
            st.dataframe(show[keep].round(4), hide_index=True)
            st.caption("Bậc 6 và 7 được hiệu chỉnh xác suất (sigmoid) để so Brier công bằng với các bậc không dùng trọng số lớp. Nếu bậc 7 trùng bậc 6, mô hình được chọn chính là Logistic.")
