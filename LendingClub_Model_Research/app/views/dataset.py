import pandas as pd
import streamlit as st
from app import data_access as da
from app.ui import pct
from src.data import LEAKAGE_OR_POST_ORIGINATION, ANALYSIS_ONLY


def render():
    st.title("Dữ liệu & kiểm soát leakage")
    sp, dq = da.read_json("experiments/03_temporal_split.json"), da.read_json("experiments/02_data_quality.json")
    if not sp:
        da.need_pipeline("thông tin dữ liệu"); return
    st.subheader("Chia tập theo thời gian")
    st.dataframe(pd.DataFrame([{"Tập": k, "Số dòng": v["rows"], "Từ": v["start"][:10], "Đến": v["end"][:10], "Tỷ lệ vỡ nợ": pct(v["default_rate"], 2)} for k, v in sp.items()]), hide_index=True)
    st.caption("Chia theo issue_d, không xáo trộn: Train cũ nhất, Test mới nhất. Tất cả khoản vay cùng một tháng nằm trong cùng một tập.")
    if dq:
        c = st.columns(2); td = dq["target_distribution"]
        c[0].metric("Fully Paid (0)", f"{td.get('0', 0):,}"); c[1].metric("Charged Off (1)", f"{td.get('1', 0):,}")
        miss = pd.Series(dq["missing_fraction"]).sort_values(ascending=False).head(12).rename("Tỷ lệ thiếu").to_frame()
        st.subheader("Cột thiếu nhiều nhất"); st.dataframe(miss.style.format("{:.1%}"))
    meta = da.read_json("models/final/model_metadata.json")
    if meta:
        st.subheader("Feature của mô hình cuối cùng")
        st.write(f"**{len(meta['numeric_features'])} biến số:** " + ", ".join(meta["numeric_features"]))
        st.write(f"**{len(meta['categorical_features'])} biến phân loại:** " + ", ".join(meta["categorical_features"]))
    st.subheader("Cột bị cấm đưa vào X")
    st.write(", ".join(sorted(LEAKAGE_OR_POST_ORIGINATION)))
    st.caption("Cột chỉ đọc để phân tích (LGD, vintage, tuổi lịch sử tín dụng), không bao giờ là feature: " + ", ".join(ANALYSIS_ONLY))
