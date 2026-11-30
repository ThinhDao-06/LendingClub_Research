import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
from streamlit.runtime import exists as _in_streamlit

# Chạy bằng "python app/main.py" (hoặc nút Run của VS Code) thì tự mở lại bằng streamlit.
if not _in_streamlit():
    import subprocess
    cred = Path.home() / ".streamlit" / "credentials.toml"      # bỏ qua câu hỏi email của Streamlit
    if not cred.exists():
        cred.parent.mkdir(parents=True, exist_ok=True)
        cred.write_text('[general]\nemail = ""\n', encoding="utf-8")
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve())], cwd=str(ROOT))
    sys.exit(0)

from app.ui import apply_theme
from app.views import overview, predict, scenarios_view, eda_view, models_view, external_view, risk, loss, dataset

PAGES = {
    "Tổng quan": overview.render,
    "Chấm điểm hồ sơ vay": predict.render,
    "Kịch bản: DTI & kinh nghiệm": scenarios_view.render,
    "EDA: vai trò của DTI": eda_view.render,
    "So sánh mô hình": models_view.render,
    "Kiểm chứng dữ liệu ngoài": external_view.render,
    "Phân tích rủi ro": risk.render,
    "Expected Loss": loss.render,
    "Dữ liệu & kiểm soát leakage": dataset.render,
}

st.set_page_config(page_title="Rủi ro vỡ nợ tín dụng · LendingClub", layout="wide")
apply_theme()
with st.sidebar:
    st.markdown("### Rủi ro vỡ nợ tín dụng")
    st.caption("Đồ án 1 · Nhóm 7 · DHKL18A2HN")
    choice = st.radio("Điều hướng", list(PAGES), label_visibility="collapsed")
PAGES[choice]()
