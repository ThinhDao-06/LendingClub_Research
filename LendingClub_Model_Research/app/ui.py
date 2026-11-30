import streamlit as st

CSS = """
<style>
[data-testid="stSidebar"]{background:#14213d}
[data-testid="stSidebar"] *{color:#e8ecf3}
[data-testid="stSidebar"] .stRadio label{padding:6px 4px}
h1,h2,h3{font-family:Georgia,'Times New Roman',serif;letter-spacing:-.3px}
.kpi{background:#fff;border:1px solid #d9dfe7;border-radius:10px;padding:14px 16px}
.kpi .l{font-size:12px;color:#5b6780}.kpi .v{font-family:Georgia,serif;font-size:30px;line-height:1.2}.kpi .n{font-size:12px;color:#5b6780}
.note{border-left:3px solid #c98a12;background:#fff8e6;padding:8px 12px;border-radius:4px;font-size:13px}
</style>
"""


def apply_theme():
    st.markdown(CSS, unsafe_allow_html=True)


def kpi(col, label, value, note=""):
    col.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div><div class="n">{note}</div></div>', unsafe_allow_html=True)


def pct(x, d=1):
    return "—" if x is None else f"{100 * x:.{d}f}%"


def num(x, d=3):
    return "—" if x is None else f"{x:.{d}f}"


def money(x):
    return "—" if x is None else f"${x:,.0f}"


def caution(text):
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)
