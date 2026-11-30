import glob
import os

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Solar PV & Weather", layout="wide")
st.title("Solar PV and Bhubaneswar Weather")

BASE = os.path.dirname(os.path.abspath(__file__))


def find_csv(keyword):
    files = glob.glob(os.path.join(BASE, "**", "*.csv"), recursive=True)
    for f in files:
        if keyword in os.path.basename(f).lower():
            return f
    return None


@st.cache_data
def load(path):
    df = pd.read_csv(path, parse_dates=["date"])
    return df.set_index("date")


pv_path = find_csv("solar")
wx_path = find_csv("weather")

if pv_path is None or wx_path is None:
    st.error("CSV file not found. Keep 'solar' and 'weather' in the CSV file names.")
    st.stop()

pv = load(pv_path)
wx = load(wx_path)

tab1, tab2 = st.tabs(["Solar PV (2024)", "Weather (2026)"])

with tab1:
    col = st.selectbox("Column", pv.columns, key="pv")
    st.line_chart(pv[col])
    st.dataframe(pv.describe())

with tab2:
    col = st.selectbox("Column", wx.columns, key="wx")
    st.line_chart(wx[col])
    st.dataframe(wx.describe())
