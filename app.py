import streamlit as st
import pandas as pd

st.set_page_config(page_title="Solar PV & Weather", layout="wide")
st.title("Solar PV and Bhubaneswar Weather")

@st.cache_data
def load(path):
    df = pd.read_csv(path, parse_dates=["date"])
    return df.set_index("date")

pv = load("solar_pv_clean_daily_2024.csv")
wx = load("bhubaneswar_weather_300_daily_records_estimates.csv")

tab1, tab2 = st.tabs(["Solar PV (2024)", "Weather (2026)"])

with tab1:
    col = st.selectbox("Column", pv.columns, key="pv")
    st.line_chart(pv[col])
    st.dataframe(pv.describe())

with tab2:
    col = st.selectbox("Column", wx.columns, key="wx")
    st.line_chart(wx[col])
    st.dataframe(wx.describe())
