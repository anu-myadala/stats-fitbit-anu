from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import seaborn as sns
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]

st.set_page_config(page_title="Bimodal Biometrics Dashboard", layout="wide")

@st.cache_data

def load_data() -> pd.DataFrame:
    data_path = PROJECT_ROOT / "data" / "processed" / "daily_with_clusters.csv"
    if data_path.exists():
        return pd.read_csv(data_path)
    return pd.read_csv(PROJECT_ROOT / "data" / "processed" / "daily_biometrics.csv")


df = load_data()

st.title("Bimodal Biometric Warehouse Dashboard")

with st.sidebar:
    st.header("Filters")
    min_date = pd.to_datetime(df["full_date"]).min()
    max_date = pd.to_datetime(df["full_date"]).max()
    date_range = st.date_input("Date range", [min_date, max_date])

filtered = df.copy()
if len(date_range) == 2:
    start, end = date_range
    filtered = filtered[(pd.to_datetime(filtered["full_date"]) >= pd.to_datetime(start)) & (pd.to_datetime(filtered["full_date"]) <= pd.to_datetime(end))]

col1, col2 = st.columns(2)

with col1:
    st.subheader("Protein vs Resting HR")
    fig = px.scatter(
        filtered,
        x="protein_g",
        y="resting_heart_rate",
        color="workout_type",
        hover_data=["full_date"],
    )
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("Sleep Duration Distribution")
    fig2 = px.histogram(filtered, x="sleep_duration_min", color="is_high_protein")
    st.plotly_chart(fig2, use_container_width=True)

st.subheader("Correlation Heatmap")
heat_cols = [
    "total_steps",
    "very_active_minutes",
    "resting_heart_rate",
    "sleep_duration_min",
    "protein_g",
    "carbs_g",
    "fat_g",
]

corr = filtered[heat_cols].corr()
fig3 = px.imshow(corr, text_auto=True, aspect="auto", color_continuous_scale="RdBu_r")
st.plotly_chart(fig3, use_container_width=True)

if "cluster" in filtered.columns:
    st.subheader("Cluster Composition")
    cluster_counts = filtered["cluster"].value_counts().reset_index()
    cluster_counts.columns = ["cluster", "count"]
    fig4 = px.bar(cluster_counts, x="cluster", y="count", text="count")
    st.plotly_chart(fig4, use_container_width=True)
