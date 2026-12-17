import os
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CLEAN_FILE = os.path.join(BASE_DIR, "Dataset", "cleaned_outages.csv")

st.set_page_config(page_title="Power Outage Recovery Intelligence", layout="wide")

@st.cache_resource
def load_assets():
    data = pd.read_csv(CLEAN_FILE)
    X = data.drop(columns=["recovery_hours"])
    y_log = np.log1p(data["recovery_hours"])

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["nerc_region", "outage_cause"]),
            ("num", StandardScaler(), ["demand_loss_mw", "customers_affected", "month", "hour", "is_weekend"])
        ]
    )

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(n_estimators=200, random_state=42))
    ])
    model.fit(X, y_log)
    return model, data

model, df = load_assets()

# Header
st.title("⚡ Power Outage Recovery Intelligence")
st.markdown("Estimate **Time to Restoration (ETR)** and benchmark historical power grid resilience.")

# Sidebar Incident Simulator
st.sidebar.header("Outage Incident Parameters")
region = st.sidebar.selectbox("NERC Grid Region", sorted(df["nerc_region"].unique()))
cause = st.sidebar.selectbox("Primary Outage Cause", sorted(df["outage_cause"].unique()))
customers = st.sidebar.number_input("Customers Affected", min_value=0, max_value=5000000, value=50000, step=5000)
demand_loss = st.sidebar.number_input("Demand Loss (MW)", min_value=0.0, max_value=50000.0, value=250.0, step=25.0)
month = st.sidebar.slider("Month of Incident", 1, 12, 7)
hour = st.sidebar.slider("Hour of Day (0-23)", 0, 23, 18)
is_weekend = st.sidebar.selectbox("Weekend Incident?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")

# Run Prediction
input_df = pd.DataFrame([{
    "nerc_region": region,
    "outage_cause": cause,
    "demand_loss_mw": demand_loss,
    "customers_affected": customers,
    "month": month,
    "hour": hour,
    "is_weekend": is_weekend
}])

pred_hours = float(np.expm1(model.predict(input_df)[0]))

# Historical benchmark for the exact same region & cause
subset = df[(df["nerc_region"] == region) & (df["outage_cause"] == cause)]
hist_median = subset["recovery_hours"].median() if len(subset) > 0 else df["recovery_hours"].median()

# KPI Cards
col1, col2, col3 = st.columns(3)
col1.metric("Predicted Restoration Time", f"{pred_hours:.1f} hrs")
col2.metric("Predicted Duration (Days)", f"{pred_hours / 24:.2f} days")
col3.metric("Historical Median (Same Region & Cause)", f"{hist_median:.1f} hrs")

st.divider()

# Interactive Analytics Section
left_col, right_col = st.columns(2)

with left_col:
    st.subheader(f"Median Recovery Hours by Region ({cause})")
    cause_stats = df[df["outage_cause"] == cause].groupby("nerc_region")["recovery_hours"].median()
    st.bar_chart(cause_stats)

with right_col:
    st.subheader(f"Recent Historical Incidents in {region}")
    recent_records = df[df["nerc_region"] == region][
        ["outage_cause", "customers_affected", "demand_loss_mw", "recovery_hours"]
    ].head(10)
    st.dataframe(recent_records, use_container_width=True)
