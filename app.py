"""
Smart AI Expense Tracker — Interactive Dashboard

Run with:  streamlit run app.py

Upload a raw transaction CSV (columns: date, description, amount) and this
app will automatically clean it, categorize every transaction with the
trained ML model, flag anomalies, and forecast next month's spending.
"""

import re
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import LabelEncoder

sns.set_style("whitegrid")

st.set_page_config(
    page_title="Smart AI Expense Tracker",
    page_icon="💰",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load("expense_categorizer_model.pkl")


@st.cache_data
def load_sample_data():
    return pd.read_csv("expense_data_raw.csv")


# ---------------------------------------------------------------------------
# Cleaning pipeline (same logic as notebook 1, condensed for the app)
# ---------------------------------------------------------------------------

def parse_messy_date(value):
    value = str(value).strip()
    for fmt in ["%Y-%m-%d", "%m/%d/%Y", "%d-%m-%Y", "%B %d, %Y"]:
        try:
            return pd.to_datetime(value, format=fmt)
        except ValueError:
            continue
    # last resort: let pandas guess
    return pd.to_datetime(value, errors="coerce")


def clean_merchant(desc):
    desc = re.sub(r"#?\d{3,}", "", desc)
    desc = re.sub(r"\*+", " ", desc)
    desc = re.sub(r"\s+", " ", desc).strip()
    return desc


def clean_amount(value):
    if isinstance(value, str):
        value = value.replace("$", "").replace(",", "").strip()
    try:
        return float(value)
    except (ValueError, TypeError):
        return np.nan


def clean_transactions(df_raw):
    df = df_raw.copy()
    df.columns = [c.strip().lower() for c in df.columns]

    required = {"date", "description", "amount"}
    missing = required - set(df.columns)
    if missing:
        st.error(
            f"Your file is missing required column(s): {', '.join(missing)}. "
            f"Expected columns: date, description, amount (category is optional)."
        )
        st.stop()

    df = df.drop_duplicates().reset_index(drop=True)
    df = df.dropna(subset=["amount", "date", "description"]).reset_index(drop=True)

    df["date"] = df["date"].apply(parse_messy_date)
    df = df.dropna(subset=["date"]).reset_index(drop=True)

    df["description"] = df["description"].astype(str).str.strip().str.upper()
    df["merchant_clean"] = df["description"].apply(clean_merchant)

    df["amount"] = df["amount"].apply(clean_amount)
    df = df.dropna(subset=["amount"]).reset_index(drop=True)

    check_cols = ["date", "merchant_clean", "amount"]
    df = df.drop_duplicates(subset=check_cols).reset_index(drop=True)

    return df.sort_values("date").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Categorization, anomaly detection, forecasting
# ---------------------------------------------------------------------------

def categorize(df, model):
    df = df.copy()
    predictions = model.predict(df["description"])
    probabilities = model.predict_proba(df["description"])
    confidences = probabilities.max(axis=1)

    df["predicted_category"] = predictions
    df["confidence"] = confidences
    df["needs_review"] = df["confidence"] < 0.5
    return df


def detect_anomalies(df):
    df = df.copy()
    group_mean = df.groupby("predicted_category")["amount"].transform("mean")
    group_std = df.groupby("predicted_category")["amount"].transform("std")
    df["z_score"] = ((df["amount"] - group_mean) / group_std).fillna(0)
    df["is_anomaly_zscore"] = df["z_score"].abs() > 3

    le = LabelEncoder()
    category_encoded = le.fit_transform(df["predicted_category"])
    features = np.column_stack([df["amount"].values, category_encoded])
    iso = IsolationForest(contamination=0.05, random_state=42)
    df["is_anomaly_isoforest"] = iso.fit_predict(features) == -1

    df["is_anomaly"] = df["is_anomaly_zscore"] | df["is_anomaly_isoforest"]
    return df


def forecast_next_month(df):
    monthly = df.groupby(df["date"].dt.to_period("M"))["amount"].sum().sort_index()
    if len(monthly) < 2:
        return monthly, None
    X = np.arange(len(monthly)).reshape(-1, 1)
    y = monthly.values
    model = LinearRegression().fit(X, y)
    forecast = model.predict([[len(monthly)]])[0]
    return monthly, forecast


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

st.title("💰 Smart AI Expense Tracker")
st.caption(
    "Upload raw transactions and let the AI categorize, flag anomalies, "
    "and forecast your spending — automatically."
)

with st.sidebar:
    st.header("1. Get your data in")
    uploaded_file = st.file_uploader("Upload a transaction CSV", type=["csv"])
    use_sample = st.checkbox("Use sample demo data instead", value=not uploaded_file)
    st.caption("Required columns: `date`, `description`, `amount`")

if uploaded_file is not None and not use_sample:
    df_raw = pd.read_csv(uploaded_file)
elif use_sample:
    df_raw = load_sample_data()
else:
    st.info("👈 Upload a CSV or check 'Use sample demo data' to get started.")
    st.stop()

df_clean = clean_transactions(df_raw)

model = load_model()
df = categorize(df_clean, model)
df = detect_anomalies(df)

with st.sidebar:
    st.header("2. Filter")
    date_range = st.date_input(
        "Date range",
        value=(df["date"].min().date(), df["date"].max().date()),
    )
    categories_selected = st.multiselect(
        "Categories",
        options=sorted(df["predicted_category"].unique()),
        default=sorted(df["predicted_category"].unique()),
    )

if len(date_range) == 2:
    start, end = date_range
    df = df[(df["date"].dt.date >= start) & (df["date"].dt.date <= end)]
df = df[df["predicted_category"].isin(categories_selected)]

if df.empty:
    st.warning("No transactions match the current filters.")
    st.stop()

# ---------------------------------------------------------------------------
# Top metrics
# ---------------------------------------------------------------------------

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Spend", f"${df['amount'].sum():,.2f}")
col2.metric("Transactions", f"{len(df):,}")
col3.metric("Avg Transaction", f"${df['amount'].mean():,.2f}")
col4.metric("Needs Review", int(df["needs_review"].sum()))

st.divider()

tab_overview, tab_transactions, tab_anomalies, tab_forecast = st.tabs(
    ["📊 Overview", "🧾 Transactions", "🚨 Anomalies", "🔮 Forecast"]
)

# ---------------------------------------------------------------------------
# Overview tab
# ---------------------------------------------------------------------------

with tab_overview:
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Spending by Category")
        cat_totals = df.groupby("predicted_category")["amount"].sum().sort_values(ascending=False)
        st.bar_chart(cat_totals)

    with c2:
        st.subheader("Top 10 Merchants")
        merchant_totals = (
            df.groupby("merchant_clean")["amount"].sum().sort_values(ascending=False).head(10)
        )
        st.bar_chart(merchant_totals)

    st.subheader("Monthly Spending Trend")
    monthly = df.groupby(df["date"].dt.to_period("M"))["amount"].sum()
    monthly.index = monthly.index.astype(str)
    st.line_chart(monthly)

    if "category" in df.columns:
        st.subheader("Model accuracy on this file")
        st.caption(
            "This file included a ground-truth `category` column, so here's how "
            "well the AI's predictions matched it."
        )
        accuracy = (df["predicted_category"] == df["category"]).mean()
        st.metric("Categorization accuracy", f"{accuracy:.1%}")

# ---------------------------------------------------------------------------
# Transactions tab
# ---------------------------------------------------------------------------

with tab_transactions:
    st.subheader("Categorized transactions")
    show_only_review = st.checkbox("Show only low-confidence predictions (needs review)")
    display_df = df[df["needs_review"]] if show_only_review else df

    st.dataframe(
        display_df[
            ["date", "description", "amount", "predicted_category", "confidence", "needs_review"]
        ].sort_values("date", ascending=False),
        width='stretch',
        hide_index=True,
    )

    csv_download = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download categorized transactions as CSV",
        data=csv_download,
        file_name="categorized_transactions.csv",
        mime="text/csv",
    )

# ---------------------------------------------------------------------------
# Anomalies tab
# ---------------------------------------------------------------------------

with tab_anomalies:
    anomalies = df[df["is_anomaly"]].sort_values("amount", ascending=False)
    st.subheader(f"Flagged anomalies ({len(anomalies)})")
    st.caption(
        "Transactions flagged as unusual by a per-category z-score check and/or "
        "an Isolation Forest model — worth a second look."
    )

    if anomalies.empty:
        st.success("No anomalies detected in the current selection.")
    else:
        st.dataframe(
            anomalies[["date", "description", "amount", "predicted_category", "z_score"]],
            width='stretch',
            hide_index=True,
        )

        fig, ax = plt.subplots(figsize=(10, 4))
        normal = df[~df["is_anomaly"]]
        ax.scatter(normal["date"], normal["amount"], alpha=0.4, s=20, color="steelblue", label="Normal")
        ax.scatter(
            anomalies["date"], anomalies["amount"], color="crimson", s=70,
            edgecolor="black", label="Anomaly", zorder=5,
        )
        ax.set_xlabel("Date")
        ax.set_ylabel("Amount ($)")
        ax.legend()
        plt.xticks(rotation=45)
        st.pyplot(fig)

# ---------------------------------------------------------------------------
# Forecast tab
# ---------------------------------------------------------------------------

with tab_forecast:
    st.subheader("Next month's spending forecast")
    monthly_totals, forecast = forecast_next_month(df)

    if forecast is None:
        st.info("Need at least 2 months of data to generate a forecast.")
    else:
        st.metric("Forecasted next month spend", f"${forecast:,.2f}")

        chart_data = monthly_totals.copy()
        chart_data.index = chart_data.index.astype(str)
        st.bar_chart(chart_data)

        st.caption(
            "⚠️ This is a simple linear trend forecast — it doesn't account for "
            "seasonality or one-off large purchases. Treat it as a rough estimate, "
            "not a guarantee."
        )

st.divider()
st.caption(
    "Smart AI Expense Tracker — categorization, anomaly detection, and forecasting "
    "are automated estimates, not financial advice."
)
