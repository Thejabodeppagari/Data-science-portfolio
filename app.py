"""
Medical Inventory Optimization — Streamlit Dashboard
Real-time tracking, demand forecasting, and inventory analytics.
Run: streamlit run dashboard/app.py
"""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ── Path setup ───────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BASE_DIR))

DATA_FILE    = BASE_DIR / "data" / "inventory_data.csv"
FORECAST_FILE = BASE_DIR / "data" / "forecast_output.csv"
MODEL_FILE   = BASE_DIR / "models" / "trained_model.pkl"

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Medical Inventory Dashboard",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Styling ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #1e3a5f, #2a5298);
        padding: 1.2rem;
        border-radius: 12px;
        color: white;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-value { font-size: 2rem; font-weight: 700; }
    .metric-label { font-size: 0.85rem; opacity: 0.8; }
    .alert-red    { background: #7f1d1d; border-left: 4px solid #ef4444; padding: 0.8rem; border-radius: 6px; }
    .alert-yellow { background: #78350f; border-left: 4px solid #f59e0b; padding: 0.8rem; border-radius: 6px; }
</style>
""", unsafe_allow_html=True)


# ── Data Loaders ─────────────────────────────────────────────────────────────

@st.cache_data
def load_inventory():
    if DATA_FILE.exists():
        df = pd.read_csv(DATA_FILE, parse_dates=["date"])
        return df
    # Demo data
    np.random.seed(42)
    dates = pd.date_range("2022-01-01", "2023-12-31", freq="MS")
    drugs = ["Paracetamol", "Amoxicillin", "Metformin", "Ibuprofen", "Atorvastatin"]
    regions = ["North", "South", "East", "West"]
    rows = []
    for d in drugs:
        for r in regions:
            base = np.random.randint(200, 800)
            trend = np.linspace(0, 50, len(dates))
            seasonal = 30 * np.sin(np.arange(len(dates)) * 2 * np.pi / 12)
            noise = np.random.normal(0, 20, len(dates))
            qty = (base + trend + seasonal + noise).clip(50).astype(int)
            stock = (qty * np.random.uniform(1.2, 2.0, len(dates))).astype(int)
            for i, dt in enumerate(dates):
                rows.append({"date": dt, "drug_id": d, "drug_name": d, "region": r,
                             "quantity_sold": qty[i], "stock_level": stock[i]})
    return pd.DataFrame(rows)


@st.cache_data
def load_forecast():
    if FORECAST_FILE.exists():
        return pd.read_csv(FORECAST_FILE, parse_dates=["forecast_date"])
    return pd.DataFrame()


# ── Sidebar ───────────────────────────────────────────────────────────────────

def sidebar_filters(df: pd.DataFrame):
    st.sidebar.header("🔍 Filters")
    drugs   = ["All"] + sorted(df["drug_id"].unique().tolist())
    regions = ["All"] + sorted(df["region"].unique().tolist())
    sel_drug   = st.sidebar.selectbox("Drug", drugs)
    sel_region = st.sidebar.selectbox("Region", regions)
    date_range = st.sidebar.date_input(
        "Date Range",
        value=[df["date"].min(), df["date"].max()],
    )
    return sel_drug, sel_region, date_range


def apply_filters(df, drug, region, date_range):
    if drug != "All":
        df = df[df["drug_id"] == drug]
    if region != "All":
        df = df[df["region"] == region]
    if len(date_range) == 2:
        df = df[(df["date"] >= pd.Timestamp(date_range[0])) &
                (df["date"] <= pd.Timestamp(date_range[1]))]
    return df


# ── KPI Cards ─────────────────────────────────────────────────────────────────

def kpi_cards(df: pd.DataFrame):
    total_sold    = df["quantity_sold"].sum()
    avg_stock     = df["stock_level"].mean()
    stockout_risk = (df["stock_level"] < df["quantity_sold"] * 0.5).sum()
    drugs_tracked = df["drug_id"].nunique()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("📦 Total Units Sold",  f"{total_sold:,}")
    with c2:
        st.metric("🏥 Avg Stock Level",   f"{avg_stock:,.0f}")
    with c3:
        st.metric("⚠️ Stockout Risk Events", stockout_risk)
    with c4:
        st.metric("💊 Drugs Tracked",     drugs_tracked)


# ── Charts ────────────────────────────────────────────────────────────────────

def demand_trend_chart(df: pd.DataFrame):
    st.subheader("📈 Demand Trend Over Time")
    agg = df.groupby(["date", "drug_id"])["quantity_sold"].sum().reset_index()
    fig = px.line(agg, x="date", y="quantity_sold", color="drug_id",
                  labels={"quantity_sold": "Units Sold", "date": "Date"},
                  template="plotly_dark")
    fig.update_layout(height=380, margin=dict(l=0, r=0, t=30, b=0))
    st.plotly_chart(fig, use_container_width=True)


def stock_vs_demand_chart(df: pd.DataFrame):
    st.subheader("📊 Stock Level vs Demand (Latest Month)")
    latest = df[df["date"] == df["date"].max()]
    agg    = latest.groupby("drug_id").agg(
        stock=("stock_level", "sum"),
        sold=("quantity_sold", "sum"),
    ).reset_index()

    fig = go.Figure()
    fig.add_bar(x=agg["drug_id"], y=agg["stock"], name="Stock Level", marker_color="#3b82f6")
    fig.add_bar(x=agg["drug_id"], y=agg["sold"],  name="Quantity Sold", marker_color="#f59e0b")
    fig.update_layout(barmode="group", template="plotly_dark",
                      height=360, margin=dict(l=0, r=0, t=30, b=0))
    st.plotly_chart(fig, use_container_width=True)


def regional_heatmap(df: pd.DataFrame):
    st.subheader("🗺️ Regional Demand Heatmap")
    pivot = df.pivot_table(values="quantity_sold", index="region", columns="drug_id", aggfunc="sum")
    fig   = px.imshow(pivot, color_continuous_scale="Blues", template="plotly_dark",
                      labels=dict(color="Units Sold"))
    fig.update_layout(height=320, margin=dict(l=0, r=0, t=30, b=0))
    st.plotly_chart(fig, use_container_width=True)


def forecast_chart(forecast_df: pd.DataFrame):
    if forecast_df.empty:
        st.info("Run `python models/forecasting_model.py` to generate forecasts.")
        return
    st.subheader("🔮 3-Month Demand Forecast")
    fig = px.bar(
        forecast_df.groupby(["forecast_date", "drug_id"])["forecasted_qty"].sum().reset_index(),
        x="forecast_date", y="forecasted_qty", color="drug_id",
        labels={"forecasted_qty": "Forecasted Units"},
        template="plotly_dark",
    )
    fig.update_layout(height=360, margin=dict(l=0, r=0, t=30, b=0))
    st.plotly_chart(fig, use_container_width=True)


def stockout_alerts(df: pd.DataFrame):
    st.subheader("🚨 Stockout Risk Alerts")
    latest = df[df["date"] == df["date"].max()].copy()
    latest["risk_ratio"] = latest["stock_level"] / (latest["quantity_sold"] + 1)
    at_risk = latest[latest["risk_ratio"] < 1.5].sort_values("risk_ratio")

    if at_risk.empty:
        st.success("✅ No immediate stockout risks detected.")
    else:
        for _, row in at_risk.iterrows():
            level = "🔴 CRITICAL" if row["risk_ratio"] < 1.0 else "🟡 WARNING"
            st.warning(
                f"{level} — **{row['drug_id']}** in **{row['region']}** | "
                f"Stock: {row['stock_level']:,} | Sold: {row['quantity_sold']:,} | "
                f"Ratio: {row['risk_ratio']:.2f}"
            )


# ── Main App ──────────────────────────────────────────────────────────────────

def main():
    st.title("💊 Medical Inventory Optimization Dashboard")
    st.caption("Real-time inventory tracking and demand forecasting")

    df          = load_inventory()
    forecast_df = load_forecast()

    drug, region, date_range = sidebar_filters(df)
    filtered = apply_filters(df, drug, region, date_range)

    kpi_cards(filtered)
    st.divider()

    col1, col2 = st.columns([2, 1])
    with col1:
        demand_trend_chart(filtered)
    with col2:
        stockout_alerts(filtered)

    st.divider()

    col3, col4 = st.columns(2)
    with col3:
        stock_vs_demand_chart(filtered)
    with col4:
        regional_heatmap(filtered)

    st.divider()
    forecast_chart(forecast_df)

    with st.expander("📋 Raw Data"):
        st.dataframe(filtered.tail(100), use_container_width=True)


if __name__ == "__main__":
    main()
