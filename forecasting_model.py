"""
Medical Inventory Optimization — Forecasting Model
INNODATATICS | Jan–Apr 2023
"""

import warnings
import pickle
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

BASE_DIR   = Path(__file__).parent.parent
DATA_FILE  = BASE_DIR / "data" / "inventory_data.csv"
MODEL_FILE = BASE_DIR / "models" / "trained_model.pkl"


# ─────────────────────────────────────────
# DATA LOADING & FEATURE ENGINEERING
# ─────────────────────────────────────────

def load_and_prepare_data(filepath: Path) -> pd.DataFrame:
    """
    Expected CSV columns:
        date, drug_id, drug_name, region, quantity_sold, stock_level
    """
    df = pd.read_csv(filepath, parse_dates=["date"])
    df = df.sort_values(["drug_id", "region", "date"]).reset_index(drop=True)

    # Time features
    df["year"]       = df["date"].dt.year
    df["month"]      = df["date"].dt.month
    df["quarter"]    = df["date"].dt.quarter
    df["day_of_week"] = df["date"].dt.dayofweek
    df["week"]       = df["date"].dt.isocalendar().week.astype(int)

    # Lag features (per drug per region)
    grp = df.groupby(["drug_id", "region"])["quantity_sold"]
    for lag in [1, 2, 3, 6, 12]:
        df[f"lag_{lag}"] = grp.shift(lag)

    # Rolling statistics
    df["rolling_mean_3"]  = grp.transform(lambda x: x.shift(1).rolling(3).mean())
    df["rolling_mean_6"]  = grp.transform(lambda x: x.shift(1).rolling(6).mean())
    df["rolling_std_3"]   = grp.transform(lambda x: x.shift(1).rolling(3).std())

    # Encode categoricals
    le = LabelEncoder()
    df["drug_enc"]   = le.fit_transform(df["drug_id"].astype(str))
    df["region_enc"] = le.fit_transform(df["region"].astype(str))

    df = df.dropna()
    return df


# ─────────────────────────────────────────
# TRAIN / EVAL
# ─────────────────────────────────────────

FEATURE_COLS = [
    "year", "month", "quarter", "day_of_week", "week",
    "lag_1", "lag_2", "lag_3", "lag_6", "lag_12",
    "rolling_mean_3", "rolling_mean_6", "rolling_std_3",
    "stock_level", "drug_enc", "region_enc",
]
TARGET_COL = "quantity_sold"


def train_model(df: pd.DataFrame):
    """Train XGBoost demand forecasting model."""
    try:
        import xgboost as xgb
    except ImportError:
        print("⚠️  XGBoost not found. Install: pip install xgboost")
        return None

    # Temporal train/test split (last 3 months as test)
    cutoff = df["date"].max() - pd.DateOffset(months=3)
    train  = df[df["date"] <= cutoff]
    test   = df[df["date"] >  cutoff]

    X_train, y_train = train[FEATURE_COLS], train[TARGET_COL]
    X_test,  y_test  = test[FEATURE_COLS],  test[TARGET_COL]

    model = xgb.XGBRegressor(
        n_estimators     = 300,
        max_depth        = 6,
        learning_rate    = 0.05,
        subsample        = 0.8,
        colsample_bytree = 0.8,
        random_state     = 42,
        verbosity        = 0,
    )
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    preds = model.predict(X_test)
    mae   = mean_absolute_error(y_test, preds)
    rmse  = np.sqrt(mean_squared_error(y_test, preds))
    mape  = np.mean(np.abs((y_test - preds) / (y_test + 1e-6))) * 100

    print(f"  MAE  : {mae:.2f}")
    print(f"  RMSE : {rmse:.2f}")
    print(f"  MAPE : {mape:.2f}%")

    return model


def save_model(model, path: Path = MODEL_FILE):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"✅ Model saved to: {path}")


def load_model(path: Path = MODEL_FILE):
    with open(path, "rb") as f:
        return pickle.load(f)


# ─────────────────────────────────────────
# FORECAST FUTURE DEMAND
# ─────────────────────────────────────────

def forecast(df: pd.DataFrame, model, horizon_months: int = 3) -> pd.DataFrame:
    """Generate demand forecast for next N months."""
    last_date    = df["date"].max()
    future_dates = pd.date_range(
        start=last_date + pd.DateOffset(months=1),
        periods=horizon_months,
        freq="MS",
    )

    drug_regions = df[["drug_id", "drug_enc", "region", "region_enc"]].drop_duplicates()
    rows = []

    for _, dr in drug_regions.iterrows():
        hist = df[(df["drug_id"] == dr["drug_id"]) & (df["region"] == dr["region"])]
        recent_qty = hist.sort_values("date")["quantity_sold"].values

        for fd in future_dates:
            lags = {f"lag_{i}": recent_qty[-i] if len(recent_qty) >= i else 0 for i in [1,2,3,6,12]}
            roll_vals = recent_qty[-3:] if len(recent_qty) >= 3 else recent_qty
            feat = {
                "year": fd.year, "month": fd.month, "quarter": fd.quarter,
                "day_of_week": fd.dayofweek, "week": fd.isocalendar()[1],
                **lags,
                "rolling_mean_3": np.mean(roll_vals),
                "rolling_mean_6": np.mean(recent_qty[-6:]) if len(recent_qty) >= 6 else np.mean(recent_qty),
                "rolling_std_3":  np.std(roll_vals) if len(roll_vals) > 1 else 0,
                "stock_level":    hist["stock_level"].mean(),
                "drug_enc":       dr["drug_enc"],
                "region_enc":     dr["region_enc"],
            }
            pred = model.predict(pd.DataFrame([feat]))[0]
            rows.append({
                "forecast_date": fd,
                "drug_id":       dr["drug_id"],
                "region":        dr["region"],
                "forecasted_qty": max(0, round(pred)),
            })

    return pd.DataFrame(rows)


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────

if __name__ == "__main__":
    if not DATA_FILE.exists():
        print(f"⚠️  Data file not found: {DATA_FILE}")
        print("    Create data/inventory_data.csv with columns:")
        print("    date, drug_id, drug_name, region, quantity_sold, stock_level")
    else:
        print("Loading data...")
        df = load_and_prepare_data(DATA_FILE)
        print(f"  Rows: {len(df)} | Drugs: {df['drug_id'].nunique()} | Regions: {df['region'].nunique()}")

        print("\nTraining model...")
        model = train_model(df)

        if model:
            save_model(model)

            print("\nGenerating 3-month forecast...")
            forecast_df = forecast(df, model, horizon_months=3)
            out = BASE_DIR / "data" / "forecast_output.csv"
            forecast_df.to_csv(out, index=False)
            print(f"✅ Forecast saved to: {out}")
            print(forecast_df.head(10))
