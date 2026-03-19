"""
MySQL Database Connector
Medical Inventory Optimization
"""

import os
import pandas as pd
from pathlib import Path

try:
    import sqlalchemy
    from sqlalchemy import create_engine, text
    HAS_SQLALCHEMY = True
except ImportError:
    HAS_SQLALCHEMY = False


# ── Config from environment variables ────────────────────────────────────────
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "3306")
DB_NAME = os.getenv("DB_NAME", "medical_inventory")
DB_USER = os.getenv("DB_USER", "root")
DB_PASS = os.getenv("DB_PASS", "")


def get_engine():
    """Create SQLAlchemy engine for MySQL."""
    if not HAS_SQLALCHEMY:
        raise ImportError("Install: pip install sqlalchemy pymysql")
    url = f"mysql+pymysql://{DB_USER}:{DB_PASS}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    return create_engine(url, echo=False)


def fetch_inventory_data(engine=None) -> pd.DataFrame:
    """Pull full inventory history from MySQL."""
    if engine is None:
        engine = get_engine()
    query = """
        SELECT
            DATE(transaction_date) AS date,
            drug_id,
            drug_name,
            region,
            SUM(quantity_sold)  AS quantity_sold,
            AVG(stock_level)    AS stock_level
        FROM inventory_transactions
        GROUP BY 1, 2, 3, 4
        ORDER BY 1, 2, 3
    """
    return pd.read_sql(query, engine)


def write_forecast(forecast_df: pd.DataFrame, engine=None):
    """Write forecast results back to MySQL."""
    if engine is None:
        engine = get_engine()
    forecast_df.to_sql(
        "demand_forecasts",
        con=engine,
        if_exists="append",
        index=False,
        method="multi",
    )
    print(f"✅ {len(forecast_df)} rows written to demand_forecasts table")


def create_schema(engine=None):
    """Create tables if they don't exist."""
    if engine is None:
        engine = get_engine()
    ddl = """
    CREATE TABLE IF NOT EXISTS inventory_transactions (
        id               BIGINT AUTO_INCREMENT PRIMARY KEY,
        transaction_date DATE         NOT NULL,
        drug_id          VARCHAR(50)  NOT NULL,
        drug_name        VARCHAR(100),
        region           VARCHAR(50)  NOT NULL,
        quantity_sold    INT          DEFAULT 0,
        stock_level      INT          DEFAULT 0,
        created_at       TIMESTAMP    DEFAULT CURRENT_TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS demand_forecasts (
        id               BIGINT AUTO_INCREMENT PRIMARY KEY,
        forecast_date    DATE         NOT NULL,
        drug_id          VARCHAR(50)  NOT NULL,
        region           VARCHAR(50)  NOT NULL,
        forecasted_qty   INT,
        created_at       TIMESTAMP    DEFAULT CURRENT_TIMESTAMP
    );
    """
    with engine.connect() as conn:
        for stmt in ddl.strip().split(";"):
            if stmt.strip():
                conn.execute(text(stmt))
        conn.commit()
    print("✅ Schema created/verified")


if __name__ == "__main__":
    print("Testing DB connection...")
    try:
        engine = get_engine()
        with engine.connect() as conn:
            result = conn.execute(text("SELECT 1"))
            print("✅ Connected to MySQL successfully!")
    except Exception as e:
        print(f"❌ Connection failed: {e}")
        print("   Set env vars: DB_HOST, DB_PORT, DB_NAME, DB_USER, DB_PASS")
