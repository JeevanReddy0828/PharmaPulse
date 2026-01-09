from __future__ import annotations
import pandas as pd
from pharmapulse.config import PATHS
from pharmapulse.utils import clean_text, parse_date

REQUIRED_COLS = ["drugName", "condition", "review", "rating", "date", "usefulCount"]

def build_silver(bronze_path=None) -> str:
    bronze_path = bronze_path or (PATHS.data_bronze / "reviews.parquet")
    PATHS.data_silver.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(bronze_path)

    # Normalize column names if needed
    df.columns = [c.strip() for c in df.columns]

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing expected columns: {missing}. Found: {list(df.columns)}")

    df["review"] = df["review"].astype(str).map(clean_text)
    df["condition"] = df["condition"].astype(str).map(lambda x: clean_text(x).title())
    df["drugName"] = df["drugName"].astype(str).map(lambda x: clean_text(x).title())

    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["usefulCount"] = pd.to_numeric(df["usefulCount"], errors="coerce").fillna(0).astype(int)

    df["dt"] = df["date"].map(parse_date)
    df["year"] = df["dt"].map(lambda d: d.year if d else None)

    # Basic filtering
    df = df.dropna(subset=["rating"])
    df = df[df["review"].str.len() >= 10]

    out = PATHS.data_silver / "reviews_clean.parquet"
    df.to_parquet(out, index=False)
    return str(out)
