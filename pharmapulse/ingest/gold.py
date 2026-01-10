from __future__ import annotations
import pandas as pd
from pharmapulse.config import PATHS

def build_gold(silver_path=None) -> str:
    silver_path = silver_path or (PATHS.data_silver / "reviews_clean.parquet")
    PATHS.data_gold.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(silver_path)

    # Aggregations for client-style figures
    by_cond = (
        df.groupby("condition")
        .agg(n_reviews=("review", "size"), avg_rating=("rating", "mean"))
        .reset_index()
        .sort_values("n_reviews", ascending=False)
    )

    by_drug_cond = (
        df.groupby(["condition", "drugName"])
        .agg(n_reviews=("review", "size"), avg_rating=("rating", "mean"))
        .reset_index()
        .sort_values(["condition", "n_reviews"], ascending=[True, False])
    )

    out = PATHS.data_gold / "analytics.parquet"
    # Store as a dict of tables using a single file name convention
    # (simple approach: write multiple parquet files)
    by_cond.to_parquet(PATHS.data_gold / "by_condition.parquet", index=False)
    by_drug_cond.to_parquet(PATHS.data_gold / "by_drug_condition.parquet", index=False)
    return str(out)
