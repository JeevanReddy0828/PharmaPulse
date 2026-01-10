from __future__ import annotations
import pandas as pd
import numpy as np
from pharmapulse.config import PATHS

def recommend_for_condition(condition: str, top_k: int = 10, min_reviews: int = 50) -> pd.DataFrame:
    """Simple, resume-friendly recommender:
    rank drugs by a Bayesian-adjusted rating within a condition.
    """
    df = pd.read_parquet(PATHS.data_silver / "reviews_clean.parquet")
    sub = df[df["condition"].str.lower() == condition.lower()].copy()
    if sub.empty:
        return pd.DataFrame()

    agg = (
        sub.groupby("drugName")
        .agg(n=("rating", "size"), mean=("rating", "mean"))
        .reset_index()
    )
    agg = agg[agg["n"] >= min_reviews].copy()
    if agg.empty:
        return pd.DataFrame()

    # Bayesian adjustment to avoid small-sample bias
    global_mean = float(sub["rating"].mean())
    m = float(min_reviews)
    agg["bayes_score"] = (agg["n"]/(agg["n"]+m))*agg["mean"] + (m/(agg["n"]+m))*global_mean

    out = agg.sort_values("bayes_score", ascending=False).head(top_k)
    return out.reset_index(drop=True)
