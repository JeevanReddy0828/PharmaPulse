from __future__ import annotations
import pandas as pd
import numpy as np
from pharmapulse.config import PATHS
from pharmapulse.stats.testing import two_sample_test, benjamini_hochberg

def compare_two_drugs_for_condition(condition: str, drug_a: str, drug_b: str, min_n=30) -> pd.DataFrame:
    df = pd.read_parquet(PATHS.data_silver / "reviews_clean.parquet")
    sub = df[df["condition"].str.lower() == condition.lower()]
    a = sub[sub["drugName"].str.lower() == drug_a.lower()]["rating"].dropna().to_numpy()
    b = sub[sub["drugName"].str.lower() == drug_b.lower()]["rating"].dropna().to_numpy()
    if len(a) < min_n or len(b) < min_n:
        raise ValueError(f"Not enough samples: {drug_a}={len(a)}, {drug_b}={len(b)} (need >= {min_n})")
    r = two_sample_test(a, b, metric="rating")
    out = pd.DataFrame([{
        "condition": condition,
        "drug_a": drug_a, "drug_b": drug_b,
        "n_a": r.n_a, "n_b": r.n_b,
        "mean_a": r.mean_a, "mean_b": r.mean_b,
        "cohens_d": r.effect_cohens_d,
        "p_value": r.p_value,
        "test": r.test
    }])
    return out

def top_pairwise_tests_for_condition(condition: str, top_n_drugs=6, min_n=50) -> pd.DataFrame:
    df = pd.read_parquet(PATHS.data_silver / "reviews_clean.parquet")
    sub = df[df["condition"].str.lower() == condition.lower()]
    counts = sub["drugName"].value_counts().head(top_n_drugs)
    drugs = counts.index.tolist()

    results = []
    pvals = []
    for i in range(len(drugs)):
        for j in range(i+1, len(drugs)):
            da, db = drugs[i], drugs[j]
            a = sub[sub["drugName"] == da]["rating"].dropna().to_numpy()
            b = sub[sub["drugName"] == db]["rating"].dropna().to_numpy()
            if len(a) < min_n or len(b) < min_n:
                continue
            r = two_sample_test(a, b, metric="rating")
            results.append({
                "condition": condition,
                "drug_a": da, "drug_b": db,
                "n_a": r.n_a, "n_b": r.n_b,
                "mean_a": r.mean_a, "mean_b": r.mean_b,
                "cohens_d": r.effect_cohens_d,
                "p_value": r.p_value,
                "test": r.test
            })
            pvals.append(r.p_value)

    if not results:
        return pd.DataFrame()

    rejected, qvals = benjamini_hochberg(pvals, alpha=0.05)
    out = pd.DataFrame(results)
    out["q_value"] = qvals
    out["significant_bh_0_05"] = rejected
    return out.sort_values("q_value")
