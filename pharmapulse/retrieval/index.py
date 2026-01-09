from __future__ import annotations
from pathlib import Path
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from pharmapulse.config import PATHS

def build_index(silver_path: str | None = None, max_docs: int = 120000) -> dict:
    silver_path = silver_path or str(PATHS.data_silver / "reviews_clean.parquet")
    df = pd.read_parquet(silver_path)
    if len(df) > max_docs:
        df = df.sample(max_docs, random_state=42)

    texts = df["review"].astype(str).tolist()
    meta = df[["drugName", "condition", "rating", "usefulCount", "year"]].copy()

    vec = TfidfVectorizer(stop_words="english", max_features=60000, ngram_range=(1,2), min_df=3)
    X = vec.fit_transform(texts)

    nn = NearestNeighbors(n_neighbors=10, metric="cosine")
    nn.fit(X)

    out_dir = PATHS.artifacts / "retrieval"
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(vec, out_dir / "tfidf.joblib")
    joblib.dump(nn, out_dir / "nn.joblib")
    meta.to_parquet(out_dir / "meta.parquet", index=False)
    # save texts separately (parquet doesn't like huge single column sometimes)
    pd.Series(texts, name="review").to_parquet(out_dir / "texts.parquet", index=False)

    return {"index_dir": str(out_dir), "n_docs": len(df)}
