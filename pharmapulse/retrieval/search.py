from __future__ import annotations
import pandas as pd
import joblib
from pharmapulse.config import PATHS

def search(query: str, k: int = 10) -> pd.DataFrame:
    idx_dir = PATHS.artifacts / "retrieval"
    vec = joblib.load(idx_dir / "tfidf.joblib")
    nn = joblib.load(idx_dir / "nn.joblib")
    meta = pd.read_parquet(idx_dir / "meta.parquet")
    texts = pd.read_parquet(idx_dir / "texts.parquet")["review"].tolist()

    q = vec.transform([query])
    dists, inds = nn.kneighbors(q, n_neighbors=k)

    rows = []
    for dist, i in zip(dists[0], inds[0]):
        m = meta.iloc[int(i)].to_dict()
        rows.append({
            "score": float(1.0 - dist),
            "drugName": m["drugName"],
            "condition": m["condition"],
            "rating": m["rating"],
            "year": m.get("year"),
            "review": texts[int(i)][:500] + ("..." if len(texts[int(i)]) > 500 else "")
        })
    return pd.DataFrame(rows).sort_values("score", ascending=False)
