from __future__ import annotations
from pathlib import Path
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer
import joblib
from pharmapulse.config import PATHS

def train_lda_topics(
    silver_path: str | None = None,
    n_topics: int = 12,
    max_features: int = 20000,
    max_docs: int = 50000,
) -> dict:
    silver_path = silver_path or str(PATHS.data_silver / "reviews_clean.parquet")
    df = pd.read_parquet(silver_path)
    if len(df) > max_docs:
        df = df.sample(max_docs, random_state=42)

    vectorizer = CountVectorizer(
        stop_words="english",
        max_features=max_features,
        min_df=5,
    )
    X = vectorizer.fit_transform(df["review"].astype(str).tolist())

    lda = LatentDirichletAllocation(
        n_components=n_topics,
        learning_method="batch",
        random_state=42,
        max_iter=20
    )
    lda.fit(X)

    out_dir = PATHS.artifacts / "topic_model"
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, out_dir / "count_vectorizer.joblib")
    joblib.dump(lda, out_dir / "lda.joblib")

    # Top words per topic
    feature_names = vectorizer.get_feature_names_out()
    topic_words = []
    for k, comp in enumerate(lda.components_):
        top_idx = comp.argsort()[-12:][::-1]
        topic_words.append({"topic": k, "keywords": [feature_names[i] for i in top_idx]})

    pd.DataFrame(topic_words).to_json(out_dir / "topics.json", orient="records", indent=2)
    return {"topics_path": str(out_dir / "topics.json")}
