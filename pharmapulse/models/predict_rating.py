from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from pharmapulse.config import PATHS

@dataclass(frozen=True)
class ModelArtifacts:
    model_path: str
    vectorizer_path: str
    rmse: float

def train_predictor(silver_path: str | None = None, max_docs: int = 120000) -> ModelArtifacts:
    silver_path = silver_path or str(PATHS.data_silver / "reviews_clean.parquet")
    df = pd.read_parquet(silver_path)
    if len(df) > max_docs:
        df = df.sample(max_docs, random_state=42)

    X_text = df["review"].astype(str).tolist()
    y = df["rating"].astype(float).to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(X_text, y, test_size=0.2, random_state=42)

    vec = TfidfVectorizer(stop_words="english", max_features=80000, ngram_range=(1,2), min_df=3)
    Xtr = vec.fit_transform(X_train)
    Xte = vec.transform(X_test)

    # Fast, strong baseline for high-dimensional sparse features
    model = Ridge(alpha=2.0, random_state=42)
    model.fit(Xtr, y_train)

    pred = model.predict(Xte)
    rmse = float(np.sqrt(mean_squared_error(y_test, pred)))

    out_dir = PATHS.artifacts / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "ridge_rating.joblib"
    vec_path = out_dir / "tfidf_rating.joblib"
    joblib.dump(model, model_path)
    joblib.dump(vec, vec_path)

    (out_dir / "metrics.json").write_text(
        json.dumps({"rmse": rmse, "n_train": len(X_train), "n_test": len(X_test)}, indent=2),
        encoding="utf-8"
    )

    return ModelArtifacts(str(model_path), str(vec_path), rmse)
