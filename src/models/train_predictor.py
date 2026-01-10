"""
PharmaPulse Predictive Modeling Module (Fixed)
==============================================
Predictive models for drug reviews.
"""

import os
import pickle
import json
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple
from dataclasses import dataclass
from datetime import datetime

import pandas as pd
import numpy as np
from loguru import logger
from tqdm import tqdm

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, mean_squared_error, mean_absolute_error, r2_score,
)

import scipy.sparse as sp

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False


@dataclass
class ModelConfig:
    data_dir: Path = Path("data/silver")
    model_dir: Path = Path("models")
    test_size: float = 0.2
    random_state: int = 42
    tfidf_max_features: int = 5000
    tfidf_ngram_range: Tuple[int, int] = (1, 2)
    xgb_n_estimators: int = 200
    xgb_max_depth: int = 6
    xgb_learning_rate: float = 0.1


class FeatureEngineer:
    """Feature engineering for drug reviews."""
    
    def __init__(self, config: ModelConfig):
        self.config = config
        self.tfidf = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = []
    
    def fit(self, df: pd.DataFrame) -> 'FeatureEngineer':
        logger.info("Fitting feature transformers...")
        
        if "review_text" in df.columns:
            self.tfidf = TfidfVectorizer(
                max_features=self.config.tfidf_max_features,
                ngram_range=self.config.tfidf_ngram_range,
                stop_words="english",
                min_df=5,
                max_df=0.95
            )
            self.tfidf.fit(df["review_text"].fillna(""))
            logger.info(f"  TF-IDF features: {len(self.tfidf.get_feature_names_out())}")
        
        # Label encode categorical columns - convert to string first
        categorical_cols = ["drug_name_normalized", "condition_normalized"]
        for col in categorical_cols:
            if col in df.columns:
                le = LabelEncoder()
                # Convert to string to avoid categorical issues
                le.fit(df[col].fillna("Unknown").astype(str))
                self.label_encoders[col] = le
        
        return self
    
    def transform(self, df: pd.DataFrame) -> Tuple[sp.csr_matrix, List[str]]:
        features = []
        feature_names = []
        
        # TF-IDF features
        if self.tfidf and "review_text" in df.columns:
            tfidf_matrix = self.tfidf.transform(df["review_text"].fillna(""))
            features.append(tfidf_matrix)
            feature_names.extend([f"tfidf_{name}" for name in self.tfidf.get_feature_names_out()])
        
        # Numerical features
        numerical_cols = [
            "word_count", "sentence_count", "exclamation_count", 
            "question_count", "useful_count", "side_effect_count",
            "overall_sentiment"
        ]
        
        num_features = []
        for col in numerical_cols:
            if col in df.columns:
                num_features.append(df[col].fillna(0).values.reshape(-1, 1))
                feature_names.append(col)
        
        if num_features:
            num_matrix = np.hstack(num_features)
            features.append(sp.csr_matrix(num_matrix))
        
        # Categorical features - convert to string first
        for col, le in self.label_encoders.items():
            if col in df.columns:
                # Convert to string to handle any categorical dtype
                str_values = df[col].fillna("Unknown").astype(str)
                # Handle unseen labels
                known_classes = set(le.classes_)
                str_values = str_values.apply(lambda x: x if x in known_classes else "Unknown")
                encoded = le.transform(str_values)
                features.append(sp.csr_matrix(encoded.reshape(-1, 1)))
                feature_names.append(f"encoded_{col}")
        
        # Boolean features
        bool_cols = [c for c in df.columns if c.startswith("has_")]
        for col in bool_cols:
            if col in df.columns:
                features.append(sp.csr_matrix(df[col].fillna(False).astype(int).values.reshape(-1, 1)))
                feature_names.append(col)
        
        X = sp.hstack(features).tocsr() if features else sp.csr_matrix((len(df), 0))
        self.feature_names = feature_names
        logger.info(f"  Total features: {X.shape[1]}")
        
        return X, feature_names
    
    def fit_transform(self, df: pd.DataFrame) -> Tuple[sp.csr_matrix, List[str]]:
        self.fit(df)
        return self.transform(df)


class DrugReviewPredictor:
    """Predictive models for drug review outcomes."""
    
    def __init__(self, config: Optional[ModelConfig] = None):
        self.config = config or ModelConfig()
        self.feature_engineer = FeatureEngineer(self.config)
        self.models = {}
        self.metrics = {}
    
    def load_data(self) -> pd.DataFrame:
        nlp_path = self.config.data_dir / "reviews_nlp.parquet"
        if nlp_path.exists():
            return pd.read_parquet(nlp_path)
        
        silver_path = self.config.data_dir / "reviews.parquet"
        if silver_path.exists():
            return pd.read_parquet(silver_path)
        
        raise FileNotFoundError(f"No data found in {self.config.data_dir}")
    
    def prepare_data(self, df: pd.DataFrame, target: str) -> Tuple[sp.csr_matrix, np.ndarray, pd.DataFrame]:
        df = df.dropna(subset=[target])
        X, feature_names = self.feature_engineer.fit_transform(df)
        y = df[target].values
        return X, y, df
    
    def train_rating_regressor(self, df: Optional[pd.DataFrame] = None) -> Dict[str, float]:
        logger.info("=" * 60)
        logger.info("Training Rating Regressor")
        logger.info("=" * 60)
        
        if df is None:
            df = self.load_data()
        
        X, y, df = self.prepare_data(df, "rating")
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.config.test_size, random_state=self.config.random_state
        )
        
        logger.info(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")
        
        models_to_train = [("ridge", Ridge(alpha=1.0))]
        
        if XGBOOST_AVAILABLE:
            models_to_train.append((
                "xgboost",
                xgb.XGBRegressor(
                    n_estimators=self.config.xgb_n_estimators,
                    max_depth=self.config.xgb_max_depth,
                    learning_rate=self.config.xgb_learning_rate,
                    random_state=self.config.random_state,
                    n_jobs=-1
                )
            ))
        
        results = {}
        best_model = None
        best_rmse = float('inf')
        
        for name, model in models_to_train:
            logger.info(f"\nTraining {name}...")
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            
            results[name] = {"rmse": round(rmse, 4), "mae": round(mae, 4), "r2": round(r2, 4)}
            logger.info(f"  RMSE: {rmse:.4f}, MAE: {mae:.4f}, R²: {r2:.4f}")
            
            if rmse < best_rmse:
                best_rmse = rmse
                best_model = model
                self.models["rating_regressor"] = model
        
        self.metrics["rating_regressor"] = results
        self._save_model("rating_regressor", best_model)
        
        return results
    
    def train_satisfaction_classifier(self, df: Optional[pd.DataFrame] = None) -> Dict[str, float]:
        logger.info("=" * 60)
        logger.info("Training Satisfaction Classifier")
        logger.info("=" * 60)
        
        if df is None:
            df = self.load_data()
        
        if "high_satisfaction" not in df.columns:
            df["high_satisfaction"] = (df["rating"] >= 7).astype(int)
        
        X, y, df = self.prepare_data(df, "high_satisfaction")
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.config.test_size, random_state=self.config.random_state, stratify=y
        )
        
        logger.info(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")
        logger.info(f"Positive rate: {y.mean():.2%}")
        
        models_to_train = [("logistic", LogisticRegression(max_iter=1000, n_jobs=-1))]
        
        if XGBOOST_AVAILABLE:
            models_to_train.append((
                "xgboost",
                xgb.XGBClassifier(
                    n_estimators=self.config.xgb_n_estimators,
                    max_depth=self.config.xgb_max_depth,
                    learning_rate=self.config.xgb_learning_rate,
                    random_state=self.config.random_state,
                    n_jobs=-1,
                    eval_metric="logloss"
                )
            ))
        
        results = {}
        best_model = None
        best_auc = 0
        
        for name, model in models_to_train:
            logger.info(f"\nTraining {name}...")
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1]
            
            auc = roc_auc_score(y_test, y_prob)
            results[name] = {
                "accuracy": round(accuracy_score(y_test, y_pred), 4),
                "precision": round(precision_score(y_test, y_pred), 4),
                "recall": round(recall_score(y_test, y_pred), 4),
                "f1": round(f1_score(y_test, y_pred), 4),
                "auc_roc": round(auc, 4)
            }
            
            logger.info(f"  AUC-ROC: {auc:.4f}")
            
            if auc > best_auc:
                best_auc = auc
                best_model = model
                self.models["satisfaction_classifier"] = model
        
        self.metrics["satisfaction_classifier"] = results
        self._save_model("satisfaction_classifier", best_model)
        
        return results
    
    def _save_model(self, name: str, model: Any):
        self.config.model_dir.mkdir(parents=True, exist_ok=True)
        model_path = self.config.model_dir / f"{name}.pkl"
        with open(model_path, "wb") as f:
            pickle.dump(model, f)
        logger.info(f"  Model saved: {model_path}")
    
    def train_all(self) -> Dict[str, Dict]:
        logger.info("╔" + "═" * 58 + "╗")
        logger.info("║" + " PharmaPulse Predictive Modeling ".center(58) + "║")
        logger.info("╚" + "═" * 58 + "╝")
        
        df = self.load_data()
        
        results = {
            "rating_regressor": self.train_rating_regressor(df),
            "satisfaction_classifier": self.train_satisfaction_classifier(df),
        }
        
        metrics_path = self.config.model_dir / "metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"\n✅ All models trained and saved to {self.config.model_dir}")
        
        return results


if __name__ == "__main__":
    config = ModelConfig()
    predictor = DrugReviewPredictor(config)
    results = predictor.train_all()
    print(json.dumps(results, indent=2))