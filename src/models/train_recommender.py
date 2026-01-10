"""
PharmaPulse Recommender System
==============================
Condition-specific drug recommendation system:
- Candidate generation (popularity + filtering)
- Ranking model (XGBoost)
- Evaluation with NDCG@K, Recall@K

"""

import os
import pickle
import json
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple
from dataclasses import dataclass, field
from collections import defaultdict

import pandas as pd
import numpy as np
from loguru import logger

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import ndcg_score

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


# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class RecommenderConfig:
    """Configuration for recommender system."""
    data_dir: Path = Path("data/silver")
    gold_dir: Path = Path("data/gold")
    model_dir: Path = Path("models")
    
    # Candidate generation
    min_reviews_per_drug: int = 10
    top_k_candidates: int = 20
    
    # Ranking model
    n_estimators: int = 100
    max_depth: int = 5
    learning_rate: float = 0.1
    
    # Evaluation
    eval_k: List[int] = field(default_factory=lambda: [5, 10, 20])
    
    random_state: int = 42


# ═══════════════════════════════════════════════════════════════════════════════
# CANDIDATE GENERATION
# ═══════════════════════════════════════════════════════════════════════════════

class CandidateGenerator:
    """
    Generate drug candidates for a given condition.
    
    Strategies:
    - Popularity-based: Most reviewed drugs for condition
    - Rating-based: Highest rated drugs for condition
    - Hybrid: Combination of popularity and effectiveness
    """
    
    def __init__(self, config: RecommenderConfig):
        self.config = config
        self.drug_stats = None
        self.condition_drugs = {}
    
    def fit(self, df: pd.DataFrame) -> 'CandidateGenerator':
        """Build candidate pools from training data."""
        logger.info("Building candidate pools...")
        
        drug_col = "drug_name_normalized" if "drug_name_normalized" in df.columns else "drug_name"
        cond_col = "condition_normalized" if "condition_normalized" in df.columns else "condition"
        
        # Compute drug statistics per condition
        stats = df.groupby([cond_col, drug_col]).agg({
            "rating": ["count", "mean", "std"],
            "high_satisfaction": "mean" if "high_satisfaction" in df.columns else "count",
        }).reset_index()
        
        stats.columns = ["condition", "drug", "review_count", "avg_rating", "rating_std", "satisfaction_rate"]
        
        # Filter by minimum reviews
        stats = stats[stats["review_count"] >= self.config.min_reviews_per_drug]
        
        # Compute composite score
        # Score = popularity_score * effectiveness_score
        stats["popularity_score"] = stats.groupby("condition")["review_count"].transform(
            lambda x: x / x.max()
        )
        stats["effectiveness_score"] = stats["avg_rating"] / 10.0
        stats["composite_score"] = 0.3 * stats["popularity_score"] + 0.7 * stats["effectiveness_score"]
        
        self.drug_stats = stats
        
        # Build condition -> candidate drugs mapping
        for condition in stats["condition"].unique():
            cond_drugs = stats[stats["condition"] == condition].sort_values(
                "composite_score", ascending=False
            )["drug"].tolist()
            
            self.condition_drugs[condition.lower()] = cond_drugs[:self.config.top_k_candidates * 2]
        
        logger.info(f"  Conditions: {len(self.condition_drugs)}")
        logger.info(f"  Avg candidates per condition: {np.mean([len(v) for v in self.condition_drugs.values()]):.1f}")
        
        return self
    
    def get_candidates(
        self,
        condition: str,
        n: int = None,
        exclude_drugs: List[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Get candidate drugs for a condition.
        
        Returns:
            List of dicts with drug info and scores
        """
        n = n or self.config.top_k_candidates
        exclude_drugs = exclude_drugs or []
        
        condition_lower = condition.lower()
        
        if condition_lower not in self.condition_drugs:
            # Find similar condition
            for cond in self.condition_drugs.keys():
                if condition_lower in cond or cond in condition_lower:
                    condition_lower = cond
                    break
            else:
                logger.warning(f"Condition '{condition}' not found")
                return []
        
        candidates = []
        for drug in self.condition_drugs[condition_lower]:
            if drug.lower() in [d.lower() for d in exclude_drugs]:
                continue
            
            drug_info = self.drug_stats[
                (self.drug_stats["condition"].str.lower() == condition_lower) &
                (self.drug_stats["drug"] == drug)
            ]
            
            if len(drug_info) > 0:
                row = drug_info.iloc[0]
                candidates.append({
                    "drug": drug,
                    "condition": condition,
                    "review_count": int(row["review_count"]),
                    "avg_rating": float(row["avg_rating"]),
                    "satisfaction_rate": float(row["satisfaction_rate"]),
                    "composite_score": float(row["composite_score"]),
                })
            
            if len(candidates) >= n:
                break
        
        return candidates


# ═══════════════════════════════════════════════════════════════════════════════
# RANKING MODEL
# ═══════════════════════════════════════════════════════════════════════════════

class DrugRanker:
    """
    Ranking model to score and rank drug candidates.
    Uses XGBoost/LightGBM with learning-to-rank objective.
    """
    
    def __init__(self, config: RecommenderConfig):
        self.config = config
        self.model = None
        self.feature_columns = []
        self.scaler = StandardScaler()
    
    def _prepare_features(self, df: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
        """Prepare features for ranking model."""
        feature_cols = [
            "review_count", "avg_rating", "rating_std",
            "satisfaction_rate", "popularity_score", "effectiveness_score",
        ]
        
        # Add side effect rate if available
        if "side_effect_rate" in df.columns:
            feature_cols.append("side_effect_rate")
        
        existing_cols = [c for c in feature_cols if c in df.columns]
        
        X = df[existing_cols].fillna(0).values
        
        return X, existing_cols
    
    def fit(self, drug_stats: pd.DataFrame, interactions: pd.DataFrame = None) -> 'DrugRanker':
        """
        Train ranking model.
        
        Args:
            drug_stats: Drug statistics from CandidateGenerator
            interactions: User-drug interactions (optional for implicit feedback)
        """
        logger.info("Training ranking model...")
        
        if drug_stats is None or len(drug_stats) == 0:
            logger.error("No drug stats provided")
            return self
        
        X, self.feature_columns = self._prepare_features(drug_stats)
        
        # Use satisfaction rate as target (proxy for relevance)
        y = drug_stats["satisfaction_rate"].fillna(0.5).values
        
        # Scale features
        X = self.scaler.fit_transform(X)
        
        # Train model
        if XGBOOST_AVAILABLE:
            self.model = xgb.XGBRegressor(
                n_estimators=self.config.n_estimators,
                max_depth=self.config.max_depth,
                learning_rate=self.config.learning_rate,
                random_state=self.config.random_state,
                n_jobs=-1
            )
        elif LIGHTGBM_AVAILABLE:
            self.model = lgb.LGBMRegressor(
                n_estimators=self.config.n_estimators,
                max_depth=self.config.max_depth,
                learning_rate=self.config.learning_rate,
                random_state=self.config.random_state,
                n_jobs=-1,
                verbose=-1
            )
        else:
            from sklearn.ensemble import GradientBoostingRegressor
            self.model = GradientBoostingRegressor(
                n_estimators=self.config.n_estimators,
                max_depth=self.config.max_depth,
                learning_rate=self.config.learning_rate,
                random_state=self.config.random_state
            )
        
        self.model.fit(X, y)
        logger.info(f"  Ranking model trained on {len(X)} drug-condition pairs")
        
        return self
    
    def predict(self, candidates: List[Dict]) -> List[Dict]:
        """
        Score and rank candidates.
        
        Returns:
            Candidates sorted by predicted score
        """
        if not candidates or self.model is None:
            return candidates
        
        # Convert to DataFrame
        df = pd.DataFrame(candidates)
        
        # Add missing columns
        for col in self.feature_columns:
            if col not in df.columns:
                df[col] = 0
        
        X, _ = self._prepare_features(df)
        X = self.scaler.transform(X)
        
        # Predict scores
        scores = self.model.predict(X)
        
        # Add scores and sort
        for i, score in enumerate(scores):
            candidates[i]["predicted_score"] = float(score)
        
        return sorted(candidates, key=lambda x: x["predicted_score"], reverse=True)


# ═══════════════════════════════════════════════════════════════════════════════
# EVALUATION
# ═══════════════════════════════════════════════════════════════════════════════

class RecommenderEvaluator:
    """Evaluate recommender system performance."""
    
    def __init__(self, config: RecommenderConfig):
        self.config = config
    
    def ndcg_at_k(self, relevance: List[float], k: int) -> float:
        """Calculate NDCG@K."""
        relevance = np.array(relevance)[:k]
        
        if len(relevance) == 0:
            return 0.0
        
        # DCG
        dcg = relevance[0] + sum(
            rel / np.log2(i + 2) for i, rel in enumerate(relevance[1:])
        )
        
        # Ideal DCG
        ideal_relevance = np.sort(relevance)[::-1]
        idcg = ideal_relevance[0] + sum(
            rel / np.log2(i + 2) for i, rel in enumerate(ideal_relevance[1:])
        )
        
        return dcg / idcg if idcg > 0 else 0.0
    
    def precision_at_k(self, relevant: List[bool], k: int) -> float:
        """Calculate Precision@K."""
        relevant = np.array(relevant)[:k]
        return np.mean(relevant) if len(relevant) > 0 else 0.0
    
    def recall_at_k(self, relevant: List[bool], total_relevant: int, k: int) -> float:
        """Calculate Recall@K."""
        if total_relevant == 0:
            return 0.0
        
        relevant = np.array(relevant)[:k]
        return np.sum(relevant) / total_relevant
    
    def evaluate(
        self,
        recommendations: List[Dict],
        ground_truth_ratings: Dict[str, float],
        threshold: float = 7.0
    ) -> Dict[str, float]:
        """
        Evaluate recommendations.
        
        Args:
            recommendations: List of recommended drugs with scores
            ground_truth_ratings: Dict mapping drug -> actual rating
            threshold: Rating threshold for "relevant" (default 7.0)
        """
        results = {}
        
        # Extract relevance scores
        relevance = []
        relevant = []
        
        for rec in recommendations:
            drug = rec["drug"]
            actual_rating = ground_truth_ratings.get(drug, 0)
            
            # Normalized relevance (0-1)
            relevance.append(actual_rating / 10.0)
            relevant.append(actual_rating >= threshold)
        
        total_relevant = sum(1 for r in ground_truth_ratings.values() if r >= threshold)
        
        # Compute metrics at different K
        for k in self.config.eval_k:
            results[f"ndcg@{k}"] = round(self.ndcg_at_k(relevance, k), 4)
            results[f"precision@{k}"] = round(self.precision_at_k(relevant, k), 4)
            results[f"recall@{k}"] = round(self.recall_at_k(relevant, total_relevant, k), 4)
        
        return results


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN RECOMMENDER SYSTEM
# ═══════════════════════════════════════════════════════════════════════════════

class DrugRecommender:
    """
    Complete drug recommender system.
    
    Usage:
        recommender = DrugRecommender()
        recommender.fit(df)
        
        recommendations = recommender.recommend(
            condition="Depression",
            exclude_drugs=["Prozac"],
            n=10
        )
    """
    
    def __init__(self, config: Optional[RecommenderConfig] = None):
        self.config = config or RecommenderConfig()
        self.candidate_generator = CandidateGenerator(self.config)
        self.ranker = DrugRanker(self.config)
        self.evaluator = RecommenderEvaluator(self.config)
        self.is_fitted = False
    
    def fit(self, df: pd.DataFrame) -> 'DrugRecommender':
        """Fit the recommender system."""
        logger.info("Fitting drug recommender...")
        
        # Fit candidate generator
        self.candidate_generator.fit(df)
        
        # Fit ranker
        if self.candidate_generator.drug_stats is not None:
            self.ranker.fit(self.candidate_generator.drug_stats)
        
        self.is_fitted = True
        logger.info("✅ Recommender fitted")
        
        return self
    
    def recommend(
        self,
        condition: str,
        exclude_drugs: List[str] = None,
        n: int = 10,
        return_scores: bool = True
    ) -> List[Dict]:
        """
        Get drug recommendations for a condition.
        
        Args:
            condition: Medical condition
            exclude_drugs: Drugs to exclude (e.g., already tried)
            n: Number of recommendations
            return_scores: Include prediction scores
            
        Returns:
            List of recommended drugs with metadata
        """
        if not self.is_fitted:
            raise RuntimeError("Recommender not fitted. Call fit() first.")
        
        # Get candidates
        candidates = self.candidate_generator.get_candidates(
            condition=condition,
            n=n * 2,  # Get more for ranking
            exclude_drugs=exclude_drugs
        )
        
        if not candidates:
            return []
        
        # Rank candidates
        ranked = self.ranker.predict(candidates)
        
        # Return top N
        results = ranked[:n]
        
        if not return_scores:
            for r in results:
                r.pop("predicted_score", None)
                r.pop("composite_score", None)
        
        return results
    
    def evaluate_on_holdout(self, df: pd.DataFrame, n_samples: int = 100) -> Dict[str, float]:
        """
        Evaluate recommender on holdout data.
        
        Simulates user sessions: for each user's condition, recommend drugs
        and check against their actual ratings.
        """
        logger.info("Evaluating recommender...")
        
        drug_col = "drug_name_normalized" if "drug_name_normalized" in df.columns else "drug_name"
        cond_col = "condition_normalized" if "condition_normalized" in df.columns else "condition"
        
        # Sample conditions
        conditions = df[cond_col].value_counts().head(20).index.tolist()
        
        all_metrics = defaultdict(list)
        
        for condition in conditions:
            cond_df = df[df[cond_col].str.lower() == condition.lower()]
            
            if len(cond_df) < 20:
                continue
            
            # Get ground truth ratings
            ground_truth = cond_df.groupby(drug_col)["rating"].mean().to_dict()
            
            # Get recommendations
            recommendations = self.recommend(condition=condition, n=20)
            
            if not recommendations:
                continue
            
            # Evaluate
            metrics = self.evaluator.evaluate(recommendations, ground_truth)
            
            for k, v in metrics.items():
                all_metrics[k].append(v)
        
        # Average metrics
        avg_metrics = {k: round(np.mean(v), 4) for k, v in all_metrics.items()}
        
        logger.info("\nEvaluation Results:")
        for k, v in sorted(avg_metrics.items()):
            logger.info(f"  {k}: {v}")
        
        return avg_metrics
    
    def save(self, path: Optional[Path] = None):
        """Save recommender to disk."""
        path = path or self.config.model_dir / "recommender.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, "wb") as f:
            pickle.dump(self, f)
        
        logger.info(f"Recommender saved: {path}")
    
    @classmethod
    def load(cls, path: Path) -> 'DrugRecommender':
        """Load recommender from disk."""
        with open(path, "rb") as f:
            return pickle.load(f)


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

def train_recommender(data_path: Optional[Path] = None) -> DrugRecommender:
    """Train and evaluate recommender system."""
    logger.info("╔" + "═" * 58 + "╗")
    logger.info("║" + " PharmaPulse Drug Recommender ".center(58) + "║")
    logger.info("╚" + "═" * 58 + "╝")
    
    config = RecommenderConfig()
    
    # Load data
    if data_path is None:
        data_path = config.data_dir / "reviews_nlp.parquet"
        if not data_path.exists():
            data_path = config.data_dir / "reviews.parquet"
    
    df = pd.read_parquet(data_path)
    logger.info(f"Loaded {len(df):,} reviews")
    
    # Split data
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=config.random_state
    )
    
    # Train
    recommender = DrugRecommender(config)
    recommender.fit(train_df)
    
    # Evaluate
    metrics = recommender.evaluate_on_holdout(test_df)
    
    # Save
    recommender.save()
    
    # Save metrics
    metrics_path = config.gold_dir / "recommender_metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    
    # Demo recommendations
    print("\n" + "=" * 60)
    print("SAMPLE RECOMMENDATIONS")
    print("=" * 60)
    
    for condition in ["Depression", "Anxiety", "ADHD"]:
        print(f"\n{condition}:")
        recs = recommender.recommend(condition=condition, n=5)
        for i, rec in enumerate(recs, 1):
            print(f"  {i}. {rec['drug']} (Rating: {rec['avg_rating']:.1f}, "
                  f"Reviews: {rec['review_count']})")
    
    return recommender


if __name__ == "__main__":
    train_recommender()
