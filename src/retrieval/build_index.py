"""
PharmaPulse Semantic Retrieval Module (Fast Version)
====================================================
TF-IDF based search - completes in seconds, not hours.
"""

import pickle
from pathlib import Path
from typing import Optional, List, Dict, Any
from dataclasses import dataclass

import pandas as pd
import numpy as np
from loguru import logger

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class RetrievalConfig:
    data_dir: Path = Path("data/silver")
    index_dir: Path = Path("data/index")
    max_features: int = 10000
    default_top_k: int = 10


class TFIDFRetriever:
    """Fast TF-IDF based retrieval system."""
    
    def __init__(self, config: Optional[RetrievalConfig] = None):
        self.config = config or RetrievalConfig()
        self.vectorizer = None
        self.tfidf_matrix = None
        self.documents = None
        self.is_built = False
    
    def build_index(self, df: pd.DataFrame, text_column: str = "review_text") -> 'TFIDFRetriever':
        """Build TF-IDF index from DataFrame."""
        logger.info("Building TF-IDF retrieval index...")
        
        self.documents = df.reset_index(drop=True)
        texts = df[text_column].fillna("").astype(str).tolist()
        
        # Build TF-IDF matrix
        self.vectorizer = TfidfVectorizer(
            max_features=self.config.max_features,
            stop_words="english",
            ngram_range=(1, 2),
            min_df=5,
            max_df=0.95
        )
        
        self.tfidf_matrix = self.vectorizer.fit_transform(texts)
        self.is_built = True
        
        logger.info(f"✅ Index built: {self.tfidf_matrix.shape[0]:,} docs, {self.tfidf_matrix.shape[1]:,} features")
        
        return self
    
    def search(self, query: str, k: int = None, filters: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """Search for relevant reviews."""
        if not self.is_built:
            raise RuntimeError("Index not built")
        
        k = k or self.config.default_top_k
        
        # Transform query
        query_vec = self.vectorizer.transform([query])
        
        # Calculate similarities
        similarities = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        
        # Get top indices
        top_indices = similarities.argsort()[::-1]
        
        # Apply filters and build results
        results = []
        for idx in top_indices:
            if len(results) >= k:
                break
            
            score = similarities[idx]
            if score < 0.01:  # Skip very low scores
                continue
            
            doc = self.documents.iloc[idx]
            
            # Apply filters
            if filters:
                if "drug" in filters:
                    drug_col = "drug_name_normalized" if "drug_name_normalized" in self.documents.columns else "drug_name"
                    if str(doc.get(drug_col, "")).lower() != filters["drug"].lower():
                        continue
                
                if "condition" in filters:
                    cond_col = "condition_normalized" if "condition_normalized" in self.documents.columns else "condition"
                    if str(doc.get(cond_col, "")).lower() != filters["condition"].lower():
                        continue
                
                if "min_rating" in filters:
                    if doc.get("rating", 0) < filters["min_rating"]:
                        continue
            
            result = {
                "index": int(idx),
                "score": float(score),
                "review_text": str(doc.get("review_text", ""))[:500],
                "drug": doc.get("drug_name_normalized", doc.get("drug_name", "")),
                "condition": doc.get("condition_normalized", doc.get("condition", "")),
                "rating": int(doc.get("rating", 0)),
            }
            results.append(result)
        
        return results
    
    def search_by_side_effect(self, side_effect: str, drug: str = None, k: int = 10) -> List[Dict]:
        """Search for reviews mentioning a specific side effect."""
        query = f"{side_effect} side effect symptoms experienced"
        filters = {"drug": drug} if drug else None
        return self.search(query, k=k, filters=filters)
    
    def search_positive_experiences(self, condition: str, k: int = 10) -> List[Dict]:
        """Search for positive experiences."""
        query = "helped effective treatment positive relief works great"
        return self.search(query, k=k, filters={"condition": condition, "min_rating": 7})
    
    def search_negative_experiences(self, drug: str, k: int = 10) -> List[Dict]:
        """Search for negative experiences."""
        query = "terrible side effects did not work stopped taking awful"
        return self.search(query, k=k, filters={"drug": drug})
    
    def save(self, path: Optional[Path] = None):
        """Save index to disk."""
        path = path or self.config.index_dir
        path.mkdir(parents=True, exist_ok=True)
        
        # Save vectorizer
        with open(path / "tfidf_vectorizer.pkl", "wb") as f:
            pickle.dump(self.vectorizer, f)
        
        # Save matrix
        import scipy.sparse as sp
        sp.save_npz(path / "tfidf_matrix.npz", self.tfidf_matrix)
        
        # Save documents
        self.documents.to_parquet(path / "documents.parquet")
        
        logger.info(f"Retriever saved: {path}")
    
    def load(self, path: Optional[Path] = None) -> 'TFIDFRetriever':
        """Load index from disk."""
        path = path or self.config.index_dir
        
        with open(path / "tfidf_vectorizer.pkl", "rb") as f:
            self.vectorizer = pickle.load(f)
        
        import scipy.sparse as sp
        self.tfidf_matrix = sp.load_npz(path / "tfidf_matrix.npz")
        
        self.documents = pd.read_parquet(path / "documents.parquet")
        self.is_built = True
        
        logger.info(f"Retriever loaded: {self.tfidf_matrix.shape[0]:,} docs")
        
        return self


# Aliases for compatibility
DrugReviewRetriever = TFIDFRetriever
RetrievalConfig = RetrievalConfig
EmbeddingEngine = None
FAISSIndex = None


def build_index(data_path: Optional[Path] = None):
    """Build retrieval index from data."""
    logger.info("=" * 60)
    logger.info("Building PharmaPulse Retrieval Index (TF-IDF)")
    logger.info("=" * 60)
    
    config = RetrievalConfig()
    
    if data_path is None:
        data_path = config.data_dir / "reviews_nlp.parquet"
        if not data_path.exists():
            data_path = config.data_dir / "reviews.parquet"
    
    df = pd.read_parquet(data_path)
    logger.info(f"Loaded {len(df):,} reviews")
    
    retriever = TFIDFRetriever(config)
    retriever.build_index(df)
    retriever.save()
    
    # Test search
    print("\n" + "=" * 60)
    print("TEST QUERIES")
    print("=" * 60)
    
    queries = [
        "nausea and vomiting side effects",
        "weight gain from medication",
        "helped with my anxiety"
    ]
    
    for query in queries:
        print(f"\nQuery: '{query}'")
        results = retriever.search(query, k=3)
        for i, r in enumerate(results, 1):
            print(f"  {i}. [{r['drug']}] Rating: {r['rating']} - {r['review_text'][:80]}...")
    
    return retriever


if __name__ == "__main__":
    build_index()