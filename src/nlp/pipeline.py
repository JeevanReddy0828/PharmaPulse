"""
PharmaPulse NLP Pipeline (Fast Version)
=======================================
Optimized for speed - completes in minutes, not hours.
Uses efficient rule-based methods + sklearn LDA.
"""

import re
from pathlib import Path
from typing import Optional, List, Dict, Any
from dataclasses import dataclass
from datetime import datetime

import pandas as pd
import numpy as np
from loguru import logger
from tqdm import tqdm

# sklearn for fast topic modeling
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation


@dataclass
class NLPConfig:
    silver_dir: Path = Path("data/silver")
    output_dir: Path = Path("data/silver")
    n_topics: int = 12


# ═══════════════════════════════════════════════════════════════════════════════
# SIDE EFFECT EXTRACTION (Fast)
# ═══════════════════════════════════════════════════════════════════════════════

SIDE_EFFECT_LEXICON = {
    "gastrointestinal": [
        "nausea", "vomiting", "diarrhea", "constipation", "stomach pain",
        "stomach upset", "bloating", "gas", "heartburn", "dry mouth",
    ],
    "neurological": [
        "headache", "migraine", "dizziness", "drowsiness", "fatigue",
        "tiredness", "insomnia", "sleepiness", "brain fog", "tremor",
    ],
    "psychological": [
        "anxiety", "depression", "mood swings", "irritability",
        "restlessness", "nervousness", "panic", "suicidal",
    ],
    "weight_metabolic": [
        "weight gain", "weight loss", "increased appetite", "decreased appetite",
    ],
    "sexual": [
        "sexual dysfunction", "erectile dysfunction", "low libido", "decreased libido",
    ],
    "cardiovascular": [
        "heart palpitations", "palpitations", "rapid heartbeat",
        "high blood pressure", "low blood pressure", "chest pain",
    ],
}

def extract_side_effects(text: str) -> Dict[str, Any]:
    """Fast side effect extraction using string matching."""
    if pd.isna(text) or not text:
        return {"effects": [], "categories": [], "count": 0, "has_any": False}
    
    text_lower = str(text).lower()
    found_effects = []
    found_categories = set()
    
    for category, effects in SIDE_EFFECT_LEXICON.items():
        for effect in effects:
            if effect in text_lower:
                found_effects.append(effect)
                found_categories.add(category)
    
    return {
        "effects": found_effects,
        "categories": list(found_categories),
        "count": len(found_effects),
        "has_any": len(found_effects) > 0
    }


# ═══════════════════════════════════════════════════════════════════════════════
# SENTIMENT ANALYSIS (Fast Rule-Based)
# ═══════════════════════════════════════════════════════════════════════════════

POSITIVE_WORDS = {
    "good", "great", "excellent", "amazing", "wonderful", "fantastic",
    "love", "loved", "best", "perfect", "helped", "helping", "works", 
    "working", "effective", "relief", "recommend", "recommended", "happy", 
    "satisfied", "miracle", "lifesaver", "better", "improved", "improvement", 
    "helpful", "positive", "success", "successful", "awesome", "incredible",
    "saved", "cured", "fixed", "resolved", "beneficial"
}

NEGATIVE_WORDS = {
    "bad", "terrible", "awful", "horrible", "worst", "hate", "hated",
    "never", "useless", "dangerous", "sick", "pain", "painful", "suffer",
    "suffered", "suffering", "miserable", "nightmare", "avoid", "stopped",
    "quit", "worse", "failed", "disappointing", "disappointed", "waste",
    "ineffective", "nothing", "didn't work", "does not work", "no effect",
    "scary", "frightening", "ruined", "destroyed", "unbearable"
}

NEGATION_WORDS = {"not", "no", "never", "don't", "doesn't", "didn't", "won't", "wasn't", "isn't", "aren't"}

def analyze_sentiment(text: str) -> float:
    """Fast rule-based sentiment scoring."""
    if pd.isna(text) or not text:
        return 0.0
    
    text_lower = str(text).lower()
    words = set(re.findall(r'\b\w+\b', text_lower))
    
    pos_count = len(words & POSITIVE_WORDS)
    neg_count = len(words & NEGATIVE_WORDS)
    
    # Check for negation (simple approach)
    has_negation = bool(words & NEGATION_WORDS)
    if has_negation:
        # Flip some sentiment
        pos_count, neg_count = pos_count * 0.5 + neg_count * 0.3, neg_count * 0.5 + pos_count * 0.3
    
    total = pos_count + neg_count
    if total == 0:
        return 0.0
    
    score = (pos_count - neg_count) / (pos_count + neg_count)
    return round(score, 3)


# ═══════════════════════════════════════════════════════════════════════════════
# TOPIC MODELING (Fast LDA)
# ═══════════════════════════════════════════════════════════════════════════════

class FastTopicModeler:
    """Fast LDA-based topic modeling."""
    
    def __init__(self, n_topics: int = 12):
        self.n_topics = n_topics
        self.vectorizer = None
        self.lda = None
        self.topic_labels = {}
    
    def fit_transform(self, texts: List[str]) -> np.ndarray:
        """Fit LDA and return topic assignments."""
        logger.info(f"Fitting LDA with {self.n_topics} topics...")
        
        # Vectorize
        self.vectorizer = CountVectorizer(
            max_df=0.95,
            min_df=10,
            max_features=3000,
            stop_words="english",
            ngram_range=(1, 1)  # Unigrams only for speed
        )
        
        doc_term = self.vectorizer.fit_transform(texts)
        logger.info(f"  Vocabulary size: {len(self.vectorizer.get_feature_names_out())}")
        
        # Fit LDA
        self.lda = LatentDirichletAllocation(
            n_components=self.n_topics,
            random_state=42,
            max_iter=10,  # Fewer iterations for speed
            learning_method="online",
            batch_size=256,
            n_jobs=-1,
            verbose=0
        )
        
        topic_dist = self.lda.fit_transform(doc_term)
        
        # Generate topic labels
        feature_names = self.vectorizer.get_feature_names_out()
        for idx, topic in enumerate(self.lda.components_):
            top_words = [feature_names[i] for i in topic.argsort()[:-4:-1]]
            self.topic_labels[idx] = "_".join(top_words)
        
        logger.info(f"  Topics: {list(self.topic_labels.values())}")
        
        return topic_dist
    
    def get_topics_df(self) -> pd.DataFrame:
        """Get topic summary dataframe."""
        feature_names = self.vectorizer.get_feature_names_out()
        rows = []
        for idx, topic in enumerate(self.lda.components_):
            top_indices = topic.argsort()[:-11:-1]
            top_words = [feature_names[i] for i in top_indices]
            rows.append({
                "topic_id": idx,
                "label": self.topic_labels[idx],
                "top_words": ", ".join(top_words)
            })
        return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

class NLPPipeline:
    """Fast NLP pipeline - completes in minutes."""
    
    def __init__(self, config: Optional[NLPConfig] = None):
        self.config = config or NLPConfig()
        self.topic_modeler = FastTopicModeler(self.config.n_topics)
    
    def load_data(self) -> pd.DataFrame:
        silver_path = self.config.silver_dir / "reviews.parquet"
        if silver_path.exists():
            return pd.read_parquet(silver_path)
        
        csv_path = self.config.silver_dir / "reviews.csv"
        if csv_path.exists():
            return pd.read_csv(csv_path)
        
        raise FileNotFoundError(f"No data found in {self.config.silver_dir}")
    
    def run(self, save: bool = True) -> pd.DataFrame:
        logger.info("╔" + "═" * 58 + "╗")
        logger.info("║" + " PharmaPulse NLP Pipeline (Fast) ".center(58) + "║")
        logger.info("╚" + "═" * 58 + "╝")
        
        # Load data
        df = self.load_data()
        n = len(df)
        logger.info(f"Loaded {n:,} reviews")
        
        # ─────────────────────────────────────────────────────────────
        # Side Effects (vectorized for speed)
        # ─────────────────────────────────────────────────────────────
        logger.info("\n[1/3] Extracting side effects...")
        
        se_results = [extract_side_effects(t) for t in tqdm(df["review_text"], desc="Side Effects")]
        
        df["side_effects"] = [r["effects"] for r in se_results]
        df["side_effect_categories"] = [r["categories"] for r in se_results]
        df["side_effect_count"] = [r["count"] for r in se_results]
        df["has_side_effects"] = [r["has_any"] for r in se_results]
        
        # Category flags
        for cat in SIDE_EFFECT_LEXICON.keys():
            df[f"has_{cat}"] = df["side_effect_categories"].apply(
                lambda x: cat in x if isinstance(x, list) else False
            )
        
        logger.info(f"  Found side effects in {df['has_side_effects'].sum():,} reviews ({df['has_side_effects'].mean()*100:.1f}%)")
        
        # ─────────────────────────────────────────────────────────────
        # Sentiment (vectorized)
        # ─────────────────────────────────────────────────────────────
        logger.info("\n[2/3] Analyzing sentiment...")
        
        df["overall_sentiment"] = [analyze_sentiment(t) for t in tqdm(df["review_text"], desc="Sentiment")]
        
        # Quick aspect sentiment using rating as proxy
        df["effectiveness_sentiment"] = df["overall_sentiment"]
        df["side_effects_sentiment"] = df.apply(
            lambda r: -0.5 if r["has_side_effects"] else 0.3, axis=1
        )
        
        logger.info(f"  Avg sentiment: {df['overall_sentiment'].mean():.3f}")
        
        # ─────────────────────────────────────────────────────────────
        # Topics (LDA)
        # ─────────────────────────────────────────────────────────────
        logger.info("\n[3/3] Topic modeling...")
        
        texts = df["review_text"].fillna("").astype(str).tolist()
        topic_dist = self.topic_modeler.fit_transform(texts)
        
        df["topic_id"] = topic_dist.argmax(axis=1)
        df["topic_probability"] = topic_dist.max(axis=1)
        df["topic_label"] = df["topic_id"].map(self.topic_modeler.topic_labels)
        
        # ─────────────────────────────────────────────────────────────
        # Save
        # ─────────────────────────────────────────────────────────────
        df["nlp_processed_at"] = datetime.now().isoformat()
        
        if save:
            self.config.output_dir.mkdir(parents=True, exist_ok=True)
            
            output_path = self.config.output_dir / "reviews_nlp.parquet"
            df.to_parquet(output_path, index=False)
            logger.info(f"\n✅ Saved: {output_path}")
            
            topics_df = self.topic_modeler.get_topics_df()
            topics_path = self.config.output_dir / "topics.parquet"
            topics_df.to_parquet(topics_path, index=False)
            logger.info(f"✅ Saved: {topics_path}")
        
        # ─────────────────────────────────────────────────────────────
        # Summary
        # ─────────────────────────────────────────────────────────────
        logger.info("\n" + "=" * 60)
        logger.info("✅ NLP PIPELINE COMPLETE")
        logger.info("=" * 60)
        logger.info(f"  Reviews processed: {n:,}")
        logger.info(f"  Side effects found: {df['has_side_effects'].sum():,} ({df['has_side_effects'].mean()*100:.1f}%)")
        logger.info(f"  Topics: {df['topic_id'].nunique()}")
        logger.info(f"  Avg sentiment: {df['overall_sentiment'].mean():.3f}")
        
        return df


if __name__ == "__main__":
    pipeline = NLPPipeline()
    df = pipeline.run()