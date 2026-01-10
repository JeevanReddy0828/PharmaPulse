"""
PharmaPulse Retrieval Module
============================
FAISS-based semantic search over drug reviews.
"""

from .build_index import (
    RetrievalConfig,
    EmbeddingEngine,
    FAISSIndex,
    DrugReviewRetriever,
    build_index,
)

__all__ = [
    "RetrievalConfig",
    "EmbeddingEngine",
    "FAISSIndex",
    "DrugReviewRetriever",
    "build_index",
]
