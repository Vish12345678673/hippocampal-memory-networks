"""Pairwise and related-pair similarity analysis."""
from __future__ import annotations
import numpy as np
from numpy.typing import NDArray
from ..data.preprocessing import cosine_similarity, pairwise_cosine_similarity

def pair_cosine_similarities(vectors: NDArray, pair_indices: NDArray) -> NDArray:
    """Calculate cosine similarity for an explicit list of row-index pairs."""
    x, pairs = np.asarray(vectors, dtype=float), np.asarray(pair_indices, dtype=np.int64)
    if x.ndim != 2 or pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError("Expected a matrix and a (pairs, 2) index array")
    if np.any(pairs < 0) or np.any(pairs >= len(x)):
        raise ValueError("pair index is outside vectors")
    return np.asarray([cosine_similarity(x[i], x[j]) for i, j in pairs], dtype=float)

__all__ = ["cosine_similarity", "pairwise_cosine_similarity", "pair_cosine_similarities"]
