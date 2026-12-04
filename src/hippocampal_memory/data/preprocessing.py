"""Input normalization, controlled corruption, and similarity functions."""
from __future__ import annotations
import numpy as np
from numpy.typing import NDArray

def flatten_images(images: NDArray) -> NDArray:
    """Flatten images while preserving the batch dimension."""
    values = np.asarray(images)
    if values.ndim < 2:
        raise ValueError("images must have a batch and feature dimension")
    return values.reshape(values.shape[0], -1).astype(np.float32)

def normalize_images(images: NDArray, scale: float = 255.0) -> NDArray:
    """Convert byte-scale pixels to [0, 1]."""
    if scale <= 0:
        raise ValueError("scale must be positive")
    return np.clip(np.asarray(images, dtype=np.float32) / scale, 0.0, 1.0)

def hamming_distance(a: NDArray, b: NDArray):
    """Count unequal entries in vectors or corresponding rows."""
    left, right = np.asarray(a), np.asarray(b)
    if left.shape != right.shape:
        raise ValueError(f"Shapes must match, got {left.shape} and {right.shape}")
    result = np.count_nonzero(left != right, axis=-1)
    return float(result) if np.ndim(result) == 0 else result

def normalized_hamming_distance(a: NDArray, b: NDArray):
    """Return fraction of unequal entries."""
    values = np.asarray(a)
    if values.ndim == 0 or values.shape[-1] == 0:
        raise ValueError("Vectors must contain features")
    return np.asarray(hamming_distance(a, b)) / values.shape[-1]

def cosine_similarity(a: NDArray, b: NDArray, eps: float = 1e-12):
    """Calculate cosine similarity between matching vectors or row batches."""
    left, right = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if left.shape != right.shape:
        raise ValueError(f"Shapes must match, got {left.shape} and {right.shape}")
    numerator = np.sum(left * right, axis=-1)
    denominator = np.linalg.norm(left, axis=-1) * np.linalg.norm(right, axis=-1)
    result = numerator / np.maximum(denominator, eps)
    return float(result) if np.ndim(result) == 0 else result

def pairwise_cosine_similarity(vectors: NDArray, eps: float = 1e-12) -> NDArray:
    """Return a symmetric pairwise cosine-similarity matrix."""
    values = np.asarray(vectors, dtype=float)
    if values.ndim != 2:
        raise ValueError("vectors must be a 2-D matrix")
    norms = np.linalg.norm(values, axis=1)
    denom = np.maximum(norms[:, None] * norms[None, :], eps)
    return np.clip((values @ values.T) / denom, -1.0, 1.0)

def corrupt_binary_patterns(patterns: NDArray, corruption_fraction: float, seed: int = 7) -> NDArray:
    """Flip an exact rounded fraction of bits in each row."""
    source = np.asarray(patterns)
    if source.ndim not in (1, 2):
        raise ValueError("patterns must be a vector or matrix")
    if not 0 <= corruption_fraction <= 1:
        raise ValueError("corruption_fraction must be in [0, 1]")
    was_vector = source.ndim == 1
    result = source[None, :].copy() if was_vector else source.copy()
    count = int(round(result.shape[1] * corruption_fraction))
    rng = np.random.default_rng(seed)
    for row in result:
        if count:
            indices = rng.choice(result.shape[1], size=count, replace=False)
            row[indices] = 1 - row[indices]
    return result[0] if was_vector else result
