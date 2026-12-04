"""Activation sparsity and overlap metrics."""
import numpy as np
from numpy.typing import NDArray

def activation_ratio(codes: NDArray, threshold: float = 0.0) -> float:
    """Fraction of activations above threshold."""
    x = np.asarray(codes)
    if x.size == 0:
        raise ValueError("codes cannot be empty")
    return float(np.mean(x > threshold))

def representation_overlap(a: NDArray, b: NDArray, threshold: float = 0.0) -> float:
    """Jaccard overlap between two active-neuron sets."""
    left, right = np.asarray(a) > threshold, np.asarray(b) > threshold
    if left.shape != right.shape:
        raise ValueError("Representations must have matching shapes")
    union = np.count_nonzero(left | right)
    return float(np.count_nonzero(left & right) / union) if union else 1.0
