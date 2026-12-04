"""Simplified Hopfield autoassociative memory inspired by CA3 models."""
from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray

def fit_bipolar_thresholds(patterns: NDArray):
    """Learn a mean threshold for each varying feature dimension."""
    values = np.asarray(patterns, dtype=np.float64)
    if values.ndim != 2 or len(values) < 2:
        raise ValueError("patterns must be a matrix with at least two rows")
    threshold = np.mean(values, axis=0)
    keep = np.ptp(values, axis=0) > 0
    if not np.any(keep):
        raise ValueError("All representation dimensions are constant")
    return threshold, keep

def to_bipolar(patterns: NDArray, threshold=0.0, keep=None) -> NDArray:
    """Map above-threshold values to +1, others to -1."""
    values = np.asarray(patterns)
    threshold_values = np.asarray(threshold)
    if keep is not None:
        mask = np.asarray(keep, dtype=bool)
        values = values[..., mask]
        if threshold_values.ndim > 0:
            threshold_values = threshold_values[mask]
    return np.where(values > threshold_values, 1, -1).astype(np.int8)

@dataclass
class HopfieldMemory:
    """Hebbian autoassociative memory with asynchronous sign updates."""
    weights: NDArray | None = None
    stored_patterns: NDArray | None = None

    def store(self, patterns: NDArray) -> None:
        """Store one or more bipolar patterns using normalized Hebbian weights."""
        values = np.asarray(patterns, dtype=np.int8)
        if values.ndim == 1:
            values = values[None, :]
        if values.ndim != 2 or values.shape[0] < 1:
            raise ValueError("patterns must be a non-empty vector or matrix")
        if not np.all(np.isin(values, [-1, 1])):
            raise ValueError("Hopfield patterns must contain only -1 and +1")
        weights = values.astype(float).T @ values.astype(float) / values.shape[1]
        np.fill_diagonal(weights, 0.0)
        self.weights, self.stored_patterns = weights, values.copy()

    def retrieve(self, cue: NDArray, max_iterations: int = 20, seed: int = 7):
        """Asynchronously update a cue until convergence or the iteration limit."""
        if self.weights is None:
            raise RuntimeError("Store patterns before retrieval")
        if max_iterations < 1:
            raise ValueError("max_iterations must be positive")
        state = np.asarray(cue, dtype=np.int8).copy()
        if state.ndim != 1 or len(state) != self.weights.shape[0]:
            raise ValueError("Cue size must match stored pattern width")
        if not np.all(np.isin(state, [-1, 1])):
            raise ValueError("Cue must be bipolar")
        rng = np.random.default_rng(seed)
        for iteration in range(1, max_iterations + 1):
            previous = state.copy()
            for index in rng.permutation(len(state)):
                field = float(self.weights[index] @ state)
                if field != 0:
                    state[index] = 1 if field > 0 else -1
            if np.array_equal(state, previous):
                return state, iteration, True
        return state, max_iterations, False

def corrupt_bipolar(patterns: NDArray, corruption_fraction: float, seed: int = 7) -> NDArray:
    """Flip a fixed rounded fraction of +/-1 values per row."""
    values = np.asarray(patterns, dtype=np.int8)
    vector = values.ndim == 1
    if vector:
        values = values[None, :]
    if values.ndim != 2:
        raise ValueError("patterns must be a vector or matrix")
    if not 0 <= corruption_fraction <= 1:
        raise ValueError("corruption_fraction must be in [0, 1]")
    rng = np.random.default_rng(seed)
    count = int(round(values.shape[1] * corruption_fraction))
    result = values.copy()
    for row in result:
        if count:
            row[rng.choice(values.shape[1], size=count, replace=False)] *= -1
    return result[0] if vector else result

def nearest_neighbor_retrieve(cues: NDArray, memories: NDArray) -> NDArray:
    """Select the stored pattern with minimum Hamming distance."""
    queries, stored = np.asarray(cues, dtype=np.int8), np.asarray(memories, dtype=np.int8)
    if queries.ndim == 1:
        queries = queries[None, :]
    if stored.ndim != 2 or queries.ndim != 2 or queries.shape[1] != stored.shape[1]:
        raise ValueError("Cue and memory dimensions must match")
    distances = np.count_nonzero(queries[:, None, :] != stored[None, :, :], axis=2)
    return stored[np.argmin(distances, axis=1)]
