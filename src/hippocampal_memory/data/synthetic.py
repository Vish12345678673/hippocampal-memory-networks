"""Reproducible grouped synthetic binary patterns."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray

@dataclass(frozen=True)
class SyntheticPatternDataset:
    """Patterns and metadata that keep variants in one prototype group."""
    patterns: NDArray[np.float32]
    group_ids: NDArray[np.int64]
    pair_ids: NDArray[np.int64]
    pair_indices: NDArray[np.int64]
    pair_hamming: NDArray[np.int64]

def generate_synthetic_patterns(n_groups: int = 40, n_features: int = 64,
                                variants_per_group: int = 2, flips_per_variant: int = 4,
                                seed: int = 7) -> SyntheticPatternDataset:
    """Generate random prototypes and variants differing in exactly k bits."""
    if n_groups < 2 or n_features < 2 or variants_per_group < 2:
        raise ValueError("Need at least two groups, features, and variants per group")
    if not 0 <= flips_per_variant <= n_features:
        raise ValueError("flips_per_variant must be between zero and n_features")
    rng = np.random.default_rng(seed)
    prototypes = rng.integers(0, 2, size=(n_groups, n_features), dtype=np.int8)
    rows, groups, pairs, distances = [], [], [], []
    for group_id, prototype in enumerate(prototypes):
        base_index = len(rows)
        rows.append(prototype.copy())
        groups.append(group_id)
        for _ in range(variants_per_group - 1):
            variant = prototype.copy()
            if flips_per_variant:
                selected = rng.choice(n_features, size=flips_per_variant, replace=False)
                variant[selected] = 1 - variant[selected]
            variant_index = len(rows)
            rows.append(variant)
            groups.append(group_id)
            pairs.append((base_index, variant_index))
            distances.append(flips_per_variant)
    group_ids = np.asarray(groups, dtype=np.int64)
    return SyntheticPatternDataset(
        np.asarray(rows, dtype=np.float32), group_ids, group_ids.copy(),
        np.asarray(pairs, dtype=np.int64).reshape(-1, 2),
        np.asarray(distances, dtype=np.int64))

def group_train_validation_test_split(group_ids: NDArray, seed: int = 7,
                                      train_fraction: float = 0.7,
                                      validation_fraction: float = 0.15) -> dict[str, NDArray]:
    """Split sample indices by prototype group to prevent related-pair leakage."""
    if not 0 < train_fraction < 1 or not 0 <= validation_fraction < 1:
        raise ValueError("Fractions must lie in [0, 1]")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("Train and validation fractions must sum to less than one")
    unique = np.unique(group_ids)
    if len(unique) < 3:
        raise ValueError("At least three groups are required")
    shuffled = np.random.default_rng(seed).permutation(unique)
    n_train = min(max(1, round(len(unique) * train_fraction)), len(unique) - 2)
    n_validation = min(max(1, round(len(unique) * validation_fraction)),
                       len(unique) - n_train - 1)
    groups = {"train": shuffled[:n_train],
              "validation": shuffled[n_train:n_train + n_validation],
              "test": shuffled[n_train + n_validation:]}
    return {name: np.flatnonzero(np.isin(group_ids, members)).astype(np.int64)
            for name, members in groups.items()}
