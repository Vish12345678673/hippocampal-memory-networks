"""Pattern separation, information preservation, and retrieval metrics."""
from __future__ import annotations
import numpy as np
from numpy.typing import NDArray
from ..data.preprocessing import hamming_distance
from .similarity import pair_cosine_similarities
from .sparsity import activation_ratio, representation_overlap

def evaluate_representation(inputs: NDArray, codes: NDArray, pair_indices: NDArray,
                            reconstruction: NDArray | None = None,
                            target_sparsity: float | None = None,
                            unrelated_pair_indices: NDArray | None = None) -> dict:
    """Measure related-pair separation, unrelated pairs, sparsity, and reconstruction."""
    x, z = np.asarray(inputs, dtype=float), np.asarray(codes, dtype=float)
    pairs = np.asarray(pair_indices, dtype=np.int64).reshape(-1, 2)
    if x.ndim != 2 or z.ndim != 2 or len(x) != len(z):
        raise ValueError("inputs and codes must be row-aligned matrices")
    if len(pairs) == 0:
        raise ValueError("At least one related pair is required")
    input_sims = pair_cosine_similarities(x, pairs)
    code_sims = pair_cosine_similarities(z, pairs)
    hamming = [hamming_distance(x[i], x[j]) for i, j in pairs]
    overlaps = [representation_overlap(z[i], z[j]) for i, j in pairs]
    result = {
        "related_pair_count": int(len(pairs)),
        "mean_input_cosine_similarity": float(np.mean(input_sims)),
        "mean_encoded_cosine_similarity": float(np.mean(code_sims)),
        "separation_gain": float(np.mean(input_sims) - np.mean(code_sims)),
        "mean_input_hamming_distance": float(np.mean(hamming)),
        "mean_representation_overlap": float(np.mean(overlaps)),
        "activation_ratio": activation_ratio(z),
        "target_sparsity": target_sparsity,
    }
    if unrelated_pair_indices is not None and len(unrelated_pair_indices):
        unrelated = np.asarray(unrelated_pair_indices, dtype=np.int64).reshape(-1, 2)
        unrelated_input = pair_cosine_similarities(x, unrelated)
        unrelated_code = pair_cosine_similarities(z, unrelated)
        result.update({
            "unrelated_pair_count": int(len(unrelated)),
            "mean_unrelated_input_cosine_similarity": float(np.mean(unrelated_input)),
            "mean_unrelated_encoded_cosine_similarity": float(np.mean(unrelated_code)),
            "unrelated_separation_gain": float(np.mean(unrelated_input) - np.mean(unrelated_code)),
        })
    if reconstruction is not None:
        recon = np.asarray(reconstruction, dtype=float)
        if recon.shape != x.shape:
            raise ValueError("reconstruction shape must match inputs")
        result["reconstruction_mse"] = float(np.mean((x - recon) ** 2))
    return result

def retrieval_metrics(targets: NDArray, retrieved: NDArray, cues: NDArray) -> dict:
    """Compute bitwise accuracy, exact rate, and mean Hamming distances."""
    target, recalled, cue = np.asarray(targets), np.asarray(retrieved), np.asarray(cues)
    if target.shape != recalled.shape or target.shape != cue.shape or target.ndim != 2:
        raise ValueError("targets, retrieved, and cues must be aligned matrices")
    before = np.asarray(hamming_distance(target, cue))
    after = np.asarray(hamming_distance(target, recalled))
    return {
        "bitwise_accuracy": float(np.mean(target == recalled)),
        "exact_retrieval_rate": float(np.mean(np.all(target == recalled, axis=1))),
        "mean_hamming_before": float(np.mean(before)),
        "mean_hamming_after": float(np.mean(after)),
    }
