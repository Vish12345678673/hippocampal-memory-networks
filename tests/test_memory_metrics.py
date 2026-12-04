import numpy as np
from hippocampal_memory.models.ca3_memory import (HopfieldMemory, corrupt_bipolar,
    nearest_neighbor_retrieve, to_bipolar)
from hippocampal_memory.data.preprocessing import hamming_distance
from hippocampal_memory.evaluation.metrics import evaluate_representation, retrieval_metrics
from hippocampal_memory.evaluation.sparsity import activation_ratio, representation_overlap

def test_hebbian_weights_have_zero_diagonal_and_expected_values():
    patterns = np.array([[1, 1, -1, -1], [1, -1, 1, -1]], dtype=np.int8)
    memory = HopfieldMemory()
    memory.store(patterns)
    np.testing.assert_allclose(np.diag(memory.weights), 0)
    np.testing.assert_allclose(memory.weights, (patterns.T @ patterns) / 4 * (1 - np.eye(4)))

def test_hopfield_recovers_single_pattern_from_one_bit_flip():
    stored = np.ones(12, dtype=np.int8)
    memory = HopfieldMemory()
    memory.store(stored)
    cue = stored.copy()
    cue[3] *= -1
    recalled, iterations, converged = memory.retrieve(cue, 10, 1)
    np.testing.assert_array_equal(recalled, stored)
    assert converged and iterations <= 10

def test_corruption_bipolar_conversion_and_nearest_neighbor():
    patterns = np.array([[1, -1, 1, -1], [-1, 1, -1, 1]], dtype=np.int8)
    noisy = corrupt_bipolar(patterns, .25, 9)
    assert np.all(hamming_distance(patterns, noisy) == 1)
    np.testing.assert_array_equal(nearest_neighbor_retrieve(noisy, patterns), patterns)
    np.testing.assert_array_equal(to_bipolar(np.array([[0., 2.], [3., 0.]])), [[-1, 1], [1, -1]])

def test_representation_and_retrieval_metrics():
    x = np.array([[1., 1, 0], [1, 0, 1]])
    codes = np.array([[1., 0], [0, 1]])
    result = evaluate_representation(x, codes, np.array([[0, 1]]), x.copy(), .5)
    assert result["mean_input_cosine_similarity"] > result["mean_encoded_cosine_similarity"]
    assert result["separation_gain"] > 0
    assert result["reconstruction_mse"] == 0
    assert activation_ratio(codes) == .5
    assert representation_overlap(codes[0], codes[1]) == 0
    recalled = np.array([[1, -1], [-1, 1]])
    cue = np.array([[-1, -1], [-1, 1]])
    retrieval = retrieval_metrics(np.array([[1, -1], [-1, 1]]), recalled, cue)
    assert retrieval["bitwise_accuracy"] == 1
    assert retrieval["exact_retrieval_rate"] == 1
