import numpy as np
from hippocampal_memory.data.synthetic import generate_synthetic_patterns, group_train_validation_test_split
from hippocampal_memory.data.preprocessing import (cosine_similarity, corrupt_binary_patterns,
    hamming_distance, normalize_images, pairwise_cosine_similarity)

def test_synthetic_generation_reproducible_and_exact_distance():
    a = generate_synthetic_patterns(8, 32, 2, 5, 11)
    b = generate_synthetic_patterns(8, 32, 2, 5, 11)
    np.testing.assert_array_equal(a.patterns, b.patterns)
    assert a.patterns.shape == (16, 32)
    np.testing.assert_array_equal(hamming_distance(a.patterns[a.pair_indices[:, 0]], a.patterns[a.pair_indices[:, 1]]), 5)

def test_group_split_has_no_group_leakage():
    data = generate_synthetic_patterns(30, 16, 2, 2, 4)
    split = group_train_validation_test_split(data.group_ids, 4)
    groups = [set(data.group_ids[idx]) for idx in split.values()]
    assert groups[0].isdisjoint(groups[1])
    assert groups[0].isdisjoint(groups[2])
    assert groups[1].isdisjoint(groups[2])

def test_similarity_and_preprocessing_values():
    assert cosine_similarity(np.array([1, 0]), np.array([1, 1])) == pytest.approx(1 / np.sqrt(2))
    assert hamming_distance(np.array([1, 0, 1]), np.array([1, 1, 0])) == 2
    np.testing.assert_allclose(pairwise_cosine_similarity(np.eye(2)), np.eye(2))
    np.testing.assert_allclose(normalize_images(np.array([0, 127.5, 255])), [0, .5, 1])

def test_corruption_flips_exact_count_and_repeats_by_seed():
    x = np.zeros((4, 20), dtype=np.int8)
    a = corrupt_binary_patterns(x, .25, 12)
    b = corrupt_binary_patterns(x, .25, 12)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(np.count_nonzero(a != x, axis=1), [5] * 4)

import pytest

def test_mnist_similar_pair_selection_uses_different_labels():
    from hippocampal_memory.data.mnist_loader import select_similar_image_pairs
    images = np.array([[1., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    labels = np.array([2, 7, 1])
    pairs, similarities = select_similar_image_pairs(images, labels, n_pairs=2)
    assert pairs.shape == (2, 2)
    assert np.all(labels[pairs[:, 0]] != labels[pairs[:, 1]])
    assert similarities[0] == 1.0