import numpy as np
import pytest
import torch
from hippocampal_memory.models.dg_sparse_layer import KWinnersTakeAll
from hippocampal_memory.models.autoencoder import DenseAutoencoder
from hippocampal_memory.models.dg_model import SparseAutoencoder
from hippocampal_memory.training.trainer import TrainingConfig, train_autoencoder

def test_kwta_keeps_exact_top_k_and_propagates_gradient():
    x = torch.arange(1, 13, dtype=torch.float32).reshape(3, 4).requires_grad_()
    layer = KWinnersTakeAll(.5)
    y = layer(x)
    assert torch.count_nonzero(y, dim=1).tolist() == [2, 2, 2]
    y.sum().backward()
    assert torch.count_nonzero(x.grad, dim=1).tolist() == [2, 2, 2]

def test_autoencoder_shapes_and_sparse_code():
    x = torch.rand(5, 16)
    dense = DenseAutoencoder(16, 8)
    sparse = SparseAutoencoder(16, 12, .25)
    assert dense(x).shape == (5, 16)
    assert sparse(x).shape == (5, 16)
    assert sparse.encode(x).shape == (5, 12)
    assert torch.all((dense(x) >= 0) & (dense(x) <= 1))

def test_training_reduces_loss_on_controlled_patterns():
    torch.set_num_threads(1)
    patterns = np.tile(np.array([[0, 0, 1, 1, 0, 1, 0, 1],
                                 [1, 1, 0, 0, 1, 0, 1, 0]], dtype=np.float32), (12, 1))
    torch.manual_seed(3)
    model = DenseAutoencoder(8, 8)
    history = train_autoencoder(model, patterns, patterns,
        TrainingConfig(epochs=18, batch_size=8, learning_rate=.03, seed=3))
    assert history["train_loss"][-1] < history["train_loss"][0]
    assert history["validation_loss"][-1] is not None
