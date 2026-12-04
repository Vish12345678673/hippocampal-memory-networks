"""Dentate-Gyrus-inspired sparse autoencoder (computational analogy)."""
import torch
from torch import nn
from .dg_sparse_layer import KWinnersTakeAll

class SparseAutoencoder(nn.Module):
    """Dense projection, ReLU, k-WTA competition, and reconstruction decoder."""
    def __init__(self, input_dim: int, hidden_dim: int = 128, sparsity: float = 0.05):
        super().__init__()
        if input_dim < 1 or hidden_dim < 1:
            raise ValueError("Dimensions must be positive")
        self.input_dim, self.hidden_dim, self.sparsity = input_dim, hidden_dim, sparsity
        self.projection = nn.Linear(input_dim, hidden_dim)
        self.activation = nn.ReLU()
        self.competition = KWinnersTakeAll(sparsity)
        self.decoder = nn.Sequential(nn.Linear(hidden_dim, input_dim), nn.Sigmoid())

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.competition(self.activation(self.projection(x)))

    def decode(self, code: torch.Tensor) -> torch.Tensor:
        return self.decoder(code)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))
