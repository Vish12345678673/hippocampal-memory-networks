"""Dense autoencoder baseline."""
import torch
from torch import nn

class DenseAutoencoder(nn.Module):
    """One-layer dense encoder and sigmoid reconstruction decoder."""
    def __init__(self, input_dim: int, latent_dim: int = 64):
        super().__init__()
        if input_dim < 1 or latent_dim < 1:
            raise ValueError("Dimensions must be positive")
        self.input_dim, self.latent_dim = input_dim, latent_dim
        self.encoder = nn.Sequential(nn.Linear(input_dim, latent_dim), nn.ReLU())
        self.decoder = nn.Sequential(nn.Linear(latent_dim, input_dim), nn.Sigmoid())

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, code: torch.Tensor) -> torch.Tensor:
        return self.decoder(code)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))
