"""k-Winners-Take-All with gradients through selected activation values."""
import torch
from torch import nn

class KWinnersTakeAll(nn.Module):
    """Retain top-k entries of each row; non-selected values are suppressed."""
    def __init__(self, sparsity: float):
        super().__init__()
        if not 0 < sparsity <= 1:
            raise ValueError("sparsity must be in (0, 1]")
        self.sparsity = float(sparsity)

    def active_count(self, width: int) -> int:
        """Return selected neuron count for this layer width."""
        return max(1, min(width, int(round(width * self.sparsity))))

    def forward(self, activations: torch.Tensor) -> torch.Tensor:
        if activations.ndim != 2:
            raise ValueError("k-WTA expects a (batch, neurons) tensor")
        k = self.active_count(activations.shape[1])
        indices = torch.topk(activations, k=k, dim=1, sorted=False).indices
        mask = torch.zeros_like(activations).scatter_(1, indices, 1.0)
        return activations * mask
