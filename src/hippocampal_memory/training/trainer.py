"""Reproducible CPU-first training loop for autoencoders."""
from __future__ import annotations
import random
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from .checkpoint import save_checkpoint

@dataclass(frozen=True)
class TrainingConfig:
    """Training options recorded with experiment outputs."""
    epochs: int = 20
    batch_size: int = 32
    learning_rate: float = 1e-3
    loss: str = "bce"
    seed: int = 7
    device: str = "cpu"

def _mean_loss(model, loader, criterion, device) -> float:
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for (batch,) in loader:
            batch = batch.to(device)
            loss = criterion(model(batch), batch)
            total += float(loss) * len(batch)
            count += len(batch)
    return total / max(count, 1)

def train_autoencoder(model: nn.Module, train_data, validation_data=None,
                      config: TrainingConfig | None = None,
                      checkpoint_path: str | Path | None = None) -> dict:
    """Train with BCE or MSE and return epoch-level train/validation losses."""
    cfg = config or TrainingConfig()
    if cfg.epochs < 1 or cfg.batch_size < 1 or cfg.learning_rate <= 0:
        raise ValueError("epochs, batch_size, and learning_rate must be positive")
    if cfg.loss.lower() not in {"bce", "mse"}:
        raise ValueError("loss must be 'bce' or 'mse'")
    device = torch.device(cfg.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    x_train = torch.as_tensor(np.asarray(train_data), dtype=torch.float32)
    x_val = None if validation_data is None else torch.as_tensor(np.asarray(validation_data), dtype=torch.float32)
    if x_train.ndim != 2 or len(x_train) == 0:
        raise ValueError("train_data must be a non-empty 2-D matrix")
    if x_val is not None and (x_val.ndim != 2 or x_val.shape[1] != x_train.shape[1]):
        raise ValueError("validation_data must be a matrix with matching feature width")
    if cfg.loss.lower() == "bce" and (torch.any(x_train < 0) or torch.any(x_train > 1)):
        raise ValueError("BCE inputs must lie in [0, 1]")
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available() and device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
    model.to(device)
    generator = torch.Generator().manual_seed(cfg.seed)
    train_loader = DataLoader(TensorDataset(x_train), batch_size=cfg.batch_size,
                              shuffle=True, generator=generator)
    val_loader = None if x_val is None else DataLoader(TensorDataset(x_val), batch_size=cfg.batch_size)
    criterion = nn.BCELoss() if cfg.loss.lower() == "bce" else nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    history = {"train_loss": [], "validation_loss": []}
    for _ in range(cfg.epochs):
        model.train()
        total, count = 0.0, 0
        for (batch,) in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch), batch)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(batch)
            count += len(batch)
        history["train_loss"].append(total / max(count, 1))
        history["validation_loss"].append(
            None if val_loader is None else _mean_loss(model, val_loader, criterion, device))
    if checkpoint_path is not None:
        save_checkpoint(model, checkpoint_path, {"training_config": cfg.__dict__, "history": history})
    return history

def encode_numpy(model: nn.Module, data, device: str = "cpu", batch_size: int = 256) -> np.ndarray:
    """Encode a matrix in batches and return a CPU NumPy matrix."""
    model.eval()
    tensor = torch.as_tensor(np.asarray(data), dtype=torch.float32)
    outputs = []
    with torch.no_grad():
        for batch in tensor.split(batch_size):
            outputs.append(model.encode(batch.to(device)).cpu().numpy())
    return np.concatenate(outputs, axis=0)
