"""Portable PyTorch checkpoint helpers."""
from pathlib import Path
import torch

def save_checkpoint(model, path: str | Path, metadata: dict | None = None) -> Path:
    """Write model weights and metadata atomically."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    torch.save({"state_dict": model.state_dict(), "metadata": metadata or {}}, temporary)
    temporary.replace(target)
    return target

def load_checkpoint(model, path: str | Path, map_location: str = "cpu", strict: bool = True) -> dict:
    """Load weights into a compatible model and return saved metadata."""
    checkpoint = torch.load(Path(path), map_location=map_location, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"], strict=strict)
    return checkpoint.get("metadata", {})
