"""YAML-backed experiment configuration."""
from dataclasses import dataclass
from pathlib import Path
import yaml

@dataclass(frozen=True)
class ExperimentConfig:
    seed: int = 7
    n_groups: int = 48
    n_features: int = 64
    flips_per_variant: int = 4
    similarity_flips: tuple[int, ...] = (2, 4, 8)
    train_fraction: float = 0.70
    validation_fraction: float = 0.15
    epochs: int = 12
    batch_size: int = 16
    learning_rate: float = 0.01
    hidden_sizes: tuple[int, ...] = (64, 96)
    sparsity_levels: tuple[float, ...] = (0.05, 0.10)
    noise_levels: tuple[float, ...] = (0.0, 0.10, 0.20, 0.30)
    memory_loads: tuple[int, ...] = (2, 4, 7)
    retrieval_iterations: int = 20
    loss: str = "bce"

def load_experiment_config(path: str | Path) -> ExperimentConfig:
    """Read YAML into a validated experiment configuration."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    for key in ("hidden_sizes", "sparsity_levels", "noise_levels",
                "memory_loads", "similarity_flips"):
        if key in data:
            data[key] = tuple(data[key])
    config = ExperimentConfig(**data)
    validate_config(config)
    return config

def validate_config(config: ExperimentConfig) -> None:
    """Raise clear errors for invalid experiment settings."""
    if config.n_groups < 6 or config.n_features < 2 or config.epochs < 1:
        raise ValueError("Need at least six groups, two features, and one epoch")
    if not 0 <= config.flips_per_variant <= config.n_features:
        raise ValueError("flips_per_variant is outside valid range")
    if not config.similarity_flips or any(not 0 <= value <= config.n_features
                                          for value in config.similarity_flips):
        raise ValueError("similarity_flips must be non-empty and within feature width")
    if not config.hidden_sizes or min(config.hidden_sizes) < 1:
        raise ValueError("hidden_sizes must contain positive widths")
    if any(not 0 < s <= 1 for s in config.sparsity_levels):
        raise ValueError("sparsity levels must be in (0, 1]")
    if any(not 0 <= n <= 1 for n in config.noise_levels):
        raise ValueError("noise levels must be in [0, 1]")
    if not config.memory_loads or min(config.memory_loads) < 2:
        raise ValueError("memory_loads must contain counts of at least two")
    if config.loss.lower() not in {"bce", "mse"}:
        raise ValueError("loss must be bce or mse")
