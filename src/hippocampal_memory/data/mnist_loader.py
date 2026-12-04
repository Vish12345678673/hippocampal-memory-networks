"""Optional MNIST loading and pair selection; downloads require explicit opt-in."""
from pathlib import Path
import numpy as np

def load_mnist(root: str | Path = "data/raw", train: bool = True,
               download: bool = False, limit: int | None = None, seed: int = 7):
    """Return flattened normalized images and labels; never downloads by default."""
    try:
        from torchvision.datasets import MNIST
        from torchvision.transforms import ToTensor
    except Exception as exc:
        raise RuntimeError("MNIST needs working torch and torchvision installations") from exc
    dataset = MNIST(root=str(root), train=train, download=download, transform=ToTensor())
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive or None")
    if limit is not None and limit < len(dataset):
        indices = np.sort(np.random.default_rng(seed).choice(len(dataset), limit, replace=False))
    else:
        indices = range(len(dataset))
    selected = [dataset[int(index)] for index in indices]
    images = np.stack([image.numpy().reshape(-1) for image, _ in selected]).astype(np.float32)
    labels = np.asarray([label for _, label in selected], dtype=np.int64)
    return images, labels

def select_similar_image_pairs(images, labels, n_pairs: int = 5,
                               different_labels_only: bool = True):
    """Return the most cosine-similar unique image pairs and their similarities."""
    values = np.asarray(images, dtype=np.float64)
    targets = np.asarray(labels)
    if values.ndim != 2 or targets.ndim != 1 or len(values) != len(targets):
        raise ValueError("images must be a matrix with one label per row")
    if len(values) < 2 or n_pairs < 1:
        raise ValueError("At least two images and one requested pair are required")
    norms = np.linalg.norm(values, axis=1)
    similarities = values @ values.T
    similarities /= np.maximum(norms[:, None] * norms[None, :], 1e-12)
    allowed = np.triu(np.ones(similarities.shape, dtype=bool), k=1)
    if different_labels_only:
        allowed &= targets[:, None] != targets[None, :]
    candidates = np.argwhere(allowed)
    if len(candidates) == 0:
        raise ValueError("No candidate image pairs satisfy the label constraint")
    scores = similarities[candidates[:, 0], candidates[:, 1]]
    order = np.argsort(scores)[::-1][:n_pairs]
    pairs = candidates[order].astype(np.int64)
    return pairs, scores[order]
