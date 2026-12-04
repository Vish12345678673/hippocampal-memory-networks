"""Matplotlib figures generated from measured experiment outputs."""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ..data.preprocessing import pairwise_cosine_similarity
from ..evaluation.similarity import pair_cosine_similarities

def plot_inputs(patterns, path: str | Path) -> Path:
    """Plot a grid of actual generated binary inputs."""
    x = np.asarray(patterns)
    count = min(12, len(x))
    cols = min(4, count)
    rows = int(np.ceil(count / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(8, 2 * rows), squeeze=False)
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i < count:
            side = int(np.sqrt(x.shape[1]))
            image = x[i].reshape(side, side) if side * side == x.shape[1] else x[i][None, :]
            ax.imshow(image, cmap="gray_r", vmin=0, vmax=1, aspect="auto")
            ax.set_title(f"Sample {i}")
    fig.suptitle("Synthetic binary input patterns")
    return _save(fig, path)

def plot_activation_heatmap(codes, path: str | Path) -> Path:
    """Plot neural activation values across patterns and units."""
    fig, ax = plt.subplots(figsize=(10, 4))
    image = ax.imshow(np.asarray(codes)[:24], aspect="auto", interpolation="nearest", cmap="viridis")
    ax.set(title="Neural activation heatmap", xlabel="Neuron", ylabel="Pattern")
    fig.colorbar(image, ax=ax, label="Activation")
    return _save(fig, path)

def plot_similarity_matrix(vectors, path: str | Path, title: str = "Cosine similarity") -> Path:
    """Save a pairwise cosine similarity heatmap."""
    matrix = pairwise_cosine_similarity(np.asarray(vectors)[:32])
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set(title=title, xlabel="Pattern", ylabel="Pattern")
    fig.colorbar(image, ax=ax)
    return _save(fig, path)

def plot_similarity_distribution(inputs, codes, pair_indices, path: str | Path) -> Path:
    """Compare measured input and encoded related-pair cosine distributions."""
    input_similarity = pair_cosine_similarities(inputs, pair_indices)
    code_similarity = pair_cosine_similarities(codes, pair_indices)
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(-1, 1, 16)
    ax.hist(input_similarity, bins=bins, alpha=.65, label="Input")
    ax.hist(code_similarity, bins=bins, alpha=.65, label="Encoded")
    ax.set(xlabel="Cosine similarity", ylabel="Pair count", title="Related-pair similarity distributions")
    ax.legend()
    fig.tight_layout()
    return _save(fig, path)

def plot_separation(comparison: pd.DataFrame, path: str | Path) -> Path:
    """Compare related-pair input and encoded cosine means."""
    fig, ax = plt.subplots(figsize=(9, 4))
    labels = comparison["model"].tolist()
    x = np.arange(len(labels))
    width = .36
    ax.bar(x - width / 2, comparison["mean_input_cosine_similarity"], width, label="Input")
    ax.bar(x + width / 2, comparison["mean_encoded_cosine_similarity"], width, label="Encoded")
    ax.set_xticks(x, labels, rotation=20, ha="right")
    ax.set_ylabel("Mean related-pair cosine")
    ax.set_title("Pattern separation comparison")
    ax.legend()
    fig.tight_layout()
    return _save(fig, path)

def plot_sparsity(comparison: pd.DataFrame, path: str | Path) -> Path:
    """Compare configured k/width with measured active-value fraction."""
    rows = comparison[comparison["target_sparsity"].notna()]
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(rows))
    ax.bar(x - .18, rows["activation_ratio"], .36, label="Measured active ratio")
    ax.bar(x + .18, rows["target_sparsity"], .36, label="Target k / width")
    ax.set_xticks(x, rows["model"], rotation=20, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Active values / all code positions")
    ax.set_title("Sparse activation comparison")
    ax.legend()
    fig.tight_layout()
    return _save(fig, path)

def plot_network_size(comparison: pd.DataFrame, path: str | Path) -> Path:
    """Plot separation and reconstruction against hidden width."""
    rows = comparison.dropna(subset=["hidden_dim", "reconstruction_mse"])
    rows = rows[rows["model"].str.startswith("DG Sparse")]
    summary = rows.groupby("hidden_dim")[["separation_gain", "reconstruction_mse"]].mean()
    fig, first = plt.subplots(figsize=(7, 4))
    first.plot(summary.index, summary["separation_gain"], marker="o", label="Separation gain")
    first.set(xlabel="Hidden neuron count", ylabel="Mean separation gain")
    second = first.twinx()
    second.plot(summary.index, summary["reconstruction_mse"], marker="s", color="tab:orange", label="Reconstruction MSE")
    second.set_ylabel("Mean reconstruction MSE")
    first.set_title("Network size versus performance")
    lines = first.get_lines() + second.get_lines()
    first.legend(lines, [line.get_label() for line in lines], loc="best")
    fig.tight_layout()
    return _save(fig, path)

def plot_retrieval(truth, cue, recalled, path: str | Path) -> Path:
    """Visualize stored code, corrupted cue, and recalled code."""
    fig, axes = plt.subplots(3, 1, figsize=(9, 3.2))
    for ax, row, label in zip(axes, (truth, cue, recalled), ("Stored", "Corrupted cue", "Retrieved")):
        ax.imshow(np.asarray(row)[None, :], aspect="auto", cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_yticks([])
        ax.set_ylabel(label)
    axes[-1].set_xlabel("Representation bit")
    fig.suptitle("Associative memory retrieval example")
    return _save(fig, path)

def plot_noise_curve(memory_results: pd.DataFrame, path: str | Path) -> Path:
    """Plot retrieval accuracy by noise and stored memory load."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for load, rows in memory_results.groupby("memory_load"):
        for column, method, style in [
            ("hopfield_bit_accuracy", "Hopfield", "-"),
            ("nearest_bit_accuracy", "Nearest neighbor", "--")]:
            grouped = rows.groupby("noise_fraction")[column].mean()
            ax.plot(grouped.index, grouped.values, marker="o", linestyle=style,
                    label=f"{method}, load {load}")
    ax.set(xlabel="Corrupted representation fraction", ylabel="Bitwise accuracy",
           title="Memory retrieval versus noise and load", ylim=(0, 1.02))
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    return _save(fig, path)

def plot_model_performance(comparison: pd.DataFrame, path: str | Path) -> Path:
    """Show separation/reconstruction tradeoff for evaluated models."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    rows = comparison.dropna(subset=["reconstruction_mse"])
    ax.scatter(rows["reconstruction_mse"], rows["separation_gain"])
    for row in rows.itertuples():
        ax.annotate(row.model, (row.reconstruction_mse, row.separation_gain), fontsize=7)
    ax.set(xlabel="Reconstruction MSE", ylabel="Separation gain",
           title="Separation versus information preservation")
    fig.tight_layout()
    return _save(fig, path)

def _save(fig, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return target
