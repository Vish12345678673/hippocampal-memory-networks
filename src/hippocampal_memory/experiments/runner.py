"""Execute grouped synthetic, neural encoding, and associative-memory experiments."""
from __future__ import annotations
from dataclasses import asdict, replace
from datetime import datetime, timezone
from itertools import combinations
import json
from pathlib import Path
import sys
import uuid
import numpy as np
import pandas as pd
import torch
from ..data.synthetic import generate_synthetic_patterns, group_train_validation_test_split
from ..models.autoencoder import DenseAutoencoder
from ..models.dg_model import SparseAutoencoder
from ..models.ca3_memory import (HopfieldMemory, corrupt_bipolar,
    fit_bipolar_thresholds, nearest_neighbor_retrieve, to_bipolar)
from ..training.trainer import TrainingConfig, train_autoencoder, encode_numpy
from ..evaluation.metrics import evaluate_representation
from ..experiments.configurations import ExperimentConfig, validate_config
from ..visualization.plots import (plot_inputs, plot_activation_heatmap,
    plot_similarity_matrix, plot_similarity_distribution, plot_separation,
    plot_sparsity, plot_network_size, plot_retrieval, plot_noise_curve,
    plot_model_performance)

def _predict(model, data):
    model.eval()
    values = torch.as_tensor(data, dtype=torch.float32)
    with torch.no_grad():
        return model(values).cpu().numpy()

def _test_pairs(dataset, test_indices):
    """Map global sample indexes for pairs into the test-only matrix."""
    lookup = {int(index): position for position, index in enumerate(test_indices)}
    groups = set(dataset.group_ids[test_indices].tolist())
    selected = [pair for pair in dataset.pair_indices
                if dataset.group_ids[int(pair[0])] in groups
                and int(pair[0]) in lookup and int(pair[1]) in lookup]
    return np.asarray([[lookup[int(a)], lookup[int(b)]] for a, b in selected],
                      dtype=np.int64).reshape(-1, 2)

def _unrelated_pairs(dataset, test_indices):
    """Pair one held-out prototype from each distinct group."""
    lookup = {int(index): position for position, index in enumerate(test_indices)}
    representatives = []
    for group in np.unique(dataset.group_ids[test_indices]):
        global_index = int(np.flatnonzero(dataset.group_ids == group)[0])
        if global_index in lookup:
            representatives.append(lookup[global_index])
    return np.asarray(list(combinations(representatives, 2)), dtype=np.int64).reshape(-1, 2)

def run_experiment(config: ExperimentConfig | None = None,
                   output_dir: str | Path = "outputs",
                   experiment_id: str | None = None) -> dict:
    """Train dense/sparse models and save measured CSV, JSON, checkpoints, and figures."""
    cfg = config or ExperimentConfig()
    validate_config(cfg)
    if len(cfg.similarity_flips) > 1:
        base_id = experiment_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:6]
        children = []
        for flip_count in cfg.similarity_flips:
            child_config = replace(cfg, flips_per_variant=flip_count,
                                   similarity_flips=(flip_count,))
            children.append(run_experiment(child_config, output_dir,
                                           f"{base_id}_flips{flip_count}"))
        comparison = pd.concat([child["comparison"] for child in children], ignore_index=True)
        memories = pd.concat([child["memory"] for child in children], ignore_index=True)
        comparison_records = [row for child in children for row in child["metadata"]["model_comparison"]]
        memory_records = [row for child in children for row in child["metadata"]["memory_retrieval"]]
        result_dir = Path(output_dir) / "results" / base_id
        result_dir.mkdir(parents=True, exist_ok=True)
        comparison.to_csv(result_dir / "model_comparison.csv", index=False)
        memories.to_csv(result_dir / "memory_retrieval.csv", index=False)
        metadata = {
            "experiment_id": base_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seed": cfg.seed,
            "config": asdict(cfg),
            "similarity_sweep": [
                {"flips_per_variant": flip, "experiment_id": child["experiment_id"],
                 "result_dir": child["result_dir"]}
                for flip, child in zip(cfg.similarity_flips, children)],
            "model_comparison": comparison_records,
            "memory_retrieval": memory_records,
            "scientific_note": "Synthetic computational outputs; not experimental neuroscience evidence.",
        }
        (result_dir / "experiment.json").write_text(
            json.dumps(metadata, indent=2, default=list, allow_nan=False), encoding="utf-8")
        graphs = sorted(path for child in children for path in child["graphs"])
        return {"experiment_id": base_id, "result_dir": str(result_dir),
                "comparison": comparison, "memory": memories, "metadata": metadata,
                "graphs": graphs}
    torch.set_num_threads(1)
    data = generate_synthetic_patterns(cfg.n_groups, cfg.n_features, 2,
                                       cfg.flips_per_variant, cfg.seed)
    splits = group_train_validation_test_split(data.group_ids, cfg.seed,
                                               cfg.train_fraction, cfg.validation_fraction)
    train_idx, val_idx, test_idx = splits["train"], splits["validation"], splits["test"]
    x_train, x_val, x_test = data.patterns[train_idx], data.patterns[val_idx], data.patterns[test_idx]
    related_pairs = _test_pairs(data, test_idx)
    unrelated_pairs = _unrelated_pairs(data, test_idx)
    if len(related_pairs) == 0:
        raise ValueError("Test split contains no related pairs")
    identifier = experiment_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:6]
    root = Path(output_dir)
    result_dir = root / "results" / identifier
    graph_dir = root / "graphs"
    checkpoint_dir = root / "checkpoints" / identifier
    for folder in (result_dir, graph_dir, checkpoint_dir):
        folder.mkdir(parents=True, exist_ok=True)
    train_cfg = TrainingConfig(cfg.epochs, cfg.batch_size, cfg.learning_rate,
                               cfg.loss, cfg.seed, "cpu")
    comparison_rows, memory_rows, training_records = [], [], []
    sparse_codes_for_plot = None
    retrieval_plot = None

    def record(name, codes, reconstructed, target_sparsity=None, hidden_dim=None):
        metrics = evaluate_representation(x_test, codes, related_pairs, reconstructed,
                                          target_sparsity, unrelated_pairs)
        comparison_rows.append({"similarity_flips": cfg.flips_per_variant, "model": name, "hidden_dim": hidden_dim, **metrics})
        return metrics

    record("Original input", x_test.copy(), x_test.copy())
    torch.manual_seed(cfg.seed + 1)
    dense = DenseAutoencoder(cfg.n_features, cfg.hidden_sizes[0])
    dense_history = train_autoencoder(dense, x_train, x_val, train_cfg,
                                      checkpoint_dir / "dense_autoencoder.pt")
    training_records.append({"model": "dense", "hidden_dim": cfg.hidden_sizes[0],
                             "history": dense_history})
    record(f"Dense AE ({cfg.hidden_sizes[0]})", encode_numpy(dense, x_test),
           _predict(dense, x_test), hidden_dim=cfg.hidden_sizes[0])

    for hidden in cfg.hidden_sizes:
        for sparsity in cfg.sparsity_levels:
            torch.manual_seed(cfg.seed + hidden + round(sparsity * 10000))
            sparse = SparseAutoencoder(cfg.n_features, hidden, sparsity)
            checkpoint = checkpoint_dir / f"sparse_h{hidden}_s{int(sparsity*100)}.pt"
            history = train_autoencoder(sparse, x_train, x_val, train_cfg, checkpoint)
            training_records.append({"model": "dg_sparse", "hidden_dim": hidden,
                                     "sparsity": sparsity, "history": history})
            codes = encode_numpy(sparse, x_test)
            record(f"DG Sparse ({hidden}, {sparsity:.0%})", codes,
                   _predict(sparse, x_test), sparsity, hidden)
            if sparse_codes_for_plot is None:
                sparse_codes_for_plot = codes

            # Store only each test group's prototype code; no training groups enter evaluation.
            prototype_positions = []
            for group in np.unique(data.group_ids[test_idx]):
                original_index = int(np.flatnonzero(data.group_ids == group)[0])
                if original_index in set(test_idx.tolist()):
                    prototype_positions.append(int(np.flatnonzero(test_idx == original_index)[0]))
            prototype_codes = codes[prototype_positions]
            plot_noise_example = None
            for requested_load in cfg.memory_loads:
                memory_count = min(requested_load, len(prototype_codes))
                if memory_count < 2:
                    continue
                continuous_memory = prototype_codes[:memory_count]
                thresholds, keep = fit_bipolar_thresholds(continuous_memory)
                memory_codes = to_bipolar(continuous_memory, thresholds, keep)
                network = HopfieldMemory()
                network.store(memory_codes)
                for noise_index, noise in enumerate(cfg.noise_levels):
                    cues = corrupt_bipolar(memory_codes, noise, cfg.seed + noise_index)
                    recalled = np.asarray([
                        network.retrieve(cue, cfg.retrieval_iterations,
                                         cfg.seed + row_index)[0]
                        for row_index, cue in enumerate(cues)])
                    nearest = nearest_neighbor_retrieve(cues, memory_codes)
                    memory_rows.append({
                        "hidden_dim": hidden,
                        "similarity_flips": cfg.flips_per_variant,
                        "target_sparsity": sparsity,
                        "memory_load": int(requested_load),
                        "memory_count": int(memory_count),
                        "noise_fraction": float(noise),
                        "representation_width": int(memory_codes.shape[1]),
                        "hopfield_bit_accuracy": float(np.mean(recalled == memory_codes)),
                        "hopfield_exact_rate": float(np.mean(np.all(recalled == memory_codes, axis=1))),
                        "hopfield_hamming_before": float(np.mean(np.count_nonzero(cues != memory_codes, axis=1))),
                        "hopfield_hamming_after": float(np.mean(np.count_nonzero(recalled != memory_codes, axis=1))),
                        "nearest_bit_accuracy": float(np.mean(nearest == memory_codes)),
                        "nearest_exact_rate": float(np.mean(np.all(nearest == memory_codes, axis=1))),
                    })
                    if abs(noise - 0.2) < 1e-8:
                        plot_noise_example = (memory_codes[0], cues[0], recalled[0])
            if retrieval_plot is None and plot_noise_example is not None:
                retrieval_plot = plot_noise_example

    comparison = pd.DataFrame(comparison_rows)
    memories = pd.DataFrame(memory_rows)
    comparison.to_csv(result_dir / "model_comparison.csv", index=False)
    memories.to_csv(result_dir / "memory_retrieval.csv", index=False)
    if sparse_codes_for_plot is not None:
        plot_activation_heatmap(sparse_codes_for_plot, graph_dir / f"{identifier}_activations.png")
        plot_similarity_matrix(sparse_codes_for_plot, graph_dir / f"{identifier}_sparse_similarity.png",
                               "DG sparse representation similarity")
        plot_similarity_distribution(x_test, sparse_codes_for_plot, related_pairs,
                                     graph_dir / f"{identifier}_similarity_distributions.png")
    plot_inputs(data.patterns[:12], graph_dir / f"{identifier}_input_patterns.png")
    plot_similarity_matrix(x_test, graph_dir / f"{identifier}_input_similarity.png",
                           "Input pattern similarity")
    plot_separation(comparison, graph_dir / f"{identifier}_separation.png")
    plot_sparsity(comparison, graph_dir / f"{identifier}_sparsity.png")
    plot_network_size(comparison, graph_dir / f"{identifier}_network_size.png")
    plot_model_performance(comparison, graph_dir / f"{identifier}_performance.png")
    if len(memories):
        plot_noise_curve(memories, graph_dir / f"{identifier}_noise_robustness.png")
    if retrieval_plot is not None:
        plot_retrieval(*retrieval_plot, graph_dir / f"{identifier}_memory_retrieval.png")

    try:
        import sklearn
        import scipy
        import streamlit
        versions = {"numpy": np.__version__, "pandas": pd.__version__,
                    "torch": torch.__version__, "scipy": scipy.__version__,
                    "scikit_learn": sklearn.__version__, "streamlit": streamlit.__version__}
    except ImportError:
        versions = {"numpy": np.__version__, "pandas": pd.__version__, "torch": torch.__version__}
    metadata = {
        "experiment_id": identifier,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": cfg.seed,
        "config": asdict(cfg),
        "software_versions": versions,
        "split_sizes": {name: int(len(indices)) for name, indices in splits.items()},
        "related_test_pairs": int(len(related_pairs)),
        "unrelated_test_pairs": int(len(unrelated_pairs)),
        "training_history": training_records,
        "model_comparison": comparison_rows,
        "memory_retrieval": memory_rows,
        "scientific_note": "Synthetic computational outputs; not experimental neuroscience evidence.",
    }
    (result_dir / "experiment.json").write_text(json.dumps(metadata, indent=2, default=list, allow_nan=False),
                                                encoding="utf-8")
    aggregate_path = root / "results" / "aggregate_results.csv"
    prior = pd.read_csv(aggregate_path) if aggregate_path.exists() else pd.DataFrame()
    tagged = comparison.assign(experiment_id=identifier, seed=cfg.seed)
    pd.concat([prior, tagged], ignore_index=True).to_csv(aggregate_path, index=False)
    memory_aggregate = root / "results" / "aggregate_memory_results.csv"
    prior_memory = pd.read_csv(memory_aggregate) if memory_aggregate.exists() else pd.DataFrame()
    tagged_memory = memories.assign(experiment_id=identifier, seed=cfg.seed)
    pd.concat([prior_memory, tagged_memory], ignore_index=True).to_csv(memory_aggregate, index=False)
    return {"experiment_id": identifier, "result_dir": str(result_dir),
            "comparison": comparison, "memory": memories, "metadata": metadata,
            "graphs": sorted(str(p) for p in graph_dir.glob(f"{identifier}_*.png"))}
