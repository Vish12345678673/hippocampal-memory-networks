"""Interactive scientific dashboard for the hippocampal-inspired models."""
from __future__ import annotations
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hippocampal_memory.data.synthetic import generate_synthetic_patterns, group_train_validation_test_split
from hippocampal_memory.data.preprocessing import cosine_similarity, hamming_distance, corrupt_binary_patterns
from hippocampal_memory.data.mnist_loader import load_mnist, select_similar_image_pairs
from hippocampal_memory.models.autoencoder import DenseAutoencoder
from hippocampal_memory.models.dg_model import SparseAutoencoder
from hippocampal_memory.models.ca3_memory import (HopfieldMemory, corrupt_bipolar,
    fit_bipolar_thresholds, nearest_neighbor_retrieve, to_bipolar)
from hippocampal_memory.training.trainer import TrainingConfig, train_autoencoder, encode_numpy
from hippocampal_memory.evaluation.metrics import evaluate_representation
from hippocampal_memory.experiments.configurations import load_experiment_config
from hippocampal_memory.experiments.runner import run_experiment

PAGES = ["Research overview", "Dataset explorer", "Neural simulation",
         "Pattern separation", "Memory retrieval", "Experiment results", "About and references"]

@st.cache_data(show_spinner=False)
def _make_data(seed: int = 7, groups: int = 24, features: int = 64, flips: int = 4):
    return generate_synthetic_patterns(groups, features, 2, flips, seed)

@st.cache_data(show_spinner=False)
def _load_mnist_preview():
    return load_mnist(ROOT / "data" / "raw", train=True, download=False, limit=256, seed=7)

@st.cache_resource(show_spinner="Training compact CPU demo models...")
def _trained_bundle(hidden: int = 64, sparsity: float = 0.1, seed: int = 7):
    data = _make_data(seed, 24, 64, 4)
    split = group_train_validation_test_split(data.group_ids, seed)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    dense = DenseAutoencoder(64, hidden)
    sparse = SparseAutoencoder(64, hidden, sparsity)
    train_cfg = TrainingConfig(epochs=6, batch_size=16, learning_rate=0.01,
                               loss="bce", seed=seed, device="cpu")
    dense_history = train_autoencoder(dense, data.patterns[split["train"]],
                                      data.patterns[split["validation"]], train_cfg)
    sparse_history = train_autoencoder(sparse, data.patterns[split["train"]],
                                       data.patterns[split["validation"]], train_cfg)
    return data, split, dense, sparse, dense_history, sparse_history

def _codes(model, patterns):
    return encode_numpy(model, patterns)

def _show_pair(data, pair_index: int = 0):
    pair = data.pair_indices[pair_index]
    left, right = data.patterns[pair[0]], data.patterns[pair[1]]
    cols = st.columns(2)
    for col, pattern, label in zip(cols, (left, right), ("Prototype", "Related variant")):
        side = int(np.sqrt(len(pattern)))
        image = pattern.reshape(side, side) if side * side == len(pattern) else pattern[None, :]
        col.image(image, caption=label, clamp=True, width="stretch")
    st.metric("Hamming distance", int(hamming_distance(left, right)))
    st.metric("Input cosine similarity", f"{cosine_similarity(left, right):.3f}")

def _overview():
    st.title("Hippocampal-Inspired Memory Research")
    st.markdown("A reproducible computational study of sparse representations, pattern separation, and associative retrieval.")
    st.info("This is a simplified computational analogy. Results are generated from synthetic inputs and are not experimental neuroscience evidence.")
    st.subheader("Pipeline")
    st.code("Synthetic or MNIST input → preprocessing → dense / DG-inspired encoder → similarity analysis → Hopfield-style memory")
    c1, c2, c3 = st.columns(3)
    c1.metric("Primary dataset", "Synthetic binary")
    c2.metric("Sparse rule", "Top-k competition")
    c3.metric("Memory baseline", "Hebbian Hopfield")
    st.subheader("Research questions")
    st.markdown("- Does encoded similarity decrease for controlled related inputs?\n- How does sparsity trade off separation and reconstruction?\n- How does representation noise affect associative retrieval?")
    st.subheader("Architecture")
    st.write("The dense autoencoder is a baseline. The DG-inspired model applies ReLU and k-WTA before decoding. A simplified CA3-inspired Hopfield model stores bipolar versions of sparse codes and retrieves from corrupted cues.")
    st.caption("CPU defaults; MNIST is optional and never downloaded automatically.")

def _dataset_page():
    st.title("Dataset explorer")
    left, right = st.columns(2)
    groups = left.slider("Prototype groups", 8, 60, 24, 4)
    features = right.select_slider("Pattern features", options=[16, 32, 64, 100, 256], value=64)
    max_flips = max(1, features // 4)
    flips = st.slider("Flipped bits per variant", 0, max_flips, min(4, max_flips))
    seed = st.number_input("Random seed", min_value=0, max_value=100000, value=7)
    if st.button("Generate synthetic patterns"):
        st.session_state["explorer_data"] = generate_synthetic_patterns(groups, features, 2, flips, int(seed))
    data = st.session_state.get("explorer_data")
    if data is None:
        data = _make_data(int(seed), groups, features, flips)
    st.write(f"{len(data.patterns)} patterns, {len(np.unique(data.group_ids))} prototype groups, {len(data.pair_indices)} controlled related pairs.")
    pair = st.number_input("Related pair index", min_value=0, max_value=max(0, len(data.pair_indices)-1), value=0)
    _show_pair(data, int(pair))
    noise = st.slider("Corruption fraction", 0.0, 1.0, 0.1, 0.05)
    clean = data.patterns[data.pair_indices[int(pair), 0]]
    noisy = corrupt_binary_patterns(clean, noise, int(seed) + 1)
    st.write(f"Noisy input Hamming distance: {int(hamming_distance(clean, noisy))}; cosine: {cosine_similarity(clean, noisy):.3f}")
    if st.button("Load cached MNIST (no download)"):
        try:
            images, labels = _load_mnist_preview()
            pairs, similarities = select_similar_image_pairs(images, labels, n_pairs=20)
            st.session_state["mnist_preview"] = (images, labels, pairs, similarities)
        except Exception as exc:
            st.warning(f"MNIST is not cached or no cross-label pair was found: {exc}")
    preview = st.session_state.get("mnist_preview")
    if preview is not None:
        images, labels, pairs, similarities = preview
        st.success(f"Loaded {len(images)} cached normalized images with {len(np.unique(labels))} labels.")
        selected_pair = st.slider("Similar MNIST pair", 0, len(pairs)-1, 0, key="mnist_pair")
        first, second = pairs[selected_pair]
        cols = st.columns(2)
        cols[0].image(images[first].reshape(28, 28), caption=f"Label {labels[first]}", width="stretch")
        cols[1].image(images[second].reshape(28, 28), caption=f"Label {labels[second]}", width="stretch")
        st.metric("Cross-label cosine similarity", f"{similarities[selected_pair]:.3f}")

def _simulation_page():
    st.title("Neural network simulation")
    model_choice = st.radio("Model", ["Dense baseline", "DG-inspired sparse"], horizontal=True)
    hidden = st.select_slider("Hidden neurons", options=[32, 64, 96, 128], value=64)
    sparsity = st.select_slider("Target sparsity", options=[0.02, 0.05, 0.10, 0.20, 0.40], value=0.10)
    if st.button("Train demo models and run inference", type="primary"):
        st.session_state["simulation_ready"] = True
    if not st.session_state.get("simulation_ready"):
        st.caption("Training is cached by model settings and starts when requested.")
        return
    data, split, dense, sparse, dense_history, sparse_history = _trained_bundle(hidden, sparsity, 7)
    model = dense if model_choice == "Dense baseline" else sparse
    test = data.patterns[split["test"]]
    pair_index = st.slider("Test pattern", 0, len(test)-1, 0)
    code = _codes(model, test[pair_index:pair_index+1])[0]
    st.metric("Representation dimensions", len(code))
    st.metric("Active activation ratio", f"{float(np.mean(code > 0)):.3f}")
    st.line_chart(pd.DataFrame({"activation": code}))
    st.write("Reconstruction MSE on the demo test split",
             f"{float(np.mean((model(torch.as_tensor(test)).detach().numpy() - test) ** 2)):.4f}")
    losses = dense_history if model_choice == "Dense baseline" else sparse_history
    st.line_chart(pd.DataFrame({"train": losses["train_loss"], "validation": losses["validation_loss"]}))

def _separation_page():
    st.title("Pattern separation")
    hidden = st.select_slider("Representation width", options=[32, 64, 96, 128], value=64, key="sep_hidden")
    sparsity = st.select_slider("Sparse target k/width", options=[0.02, 0.05, 0.10, 0.20], value=0.10, key="sep_sparsity")
    if st.button("Calculate held-out separation", type="primary"):
        st.session_state["separation_ready"] = True
    if not st.session_state.get("separation_ready"):
        st.caption("The result uses related pairs from prototype groups reserved for testing.")
        return
    data, split, dense, sparse, _, _ = _trained_bundle(hidden, sparsity, 7)
    x = data.patterns[split["test"]]
    lookup = {int(index): pos for pos, index in enumerate(split["test"])}
    groups = set(data.group_ids[split["test"]].tolist())
    pairs = [[lookup[int(a)], lookup[int(b)]] for a, b in data.pair_indices
             if data.group_ids[int(a)] in groups and int(a) in lookup and int(b) in lookup]
    pairs = np.asarray(pairs, dtype=np.int64)
    dense_codes, sparse_codes = _codes(dense, x), _codes(sparse, x)
    dense_recon = dense(torch.as_tensor(x)).detach().numpy()
    sparse_recon = sparse(torch.as_tensor(x)).detach().numpy()
    rows = [
        {"Model": "Input", **evaluate_representation(x, x, pairs, x)},
        {"Model": "Dense AE", **evaluate_representation(x, dense_codes, pairs, dense_recon)},
        {"Model": "DG sparse", **evaluate_representation(x, sparse_codes, pairs, sparse_recon, sparsity)},
    ]
    frame = pd.DataFrame(rows)
    st.dataframe(frame, hide_index=True, width="stretch")
    st.bar_chart(frame.set_index("Model")[["mean_input_cosine_similarity", "mean_encoded_cosine_similarity", "separation_gain"]])
    st.caption("Separation gain = mean input cosine minus mean encoded cosine. Positive values indicate lower encoded similarity for these pairs.")

def _memory_page():
    st.title("Memory storage and retrieval")
    noise = st.slider("Representation corruption", 0.0, 0.6, 0.2, 0.05)
    count = st.slider("Patterns to store", 2, 8, 6)
    if st.button("Store sparse codes and retrieve", type="primary"):
        st.session_state["memory_ready"] = True
    if not st.session_state.get("memory_ready"):
        st.caption("Stores DG-inspired test representations after per-feature thresholding.")
        return
    data, split, _, sparse, _, _ = _trained_bundle(64, 0.1, 7)
    groups = np.unique(data.group_ids[split["test"]])[:count]
    originals = [int(np.flatnonzero(data.group_ids == group)[0]) for group in groups]
    positions = [int(np.flatnonzero(split["test"] == idx)[0]) for idx in originals]
    codes = _codes(sparse, data.patterns[split["test"]])[positions]
    if len(codes) < 2:
        st.error("At least two held-out groups are required for memory storage.")
        return
    thresholds, keep = fit_bipolar_thresholds(codes)
    memories = to_bipolar(codes, thresholds, keep)
    network = HopfieldMemory()
    network.store(memories)
    cues = corrupt_bipolar(memories, noise, 19)
    retrieved = np.asarray([network.retrieve(cue, 20, i)[0] for i, cue in enumerate(cues)])
    nearest = nearest_neighbor_retrieve(cues, memories)
    frame = pd.DataFrame([
        {"Method": "Hopfield", "Bitwise accuracy": float(np.mean(retrieved == memories)),
         "Exact retrieval": float(np.mean(np.all(retrieved == memories, axis=1)))},
        {"Method": "Nearest neighbor", "Bitwise accuracy": float(np.mean(nearest == memories)),
         "Exact retrieval": float(np.mean(np.all(nearest == memories, axis=1)))},
    ])
    st.dataframe(frame, hide_index=True, width="stretch")
    st.write(f"Representation width after dropping constant bits: {memories.shape[1]}")
    cols = st.columns(3)
    for col, values, label in zip(cols, (memories[0], cues[0], retrieved[0]), ("Stored", "Corrupted", "Retrieved")):
        col.image(values[None, :], caption=label, clamp=True, width="stretch")
    st.write(f"Mean Hamming distance before: {np.mean(np.count_nonzero(memories != cues, axis=1)):.2f}; after Hopfield updates: {np.mean(np.count_nonzero(memories != retrieved, axis=1)):.2f}")

def _results_page():
    st.title("Experiment results")
    results_root = ROOT / "outputs" / "results"
    aggregate_path = results_root / "aggregate_results.csv"
    aggregate_memory_path = results_root / "aggregate_memory_results.csv"
    if st.button("Run configured experiment", type="primary"):
        cfg = load_experiment_config(ROOT / "configs" / "default.yaml")
        with st.spinner("Training CPU models and generating measured outputs..."):
            result = run_experiment(cfg, ROOT / "outputs")
        st.success(f"Completed experiment {result['experiment_id']}")

    latest_dir = None
    latest_timestamp = ""
    for metadata_path in results_root.glob("*/experiment.json"):
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if metadata.get("similarity_sweep") and (metadata_path.parent / "model_comparison.csv").exists():
            timestamp = str(metadata.get("timestamp_utc", ""))
            if timestamp >= latest_timestamp:
                latest_timestamp, latest_dir = timestamp, metadata_path.parent

    if latest_dir is not None:
        frame = pd.read_csv(latest_dir / "model_comparison.csv")
        memory_path = latest_dir / "memory_retrieval.csv"
        memories = pd.read_csv(memory_path) if memory_path.exists() else pd.DataFrame()
        st.caption(f"Showing the latest complete measured sweep: {latest_dir.name}")
        st.dataframe(frame, width="stretch")
        st.download_button("Download comparison CSV", frame.to_csv(index=False).encode("utf-8"),
                           file_name=f"{latest_dir.name}_model_comparison.csv", mime="text/csv")
        if "similarity_flips" in frame and "separation_gain" in frame:
            separation = frame.pivot(index="similarity_flips", columns="model", values="separation_gain")
            st.subheader("Separation gain by input similarity")
            st.line_chart(separation)
        if len(memories):
            st.subheader("Memory retrieval across corruption and load")
            memory_curve = memories.pivot_table(index="noise_fraction",
                columns=["similarity_flips", "memory_load"],
                values="hopfield_bit_accuracy", aggfunc="mean")
            memory_curve.columns = [
                f"flips {flip}, load {load}" for flip, load in memory_curve.columns]
            st.line_chart(memory_curve)
            st.dataframe(memories, width="stretch")
            st.download_button("Download memory retrieval CSV",
                memories.to_csv(index=False).encode("utf-8"),
                file_name=f"{latest_dir.name}_memory_retrieval.csv", mime="text/csv")
        if aggregate_path.exists():
            with st.expander("Experiment history across saved runs"):
                history = pd.read_csv(aggregate_path)
                st.dataframe(history, width="stretch")
                st.download_button("Download experiment history CSV",
                    history.to_csv(index=False).encode("utf-8"),
                    file_name="aggregate_results.csv", mime="text/csv")
    elif aggregate_path.exists():
        history = pd.read_csv(aggregate_path)
        st.dataframe(history, width="stretch")
        st.download_button("Download aggregate CSV", history.to_csv(index=False).encode("utf-8"),
                           file_name="aggregate_results.csv", mime="text/csv")
    else:
        st.info("No saved experiment table yet. Run the configured experiment to create actual CSV, JSON, model, and graph outputs.")

    if latest_dir is not None:
        graphs = sorted((ROOT / "outputs" / "graphs").glob(f"{latest_dir.name}*.png"))
    else:
        graphs = []
    if graphs:
        st.subheader("Figures from the displayed sweep")
        for path in graphs:
            st.image(str(path), caption=path.name, width="stretch")

def _about_page():
    st.title("About and references")
    st.write("This project is a computational study for CSE learners. Its simplified models provide testable software analogies rather than a full hippocampal simulation.")
    st.subheader("Method")
    st.write("Group-safe synthetic data splits; dense and sparse autoencoder training; related-pair similarity and reconstruction metrics; thresholded bipolar memory codes; Hopfield and nearest-neighbor retrieval.")
    st.subheader("Scientific limitations")
    st.write("The synthetic vectors and simplified networks do not model full biological anatomy or dynamics. Do not interpret simulated metrics as experimental neuroscience findings.")
    st.subheader("References")
    ref_path = ROOT / "docs" / "REFERENCES.md"
    st.markdown(ref_path.read_text(encoding="utf-8") if ref_path.exists() else "Reference list is unavailable.")

def main():
    st.set_page_config(page_title="Hippocampal Memory Research", page_icon="H", layout="wide")
    st.markdown("""<style>
    .block-container {padding-top: 1.6rem; max-width: 1250px;}
    [data-testid="stMetric"] {background: #f4f7fa; border: 1px solid #dfe7ee; padding: .8rem; border-radius: .7rem;}
    </style>""", unsafe_allow_html=True)
    st.sidebar.title("Research console")
    page = st.sidebar.radio("Research pages", PAGES, key="page")
    if page == PAGES[0]:
        _overview()
    elif page == PAGES[1]:
        _dataset_page()
    elif page == PAGES[2]:
        _simulation_page()
    elif page == PAGES[3]:
        _separation_page()
    elif page == PAGES[4]:
        _memory_page()
    elif page == PAGES[5]:
        _results_page()
    else:
        _about_page()

if __name__ == "__main__":
    main()
