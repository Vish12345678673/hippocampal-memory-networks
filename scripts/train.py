"""Train a baseline or sparse autoencoder on synthetic patterns."""
from pathlib import Path
import argparse
import sys
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hippocampal_memory.data.synthetic import generate_synthetic_patterns, group_train_validation_test_split
from hippocampal_memory.models.autoencoder import DenseAutoencoder
from hippocampal_memory.models.dg_model import SparseAutoencoder
from hippocampal_memory.training.trainer import TrainingConfig, train_autoencoder

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["dense", "sparse"], default="sparse")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--sparsity", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", default=str(ROOT / "outputs" / "checkpoints" / "trained_model.pt"))
    args = parser.parse_args()
    data = generate_synthetic_patterns(seed=args.seed)
    split = group_train_validation_test_split(data.group_ids, args.seed)
    torch.manual_seed(args.seed)
    model = DenseAutoencoder(data.patterns.shape[1], args.hidden) if args.model == "dense" else SparseAutoencoder(data.patterns.shape[1], args.hidden, args.sparsity)
    history = train_autoencoder(model, data.patterns[split["train"]], data.patterns[split["validation"]],
                                TrainingConfig(epochs=args.epochs, seed=args.seed))
    from hippocampal_memory.training.checkpoint import save_checkpoint
    save_checkpoint(model, args.output, {"history": history, "model": args.model})
    print("Final training loss:", history["train_loss"][-1])
    print("Checkpoint:", args.output)

if __name__ == "__main__":
    main()
