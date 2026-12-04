"""Run the configured reproducible CPU experiment."""
from pathlib import Path
import argparse
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hippocampal_memory.experiments.configurations import load_experiment_config
from hippocampal_memory.experiments.runner import run_experiment

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--output-dir", default=str(ROOT / "outputs"))
    args = parser.parse_args()
    result = run_experiment(load_experiment_config(args.config), args.output_dir)
    print("Experiment:", result["experiment_id"])
    print(result["comparison"].to_string(index=False))
    print("Memory retrieval:")
    print(result["memory"].groupby(["similarity_flips", "memory_load", "noise_fraction"])[["hopfield_bit_accuracy", "hopfield_exact_rate", "nearest_bit_accuracy"]].mean().to_string())
    print("Graphs:")
    print("\n".join(result["graphs"]))
    print("Results:", result["result_dir"])

if __name__ == "__main__":
    main()
