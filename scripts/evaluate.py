"""Summarize saved experiment comparison CSV files."""
from pathlib import Path
import argparse
import pandas as pd

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="outputs/results/aggregate_results.csv")
    args = parser.parse_args()
    path = Path(args.results)
    if not path.exists():
        raise SystemExit(f"No results file at {path}; run scripts/run_experiments.py first")
    frame = pd.read_csv(path)
    print(frame.groupby("model")[["separation_gain", "activation_ratio", "reconstruction_mse"]].mean().to_string())

if __name__ == "__main__":
    main()
