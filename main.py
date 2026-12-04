"""Convenience entry point for the default experiment."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from hippocampal_memory.experiments.configurations import load_experiment_config
from hippocampal_memory.experiments.runner import run_experiment

if __name__ == "__main__":
    cfg = load_experiment_config(ROOT / "configs" / "default.yaml")
    result = run_experiment(cfg, ROOT / "outputs")
    print(result["comparison"].to_string(index=False))
