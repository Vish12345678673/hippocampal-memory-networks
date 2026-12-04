from pathlib import Path
import json
from hippocampal_memory.experiments.configurations import ExperimentConfig, load_experiment_config
from hippocampal_memory.experiments.runner import run_experiment

def test_config_yaml_loads_and_experiment_saves_real_artifacts(tmp_path: Path):
    project = Path(__file__).resolve().parents[1]
    cfg = load_experiment_config(project / "configs" / "default.yaml")
    assert cfg.seed == 7 and cfg.hidden_sizes and cfg.memory_loads and cfg.similarity_flips
    small = ExperimentConfig(seed=5, n_groups=20, n_features=16, flips_per_variant=2,
        similarity_flips=(2, 4), epochs=2, batch_size=8, learning_rate=.02,
        hidden_sizes=(12,), sparsity_levels=(.25,), noise_levels=(0., .25),
        memory_loads=(2, 3), retrieval_iterations=8)
    result = run_experiment(small, tmp_path, "test_run")
    result_dir = Path(result["result_dir"])
    assert (result_dir / "model_comparison.csv").exists()
    assert (result_dir / "memory_retrieval.csv").exists()
    json_text = (result_dir / "experiment.json").read_text(encoding="utf-8")
    assert "NaN" not in json_text and "Infinity" not in json_text
    data = json.loads(json_text)
    assert data["seed"] == 5 and len(data["similarity_sweep"]) == 2
    assert result["comparison"]["similarity_flips"].nunique() == 2
    assert result["comparison"]["unrelated_pair_count"].min() > 0
    assert result["memory"]["noise_fraction"].nunique() == 2
    assert result["memory"]["memory_count"].nunique() == 2
    assert len(result["graphs"]) >= 14
    assert all(Path(path).is_file() for path in result["graphs"])
