"""Default arguments for the Toy experiment."""

from pathlib import Path

BENCHMARK_DIR = Path(__file__).resolve().parents[1]

DEFAULTS = {
    "dataset": "synthetic",
    "data_root": BENCHMARK_DIR / "data",
    "output": BENCHMARK_DIR / "dump" / "metrics.json",
    "num_clients": 3,
    "num_tasks": 2,
    "classes_per_task": 2,
    "total_rounds": 4,
    "local_epochs": 1,
    "batch_size": 16,
    "learning_rate": 0.02,
    "model": "mlp",
    "device": "cpu",
}
