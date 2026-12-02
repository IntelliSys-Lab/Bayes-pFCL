"""Default arguments for the EMNIST experiment."""

from pathlib import Path

BENCHMARK_DIR = Path(__file__).resolve().parents[1]

DEFAULTS = {
    "dataset": "emnist",
    "data_root": BENCHMARK_DIR / "data",
    "output": BENCHMARK_DIR / "dump" / "metrics.json",
    "num_clients": 8,
    "num_tasks": 6,
    "classes_per_task": 4,
    "total_rounds": 400,
    "local_epochs": 1,
}
