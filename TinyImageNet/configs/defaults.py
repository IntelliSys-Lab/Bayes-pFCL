"""Default arguments for the TinyImageNet experiment."""

from pathlib import Path

BENCHMARK_DIR = Path(__file__).resolve().parents[1]

DEFAULTS = {
    "dataset": "tinyimagenet",
    "data_root": BENCHMARK_DIR / "data",
    "output": BENCHMARK_DIR / "dump" / "metrics.json",
    "num_clients": 10,
    "num_tasks": 6,
    "classes_per_task": 30,
    "total_rounds": 100,
    "local_epochs": 2,
}
