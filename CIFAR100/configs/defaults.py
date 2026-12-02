"""Default arguments for the CIFAR100 experiment."""

from pathlib import Path

BENCHMARK_DIR = Path(__file__).resolve().parents[1]

DEFAULTS = {
    "dataset": "cifar100",
    "data_root": BENCHMARK_DIR / "data",
    "output": BENCHMARK_DIR / "dump" / "metrics.json",
    "num_clients": 10,
    "num_tasks": 4,
    "classes_per_task": 20,
    "total_rounds": 400,
    "local_epochs": 1,
}
