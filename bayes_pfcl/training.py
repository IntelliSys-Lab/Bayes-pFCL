"""Federated continual training with task-level or round-level Laplace updates."""
import argparse
import copy
import json
import math
import random
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from .data import load_federated_data
from .client import refresh_curvature, train_local
from .evaluation import accuracy, final_metrics
from .models import build_model
from .posterior import StarPosterior, TaskPosterior
from .server import aggregate_models, round_allocation


@dataclass(frozen=True)
class TrainingConfig:
    variant: str = "dynamic"
    model: str = "auto"
    total_rounds: int = 4
    local_epochs: int = 1
    batch_size: int = 32
    learning_rate: float = 0.02
    lambda_intra: float = 1.0
    lambda_inter: float = 1.0
    prior_precision: float = 1.0
    coupling_precision: float = 0.1
    fisher_samples: int = 2
    refresh_samples: int = 8
    aggregation: str = "samples"
    seed: int = 0

    def validate(self, tasks):
        if self.variant not in {"static", "dynamic"}:
            raise ValueError("variant must be static or dynamic")
        if self.aggregation not in {"samples", "uniform"}:
            raise ValueError("aggregation must be samples or uniform")
        if self.total_rounds < tasks or tasks < 1:
            raise ValueError("All tasks require at least one communication round")
        if min(self.batch_size, self.local_epochs, self.fisher_samples, self.refresh_samples) < 1:
            raise ValueError("Batch, epoch, and Fisher sample counts must be positive")
        for value in (self.learning_rate, self.prior_precision):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("learning_rate and prior_precision must be finite and positive")
        for value in (self.lambda_intra, self.lambda_inter, self.coupling_precision):
            if not math.isfinite(value) or value < 0:
                raise ValueError("Regularization weights and coupling_precision must be finite and nonnegative")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


@contextmanager
def atomic_output(destination):
    """Write alongside the destination, then replace it after successful serialization."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
        path = Path(temporary.name)
    try:
        yield path
        path.replace(destination)
    finally:
        path.unlink(missing_ok=True)


def cpu_state(model):
    return {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}


def train_federated(data, config, device="cpu", *, progress=False, checkpoint=None):
    """Train all clients in sequence with a frozen server snapshot during each round."""
    device = torch.device(device)
    config.validate(data.num_tasks)
    if data.num_clients < 1:
        raise ValueError("Expected at least one client")
    seed_everything(config.seed)
    global_model = build_model(data.input_shape, data.num_classes, name=config.model).to(device)
    clients = [copy.deepcopy(global_model) for _ in range(data.num_clients)]
    generators = [torch.Generator().manual_seed(config.seed + i + 1) for i in range(data.num_clients)]
    enabled = bool(config.lambda_intra or config.lambda_inter)
    posterior = None
    if enabled:
        posterior = StarPosterior.initialize(global_model, clients, prior_precision=config.prior_precision,
                                             coupling_precision=config.coupling_precision)
    history = [[] for _ in clients]
    schedule = round_allocation(config.total_rounds, data.num_tasks)
    for k, rounds in enumerate(schedule):
        if progress:
            print(f"Task {k + 1}/{data.num_tasks}: starting {rounds} communication rounds",
                  file=sys.stderr, flush=True)
        datasets = [data.train[i][k] for i in range(data.num_clients)]
        sizes = [len(dataset) for dataset in datasets]
        if min(sizes) < 1:
            raise ValueError(f"At least one client has zero training samples in task {k}")
        if config.aggregation == "samples":
            total_samples = sum(sizes)
            weights = [size / total_samples for size in sizes]
        else:
            weights = [1 / len(sizes)] * len(sizes)
        task_state = TaskPosterior(posterior) if enabled else None
        # Use fixed examples throughout each task so refreshes replace the same evidence.
        refresh_indices = []
        if enabled:
            for i, size in enumerate(sizes):
                subset_rng = torch.Generator().manual_seed(config.seed + k * data.num_clients + i + 1)
                refresh_indices.append(torch.randperm(size, generator=subset_rng)[:config.refresh_samples].tolist())
        for round_idx in range(rounds):
            for i, client in enumerate(clients):
                train_local(client, global_model, task_state, i, datasets[i], config, generators[i], device)
            aggregate_models(global_model, clients, weights)
            if enabled and (config.variant == "dynamic" or round_idx + 1 == rounds):
                contributions = [
                    refresh_curvature(global_model, client, datasets[i], config, refresh_indices[i], device)
                    for i, client in enumerate(clients)
                ]
                task_state.refresh(contributions)
                del contributions
            completed = round_idx + 1
            if progress and (completed == rounds or completed % max(1, (rounds + 3) // 4) == 0):
                print(f"Task {k + 1}/{data.num_tasks}: round {completed}/{rounds} complete",
                      file=sys.stderr, flush=True)
        if enabled:
            posterior = task_state.finish(global_model, clients)
        for i, client in enumerate(clients):
            history[i].append([
                accuracy(client, data.test[i][seen], config.batch_size, device) for seen in range(k + 1)
            ])
    if checkpoint is not None:
        with atomic_output(checkpoint) as temporary:
            torch.save({
                "global_model": cpu_state(global_model),
                "personalized_models": [cpu_state(client) for client in clients],
                "model": config.model,
                "input_shape": tuple(data.input_shape),
                "num_classes": data.num_classes,
                "config": asdict(config),
                "training_device": str(device),
            }, temporary)
    return {
        "config": asdict(config),
        "device": str(device),
        "num_clients": data.num_clients,
        "num_tasks": data.num_tasks,
        "num_classes": data.num_classes,
        "rounds_by_task": schedule,
        "accuracy_history_percent": history,
        **final_metrics(history),
    }


def main(argv=None, *, defaults=None):
    defaults = dict(defaults or {})
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="synthetic")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--download", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--num-clients", type=int)
    parser.add_argument("--num-tasks", type=int)
    parser.add_argument("--classes-per-task", type=int)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--variant", choices=("static", "dynamic"), default="dynamic")
    parser.add_argument("--model", choices=("auto", "mlp", "cnn", "resnet18"), default="auto")
    parser.add_argument("--total-rounds", type=int, help="Total across all tasks, divided as evenly as possible")
    parser.add_argument("--local-epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--lambda-intra", type=float, default=1.0, help="Weight on the full Gaussian KL")
    parser.add_argument("--lambda-inter", type=float, default=1.0, help="Weight on the full conditional Gaussian MI")
    parser.add_argument("--prior-precision", type=float, default=1.0)
    parser.add_argument("--coupling-precision", type=float, default=0.1)
    parser.add_argument("--fisher-samples", type=int, default=2,
                        help="Maximum examples per candidate Fisher or per refresh microbatch")
    parser.add_argument("--refresh-samples", type=int, default=8,
                        help="Maximum examples per client/task for synchronized Fisher refreshes")
    parser.add_argument("--aggregation", choices=("uniform", "samples"), default="samples")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu", help="PyTorch device, e.g. cpu, cuda:0, mps")
    parser.add_argument("--output", type=Path, default=Path("dump/metrics.json"))
    parser.add_argument("--checkpoint", type=Path, help="Optional final global and personalized state dictionaries")
    parser.set_defaults(**defaults)
    args = parser.parse_args(argv)
    if "dataset" in defaults and args.dataset != defaults["dataset"]:
        parser.error(f"This benchmark runs {defaults['dataset']}. Use python -m bayes_pfcl.training for another dataset.")
    if args.checkpoint is not None and Path(args.output).resolve() == Path(args.checkpoint).resolve():
        parser.error("--checkpoint and --output must reference different files")
    name = "".join(char for char in args.dataset.lower() if char.isalnum())
    tiny = name in {"tinyimagenet", "tinyimagenet200"}
    synthetic = name == "synthetic"
    for option, value in {
        "total_rounds": 4 if synthetic else 100 if tiny else 400,
        "local_epochs": 2 if tiny else 1,
        "batch_size": 32 if synthetic else 64,
        "learning_rate": 0.02 if synthetic else 1e-4,
    }.items():
        if getattr(args, option) is None:
            setattr(args, option, value)
    config = TrainingConfig(**{field: getattr(args, field) for field in TrainingConfig.__dataclass_fields__})
    data = load_federated_data(
        args.dataset, root=args.data_root, seed=args.seed, num_clients=args.num_clients,
        num_tasks=args.num_tasks, classes_per_task=args.classes_per_task, alpha=args.alpha,
        download=args.download,
    )
    result = train_federated(data, config, args.device, progress=True, checkpoint=args.checkpoint)
    result["dataset"] = args.dataset
    result["alpha"] = args.alpha
    result["task_classes"] = [
        [list(map(int, classes)) for classes in tasks] for tasks in data.task_classes
    ]
    output = Path(args.output)
    contents = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with atomic_output(output) as temporary:
        temporary.write_text(contents, encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("accuracy_percent", "forgetting_percentage_points")}))
    return result


if __name__ == "__main__":
    main()
