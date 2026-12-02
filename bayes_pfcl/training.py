"""Run or export a Bayes-pFCL job through NVIDIA FLARE."""
import argparse
import json
import math
import random
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .data import benchmark_dimensions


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
    """Run an in-memory FederatedData experiment using independent FLARE sites."""
    from .flare_job import simulate, stage_partitions

    config.validate(data.num_tasks)
    with tempfile.TemporaryDirectory(prefix="bayes-pfcl-inputs-") as directory:
        root = Path(directory)
        stage_partitions(data, root)
        return simulate(
            dataset="custom", sites=[f"site-{i + 1}" for i in range(data.num_clients)],
            num_tasks=data.num_tasks, classes_per_task=data.classes_per_task, config=config,
            data_root=root, shard_dir=root / "{client_index}", device=device, alpha=1.0,
            output=root / "metrics.json", checkpoint=checkpoint, workspace=root / "runs",
            progress=progress,
        )


def main(argv=None, *, defaults=None):
    defaults = dict(defaults or {})
    local_data_root = defaults.pop("data_root", Path("data"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="synthetic")
    parser.add_argument("--data-root", type=Path, help="Public benchmark source on each site")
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
    parser.add_argument("--export-job", type=Path,
                        help="Export a deployable NVFlare job under this directory")
    parser.add_argument("--workspace", type=Path,
                        help="Parent directory for simulator runs (default: next to metrics)")
    parser.add_argument("--sites", help="Comma-separated FLARE identities in client-index order")
    parser.add_argument("--shard-dir", help="Per-site data directory, optionally containing {client_index}")
    parser.add_argument("--task-timeout", type=int, default=1800,
                        help="Maximum seconds for an individual FLARE task")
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
    from .flare_job import build_job, simulate

    try:
        n, k, c = benchmark_dimensions(args.dataset)
    except ValueError:
        if not args.shard_dir or None in (args.num_clients, args.num_tasks, args.classes_per_task):
            parser.error("Custom datasets require --shard-dir, --num-clients, --num-tasks and --classes-per-task")
        n, k, c = args.num_clients, args.num_tasks, args.classes_per_task
    n = args.num_clients if args.num_clients is not None else n
    k = args.num_tasks if args.num_tasks is not None else k
    c = args.classes_per_task if args.classes_per_task is not None else c
    if min(n, k, c) < 1 or not math.isfinite(args.alpha) or args.alpha <= 0:
        parser.error("Client, task and class counts and alpha must be positive")
    sites = [s.strip() for s in args.sites.split(",")] if args.sites else [f"site-{i + 1}" for i in range(n)]
    if len(sites) != n:
        parser.error("--sites must list one FLARE identity per client")
    shard = args.shard_dir
    if shard is not None and args.export_job is None:
        shard = str(Path(shard).expanduser().resolve())
    data_root = args.data_root
    if args.export_job is None:
        data_root = Path(data_root or local_data_root).expanduser().resolve()
    elif data_root is None:
        data_root = Path("data")
    settings = dict(
        dataset=args.dataset, sites=sites, num_tasks=k, classes_per_task=c, alpha=args.alpha,
        config=config, data_root=data_root,
        device=args.device, shard_dir=shard, download=args.download, timeout=args.task_timeout,
    )
    if args.export_job is not None:
        job = build_job(**settings, checkpoint="models.pt" if args.checkpoint is not None else None)
        job.export_job(str(args.export_job.resolve()))
        exported = args.export_job.resolve() / job.name
        print(exported)
        return exported
    output = Path(args.output)
    result = simulate(**settings, output=output, checkpoint=args.checkpoint,
                      workspace=args.workspace or output.parent / "nvflare")
    print(json.dumps({k: result[k] for k in ("accuracy_percent", "forgetting_percentage_points")}))
    return result


if __name__ == "__main__":
    main()
