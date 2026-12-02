"""Build a deployable NVIDIA FLARE job and run it in the local FL Simulator."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from nvflare import FedJob

from .flare_controller import BayesPFCLController
from .flare_executor import BayesPFCLExecutor
from .training import atomic_output


def build_job(*, dataset, sites, num_tasks, classes_per_task, alpha, config,
              data_root, device, download=False, shard_dir=None,
              output="metrics.json", checkpoint=None, timeout=1800):
    """Create the same component graph for simulation and provisioned sites."""
    config.validate(num_tasks)
    if not sites or len(set(sites)) != len(sites) or any(not s or s == "server" for s in sites):
        raise ValueError("Provide unique, nonempty client site names distinct from 'server'")
    if timeout < 1:
        raise ValueError("The FLARE task timeout must be positive")
    job = FedJob(name="bayes_pfcl_" + config.variant, min_clients=len(sites),
                 mandatory_clients=list(sites), fail_fast=True)
    controller = BayesPFCLController(
        sites=list(sites), dataset=dataset, num_tasks=num_tasks, classes_per_task=classes_per_task,
        alpha=alpha, config=asdict(config), output=str(output),
        checkpoint=str(checkpoint) if checkpoint is not None else None, timeout=timeout,
    )
    executor = BayesPFCLExecutor(data_root=str(data_root), device=str(device), download=download,
                                 shard_dir=str(shard_dir) if shard_dir is not None else None)
    # Ship the actual Python package in app/custom. Each deployment carries code
    # only; samples, checkpoints, and local caches never enter the exported job.
    job.set_app_packages(["bayes_pfcl"])
    job.to_server(controller)
    job.to_clients(executor, tasks=["*"])
    for module in sorted(Path(__file__).parent.glob("*.py")):
        job.add_file_to_server(str(module), dest_dir="bayes_pfcl")
        job.add_file_to_clients(str(module), dest_dir="bayes_pfcl")
    return job


def simulate(*, output, checkpoint, workspace, progress=True, **settings):
    """Run one fresh FLARE job and publish artifacts only after it completes."""
    parent = Path(workspace).expanduser().resolve()
    parent.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="run-", dir=parent))
    metrics = run / "metrics.json"
    models = run / "models.pt" if checkpoint is not None else None
    job = build_job(**settings, output=metrics, checkpoint=models)
    job.export_job(str(run / "jobs"))
    sites = settings["sites"]
    command = [
        sys.executable, "-m", "nvflare.private.fed.app.simulator.simulator",
        str(run / "jobs" / job.name), "-w", str(run / "simulator"),
        "-c", ",".join(sites), "-t", str(len(sites)), "-l", "concise",
    ]
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    if progress:
        print(f"NVFlare simulator workspace: {run}", file=sys.stderr, flush=True)
    log_path = run / "simulator.log"
    with log_path.open("w") as log:
        proc = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env)
    if proc.returncode or not metrics.is_file() or (models is not None and not models.is_file()):
        with log_path.open(encoding="utf-8", errors="replace") as log:
            errors = [line.strip() for line in log if "ERROR" in line or "CRITICAL" in line]
        detail = errors[-1] if errors else "The server did not return the requested artifacts."
        raise RuntimeError(f"NVFlare run did not complete (exit {proc.returncode}). {detail} See {log_path}")
    result = json.loads(metrics.read_text(encoding="utf-8"))
    if checkpoint is not None:
        with atomic_output(checkpoint) as path:
            shutil.copyfile(models, path)
    with atomic_output(output) as path:
        shutil.copyfile(metrics, path)
    return result


def stage_partitions(data, root):
    """Adapt an in-memory FederatedData instance to numeric, site-local inputs."""
    for i in range(data.num_clients):
        folder = root / str(i)
        folder.mkdir()
        manifest = {
            "dataset": "custom", "client_index": i, "num_clients": data.num_clients,
            "num_classes": data.num_classes, "input_shape": list(map(int, data.input_shape)),
            "task_classes": [list(map(int, labels)) for labels in data.task_classes[i]],
        }
        (folder / "client.json").write_text(json.dumps(manifest), encoding="utf-8")
        for k in range(data.num_tasks):
            arrays = {}
            for split, datasets in (("train", data.train), ("test", data.test)):
                samples = datasets[i][k]
                if len(samples) == 0:
                    raise ValueError(f"Empty {split} partition for client {i}, task {k}")
                features, targets = zip(*(samples[n] for n in range(len(samples))))
                arrays[split + "_x"] = torch.stack(list(features)).detach().cpu().float().numpy()
                arrays[split + "_y"] = np.asarray([int(y) for y in targets], dtype=np.int64)
            np.savez(folder / f"task-{k}.npz", **arrays)
