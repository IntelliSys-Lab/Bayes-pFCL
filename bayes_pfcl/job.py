"""Build the Bayes-pFCL Collab recipe, export it, and run it in the NVIDIA FLARE simulator."""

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
from nvflare.collab import CollabRecipe
from nvflare.recipe import SimEnv

from .client import BayesPFCLClient
from .server import BayesPFCLServer
from .training import TrainingConfig
from .utility import atomic_output


def build_recipe(*, dataset, sites, num_tasks, classes_per_task, alpha, config,
                 data_root, device, download=False, shard_dir=None,
                 output="metrics.json", checkpoint=None, timeout=1800):
    """Create the same server and client objects for simulation and provisioned sites."""
    config.validate(num_tasks)
    if not sites or len(set(sites)) != len(sites) or any(not s or s == "server" for s in sites):
        raise ValueError("Provide unique, nonempty client site names distinct from 'server'")
    if timeout < 1:
        raise ValueError("The FLARE call timeout must be positive")
    server = BayesPFCLServer(
        sites=list(sites), dataset=dataset, num_tasks=num_tasks, classes_per_task=classes_per_task,
        alpha=alpha, config=asdict(config), output=str(output),
        checkpoint=str(checkpoint) if checkpoint is not None else None, timeout=timeout,
    )
    client = BayesPFCLClient(data_root=str(data_root), device=str(device), download=download,
                             shard_dir=str(shard_dir) if shard_dir is not None else None)
    # The recipe ships the Python package in each app's custom folder. Deployments
    # carry code only; samples, checkpoints, and local caches never enter the job.
    recipe = CollabRecipe(job_name="bayes_pfcl_" + config.variant, server=server, client=client,
                          min_clients=len(sites))
    # One client app per listed site: only these sites join, each with its permanent index.
    recipe.set_per_site_config({site: {"client_index": i} for i, site in enumerate(sites)})
    return recipe


def simulate(*, output, checkpoint, workspace, progress=True, **settings):
    """Run one fresh simulation and publish artifacts only after it completes."""
    parent = Path(workspace).expanduser().resolve()
    parent.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="run-", dir=parent))
    metrics = run / "metrics.json"
    models = run / "models.pt" if checkpoint is not None else None
    settings.update(config=asdict(settings["config"]), output=metrics, checkpoint=models)
    (run / "settings.json").write_text(json.dumps(settings, indent=2, default=str), encoding="utf-8")
    # SimEnv writes the simulator's console output to its caller. A fresh interpreter
    # keeps that output in one log and confines the thread settings to this run.
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    source_root = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [source_root, env.get("PYTHONPATH")]))
    if progress:
        print(f"NVFlare simulator workspace: {run}", file=sys.stderr, flush=True)
    log_path = run / "simulator.log"
    with log_path.open("w") as log:
        proc = subprocess.run([sys.executable, "-m", __name__, str(run)],
                              stdout=log, stderr=subprocess.STDOUT, env=env)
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


def run_staged(run):
    """Export the recipe described in a run directory and execute it with SimEnv."""
    run = Path(run)
    settings = json.loads((run / "settings.json").read_text(encoding="utf-8"))
    settings["config"] = TrainingConfig(**settings["config"])
    recipe = build_recipe(**settings)
    recipe.export(str(run / "jobs"))
    sites = settings["sites"]
    # One worker thread per site keeps every client object alive between calls.
    recipe.run(SimEnv(clients=sites, num_threads=len(sites),
                      workspace_root=str(run / "simulator"), log_config="concise"))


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


if __name__ == "__main__":
    run_staged(sys.argv[1])
