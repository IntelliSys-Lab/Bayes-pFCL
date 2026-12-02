"""Bayes-pFCL server workflow on the NVIDIA FLARE Collab API, with full-model aggregation."""

import copy
import json
import logging
import math
from dataclasses import asdict
from pathlib import Path

import torch
from nvflare.collab import collab

from .evaluation import final_metrics
from .federated_state import ServerPosterior, load_numpy_model, model_to_numpy
from .model import build_model
from .training import TrainingConfig
from .utility import atomic_output, cpu_state, round_allocation, seed_everything

LOGGER = logging.getLogger(__name__)


@torch.no_grad()
def aggregate_models(global_model, clients, weights):
    """Average full parameter vectors and floating buffers; retain max BN update count."""
    global_state = global_model.state_dict()
    states = [model.state_dict() for model in clients]
    for name, target in global_state.items():
        if target.is_floating_point():
            target.zero_()
            for state, weight in zip(states, weights):
                target.add_(state[name], alpha=weight)
        else:
            target.copy_(states[0][name])
            for state in states[1:]:
                torch.maximum(target, state[name], out=target)


class BayesPFCLServer:
    """Call every site once per training, refresh or evaluation phase.

    The site list defines permanent client indices. Relative output paths are
    resolved within the server's job run directory.
    """

    def __init__(self, sites, dataset, num_tasks, classes_per_task, config, alpha=1.0,
                 output="metrics.json", checkpoint=None, timeout=1800):
        self.sites = list(sites)
        if (not self.sites or len(set(self.sites)) != len(self.sites)
                or any(not isinstance(site, str) or not site for site in self.sites)):
            raise ValueError("sites must contain distinct nonempty NVFlare site names")
        if not isinstance(num_tasks, int) or num_tasks < 1:
            raise ValueError("num_tasks must be positive")
        if not isinstance(classes_per_task, int) or classes_per_task < 1:
            raise ValueError("classes_per_task must be positive")
        if not isinstance(timeout, int) or timeout < 1:
            raise ValueError("timeout must be a positive number of seconds")
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be positive and finite")
        # FedJob exports constructor arguments from same-named public attributes.
        self.config = dict(config)
        self._training_config = TrainingConfig(**self.config)
        self._training_config.validate(num_tasks)
        self.dataset = dataset
        self.num_tasks = num_tasks
        self.classes_per_task = classes_per_task
        self.alpha = alpha
        self.output = output
        self.checkpoint = checkpoint
        self.timeout = timeout

    def _call(self, name, requests):
        """Address each site separately; personalized posterior messages stay site-specific."""
        if len(requests) != len(self.sites):
            raise ValueError(f"{name}: expected one request per configured site")
        pending = []
        for site, request in zip(self.sites, requests):
            if collab.is_aborted:
                raise RuntimeError("NVFlare job was aborted")
            remote = collab.get_clients([site])(blocking=False, timeout=self.timeout)
            pending.append(getattr(remote, name)(**request))
        replies = []
        for index, (site, request, stream) in enumerate(zip(self.sites, requests, pending)):
            # A nonblocking call reports its failure only once its stream is exhausted.
            outcomes = list(stream)
            if collab.is_aborted:
                raise RuntimeError("NVFlare job was aborted")
            if stream.failures:
                raise next(iter(stream.failures.values()))
            if len(outcomes) != 1 or outcomes[0][0] != site:
                raise RuntimeError(f"{name}: expected exactly one result from {site}")
            reply = outcomes[0][1]
            if not isinstance(reply, dict) or reply.get("client_index") != index:
                raise ValueError(f"{name}: invalid client index in response from {site}")
            for key in ("task_index", "round_index"):
                if key in request and reply.get(key) != request[key]:
                    raise ValueError(f"{name}: {site} returned an unexpected {key}")
            replies.append(reply)
        return replies

    @collab.main
    def run(self):
        cfg = self._training_config
        count = len(self.sites)
        roster = [client.name for client in collab.clients]
        if sorted(roster) != sorted(self.sites):
            raise RuntimeError(f"Job roster {roster} differs from the configured sites {self.sites}")
        run_dir = Path(collab.workspace.get_run_dir(collab.fl_ctx.get_job_id()))
        output = run_dir / self.output
        checkpoint = run_dir / self.checkpoint if self.checkpoint else None
        if checkpoint and checkpoint.resolve() == output.resolve():
            raise ValueError("checkpoint and metrics require distinct paths")
        # Sites read their own data. Only dimensions, class lists, counts and devices return.
        settings = dict(config=asdict(cfg), dataset=self.dataset, num_clients=count,
                        num_tasks=self.num_tasks, classes_per_task=self.classes_per_task, alpha=self.alpha)
        metadata = self._call("initialize", [settings] * count)
        shape = tuple(metadata[0]["input_shape"])
        classes = metadata[0]["num_classes"]
        if not shape or any(type(d) is not int or d < 1 for d in shape) or type(classes) is not int or classes < 2:
            raise ValueError("Invalid model input dimensions or class count")
        for site, info in zip(self.sites, metadata):
            if (tuple(info["input_shape"]) != shape or info["num_classes"] != classes
                    or info["num_clients"] != count or info["num_tasks"] != self.num_tasks):
                raise ValueError(f"Inconsistent benchmark dimensions at {site}")
            sizes = info["task_sizes"]
            if len(sizes) != self.num_tasks or any(type(n) is not int or n <= 0 for n in sizes):
                raise ValueError(f"Invalid training partition sizes at {site}")
            schedule = info["task_classes"]
            if len(schedule) != self.num_tasks or any(
                len(labels) != self.classes_per_task or len(set(labels)) != len(labels)
                or any(type(y) is not int or y < 0 or y >= classes for y in labels)
                for labels in schedule
            ):
                raise ValueError(f"Invalid task class schedule at {site}")

        seed_everything(cfg.seed)
        global_model = build_model(shape, classes, name=cfg.model)
        # Replicas contain received model states only. Optimization is site-local.
        clients = [copy.deepcopy(global_model) for _ in self.sites]
        posterior = None
        if cfg.lambda_intra or cfg.lambda_inter:
            posterior = ServerPosterior.initialize(global_model, count, prior_precision=cfg.prior_precision,
                                                    coupling_precision=cfg.coupling_precision)
        rounds_by_task = round_allocation(cfg.total_rounds, self.num_tasks)
        history = [[] for _ in self.sites]
        refreshes = 0
        for k, rounds in enumerate(rounds_by_task):
            sizes = [info["task_sizes"][k] for info in metadata]
            total = sum(sizes)
            weights = [n / total for n in sizes] if cfg.aggregation == "samples" else [1.0 / count] * count
            for r in range(rounds):
                header = {"task_index": k, "round_index": r}
                frozen_global = model_to_numpy(global_model)
                requests = [dict(header, global_model=frozen_global, posterior=posterior.context(i) if posterior else None)
                            for i in range(count)]
                replies = self._call("train", requests)
                for i, reply in enumerate(replies):
                    if reply["num_samples"] != sizes[i]:
                        raise ValueError(f"{self.sites[i]} training size changed in task {k}")
                    load_numpy_model(clients[i], reply["local_model"])
                aggregate_models(global_model, clients, weights)
                del replies, requests, frozen_global
                if posterior is not None and (cfg.variant == "dynamic" or r == rounds - 1):
                    new_global = model_to_numpy(global_model)
                    replies = self._call("refresh", [dict(header, global_model=new_global)] * count)
                    posterior.refresh([reply["curvature"] for reply in replies])
                    del replies, new_global
                    refreshes += 1
                LOGGER.info(f"Task {k+1}/{self.num_tasks}, round {r+1}/{rounds} complete")
            scores = self._call("evaluate", [{"task_index": k}] * count)
            for i, reply in enumerate(scores):
                row = reply["accuracies"]
                if len(row) != k + 1 or any(not math.isfinite(a) or not 0 <= a <= 100 for a in row):
                    raise ValueError(f"Invalid evaluation results from {self.sites[i]} after task {k}")
                history[i].append([float(a) for a in row])

        devices = [info.get("device", "unspecified") for info in metadata]
        device = devices[0] if len(set(devices)) == 1 else "mixed"
        report = {
            "framework": "nvflare", "sites": self.sites, "site_devices": devices, "device": device,
            "dataset": self.dataset, "config": asdict(cfg), "alpha": self.alpha,
            "num_clients": count, "num_tasks": self.num_tasks, "num_classes": classes,
            "task_classes": [info["task_classes"] for info in metadata],
            "rounds_by_task": rounds_by_task, "posterior_refreshes": refreshes,
            "accuracy_history_percent": history, **final_metrics(history),
        }
        if checkpoint:
            with atomic_output(checkpoint) as tmp:
                torch.save({
                    "global_model": cpu_state(global_model), "personalized_models": [cpu_state(m) for m in clients],
                    "model": cfg.model, "input_shape": shape, "num_classes": classes,
                    "config": asdict(cfg), "training_device": device, "sites": self.sites,
                }, tmp)
        with atomic_output(output) as tmp:
            tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        LOGGER.info(f"Saved metrics to {output}")
        return report
