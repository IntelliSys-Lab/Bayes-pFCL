"""Synchronous NVFlare coordinator for Bayesian personalized continual learning."""
import copy
import json
import math
import time
from dataclasses import asdict
from functools import partial
from pathlib import Path

import torch
from nvflare.apis.controller_spec import Task, TaskCompletionStatus
from nvflare.apis.fl_constant import ReturnCode
from nvflare.apis.impl.controller import Controller
from nvflare.apis.shareable import Shareable

from .evaluation import final_metrics
from .federated_state import ServerPosterior, load_numpy_model, model_to_numpy
from .models import build_model
from .server import aggregate_models, round_allocation
from .training import TrainingConfig, atomic_output, cpu_state, seed_everything


class BayesPFCLController(Controller):
    """Run one all-site barrier per training, refresh, or evaluation phase.

    The site list defines permanent client indices. Relative output paths are
    resolved within the server's job run directory.
    """

    def __init__(self, sites, dataset, num_tasks, classes_per_task, config, alpha=1.0,
                 output="metrics.json", checkpoint=None, timeout=1800):
        super().__init__(task_check_period=0.1)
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

    def start_controller(self, fl_ctx):
        self.log_info(fl_ctx, f"Bayes-pFCL sites in client-index order: {self.sites}")

    def stop_controller(self, fl_ctx):
        pass

    def _exchange(self, name, requests, abort_signal, fl_ctx):
        """Address each site separately; personalized posterior messages stay site-specific."""
        if len(requests) != len(self.sites):
            raise ValueError(f"{name}: expected one request per configured site")
        replies = [None] * len(self.sites)

        def receive(client_task, fl_ctx, *, index):
            sender = client_task.client.name
            result = client_task.result
            if sender != self.sites[index] or replies[index] is not None:
                raise ValueError(f"{name}: unexpected or duplicate response from {sender}")
            if not isinstance(result, Shareable) or result.get_return_code() != ReturnCode.OK:
                code = result.get_return_code() if isinstance(result, Shareable) else "missing reply"
                raise RuntimeError(f"{name}: {sender} reported {code}")
            payload = result.get("payload")
            if not isinstance(payload, dict) or payload.get("client_index") != index:
                raise ValueError(f"{name}: invalid client index in response from {sender}")
            for key in ("task_index", "round_index"):
                if key in requests[index] and payload.get(key) != requests[index][key]:
                    raise ValueError(f"{name}: {sender} returned an unexpected {key}")
            replies[index] = payload

        tasks = []
        deadline = time.monotonic() + self.timeout
        try:
            for index, (site, request) in enumerate(zip(self.sites, requests)):
                if abort_signal.triggered:
                    raise InterruptedError("NVFlare job was aborted")
                message = Shareable()
                message["payload"] = request
                task = Task(name=name, data=message, timeout=self.timeout,
                            result_received_cb=partial(receive, index=index))
                tasks.append(task)
                self.broadcast(task, fl_ctx, targets=[site], min_responses=1)
            while True:
                if abort_signal.triggered:
                    raise InterruptedError("NVFlare job was aborted")
                for site, task in zip(self.sites, tasks):
                    status = task.completion_status
                    if status is not None and status != TaskCompletionStatus.OK:
                        cause = getattr(task, "exception", None)
                        raise RuntimeError(f"{name} failed for {site}: {status}; {cause or ''}")
                if all(task.completion_status == TaskCompletionStatus.OK for task in tasks):
                    break
                if time.monotonic() >= deadline:
                    pending = [site for site, task in zip(self.sites, tasks)
                               if task.completion_status is None]
                    raise TimeoutError(f"{name} timed out waiting for {pending}")
                time.sleep(0.05)
            if any(reply is None for reply in replies):
                raise RuntimeError(f"{name}: a configured site completed without supplying a result")
            return replies
        except Exception:
            for task in tasks:
                if task.completion_status is None:
                    self.cancel_task(task, fl_ctx=fl_ctx)
            raise

    def control_flow(self, abort_signal, fl_ctx):
        try:
            self._run(abort_signal, fl_ctx)
        except InterruptedError as exc:
            self.log_info(fl_ctx, str(exc))
        except Exception as exc:
            self.log_exception(fl_ctx, f"Bayes-pFCL failed: {exc}")
            self.system_panic(f"Bayes-pFCL failed: {exc}", fl_ctx)

    def _run(self, abort_signal, fl_ctx):
        cfg = self._training_config
        count = len(self.sites)
        run_dir = Path(fl_ctx.get_engine().get_workspace().get_run_dir(fl_ctx.get_job_id()))
        output = run_dir / self.output
        checkpoint = run_dir / self.checkpoint if self.checkpoint else None
        if checkpoint and checkpoint.resolve() == output.resolve():
            raise ValueError("checkpoint and metrics require distinct paths")
        # Sites read their own data. Only dimensions, class lists, counts and devices return.
        settings = dict(config=asdict(cfg), dataset=self.dataset, num_clients=count,
                        num_tasks=self.num_tasks, classes_per_task=self.classes_per_task, alpha=self.alpha)
        metadata = self._exchange("bayes_init", [dict(settings, client_index=i) for i in range(count)],
                                  abort_signal, fl_ctx)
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
                replies = self._exchange("bayes_train", requests, abort_signal, fl_ctx)
                for i, reply in enumerate(replies):
                    if reply["num_samples"] != sizes[i]:
                        raise ValueError(f"{self.sites[i]} training size changed in task {k}")
                    load_numpy_model(clients[i], reply["local_model"])
                aggregate_models(global_model, clients, weights)
                del replies, requests, frozen_global
                if posterior is not None and (cfg.variant == "dynamic" or r == rounds - 1):
                    new_global = model_to_numpy(global_model)
                    replies = self._exchange("bayes_refresh", [dict(header, global_model=new_global)] * count,
                                             abort_signal, fl_ctx)
                    posterior.refresh([reply["curvature"] for reply in replies])
                    del replies, new_global
                    refreshes += 1
                self.log_info(fl_ctx, f"Task {k+1}/{self.num_tasks}, round {r+1}/{rounds} complete")
            scores = self._exchange("bayes_evaluate", [{"task_index": k}] * count, abort_signal, fl_ctx)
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
        self.log_info(fl_ctx, f"Saved metrics to {output}")
