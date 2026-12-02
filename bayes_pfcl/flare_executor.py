"""Site-owned training, posterior state and evaluation for an NVFlare job."""

import copy
import os
import threading

import torch
from nvflare.apis.executor import Executor
from nvflare.apis.fl_constant import ReturnCode
from nvflare.apis.shareable import make_reply
from torch.utils.data import Dataset

from .client import refresh_curvature, train_local
from .data import load_client_data
from .evaluation import accuracy
from .federated_state import ClientPosterior, load_numpy_model, model_to_numpy
from .models import build_model
from .server import round_allocation


class _Aborted(Exception):
    pass


class _InterruptibleDataset(Dataset):
    """Check the FLARE job signal as the existing training loop consumes batches."""

    def __init__(self, dataset, signal):
        self.dataset = dataset
        self.signal = signal

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        if self.signal.triggered:
            raise _Aborted
        return self.dataset[index]


class BayesPFCLExecutor(Executor):
    """Persistent executor for one site. Training uses only this site's partition."""

    def __init__(self, data_root="data", device="cpu", download=False, shard_dir=None):
        super().__init__()
        self.data_root = data_root
        self.device = device
        self.download = download
        self.shard_dir = shard_dir
        self._lock = threading.Lock()
        self._expected = ("bayes_init", None, None)
        self._cached_key = None
        self._cached_reply = None
        self._failed = False

    def _initialize(self, payload):
        # Import here so job construction and client-side execution remain independent.
        from .training import TrainingConfig, seed_everything

        self.index = payload["client_index"]
        self.config = TrainingConfig(**payload["config"])
        self._device = torch.device(os.getenv("BAYES_PFCL_DEVICE") or self.device)
        root = os.getenv("BAYES_PFCL_DATA_ROOT") or self.data_root
        shard = os.getenv("BAYES_PFCL_SHARD_DIR") or self.shard_dir
        self.data = load_client_data(payload["dataset"], self.index, root, shard_dir=shard,
                                     seed=self.config.seed, num_clients=payload.get("num_clients"),
                                     num_tasks=payload.get("num_tasks"), classes_per_task=payload.get("classes_per_task"),
                                     alpha=payload.get("alpha", 1.0), download=self.download)
        tasks = len(self.data.train)
        self.config.validate(tasks)
        self.rounds = round_allocation(self.config.total_rounds, tasks)
        self.regularized = bool(self.config.lambda_intra or self.config.lambda_inter)
        site_seed = self.config.seed + self.index + 1
        seed_everything(site_seed)
        self.generator = torch.Generator().manual_seed(site_seed)
        self.global_model = build_model(self.data.input_shape, self.data.num_classes,
                                        name=self.config.model).to(self._device)
        self.local_model = None
        self.posterior = None
        self.task_posterior = None
        self._expected = ("bayes_train", 0, 0)
        return {"input_shape": list(self.data.input_shape), "num_classes": self.data.num_classes,
                "num_clients": self.data.num_clients, "num_tasks": tasks,
                "task_sizes": [len(ds) for ds in self.data.train],
                "task_classes": [list(labels) for labels in self.data.task_classes], "device": str(self._device)}

    def _after_round(self, k, r):
        if r + 1 < self.rounds[k]:
            return "bayes_train", k, r + 1
        return "bayes_evaluate", k, None

    def _train(self, payload, k, r, signal):
        load_numpy_model(self.global_model, payload["global_model"])
        if self.local_model is None:
            self.local_model = copy.deepcopy(self.global_model)
            if self.regularized:
                self.posterior = ClientPosterior.initialize(
                    self.local_model, self.config.prior_precision, self.config.coupling_precision)
        dataset = _InterruptibleDataset(self.data.train[k], signal)
        if self.regularized:
            context = payload["posterior"]
            if r == 0:
                self.task_posterior = self.posterior.begin_task(self.local_model, context, self.index)
                seed = self.config.seed + k * self.data.num_clients + self.index + 1
                fixed_rng = torch.Generator().manual_seed(seed)
                self.refresh_indices = torch.randperm(len(dataset), generator=fixed_rng)[:self.config.refresh_samples].tolist()
            else:
                self.task_posterior.synchronize(context)
        train_local(self.local_model, self.global_model, self.task_posterior, self.index,
                    dataset, self.config, self.generator, self._device)
        refresh = self.regularized and (self.config.variant == "dynamic" or r + 1 == self.rounds[k])
        self._expected = ("bayes_refresh", k, r) if refresh else self._after_round(k, r)
        return {"local_model": model_to_numpy(self.local_model), "num_samples": len(dataset)}

    def _refresh(self, payload, k, r, signal):
        load_numpy_model(self.global_model, payload["global_model"])
        dataset = _InterruptibleDataset(self.data.train[k], signal)
        curvature = refresh_curvature(self.global_model, self.local_model, dataset, self.config,
                                      self.refresh_indices, self._device)
        summary = self.task_posterior.refresh(curvature)
        self._expected = self._after_round(k, r)
        return {"curvature": summary}

    def _evaluate(self, k, signal):
        scores = [accuracy(self.local_model, _InterruptibleDataset(self.data.test[t], signal),
                           self.config.batch_size, self._device) for t in range(k + 1)]
        if self.regularized:
            self.posterior = self.task_posterior.finish()
            self.task_posterior = None
        self._expected = ("bayes_train", k + 1, 0) if k + 1 < len(self.rounds) else None
        return {"accuracies": scores}

    def execute(self, task_name, shareable, fl_ctx, abort_signal):
        if task_name not in {"bayes_init", "bayes_train", "bayes_refresh", "bayes_evaluate"}:
            return make_reply(ReturnCode.TASK_UNKNOWN)
        with self._lock:
            if abort_signal.triggered:
                return make_reply(ReturnCode.TASK_ABORTED)
            if self._failed:
                return make_reply(ReturnCode.EXECUTION_EXCEPTION)
            try:
                payload = shareable["payload"]
                k, r = payload.get("task_index"), payload.get("round_index")
                key = (task_name, k, r)
                if key == self._cached_key:
                    # Redelivery after an acknowledgement was lost must not repeat SGD.
                    result = self._cached_reply
                else:
                    if key != self._expected:
                        self.log_warning(fl_ctx, f"Received phase {key}, expected {self._expected}")
                        return make_reply(ReturnCode.BAD_TASK_DATA)
                    if task_name == "bayes_init":
                        result = self._initialize(payload)
                    elif task_name == "bayes_train":
                        result = self._train(payload, k, r, abort_signal)
                    elif task_name == "bayes_refresh":
                        result = self._refresh(payload, k, r, abort_signal)
                    else:
                        result = self._evaluate(k, abort_signal)
                    result["client_index"] = self.index
                    if k is not None:
                        result["task_index"] = k
                    if r is not None:
                        result["round_index"] = r
                    self._cached_key, self._cached_reply = key, result
                reply = make_reply(ReturnCode.OK)
                reply["payload"] = result
                return reply
            except _Aborted:
                self._failed = True
                return make_reply(ReturnCode.TASK_ABORTED)
            except Exception:
                # A failed optimizer step may have partially updated the model. Keep
                # the job failed instead of replaying that step against mutated state.
                self._failed = True
                self.log_exception(fl_ctx, f"Failed Bayes-pFCL task {task_name}")
                return make_reply(ReturnCode.EXECUTION_EXCEPTION)
