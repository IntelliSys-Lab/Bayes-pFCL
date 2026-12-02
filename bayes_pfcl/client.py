"""Site-local Bayes-pFCL training published through the NVIDIA FLARE Collab API."""

import copy
import os
import threading

import torch
from nvflare.collab import collab
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from .data import load_client_data
from .evaluation import accuracy
from .federated_state import ClientPosterior, load_numpy_model, model_to_numpy
from .model import build_model
from .posterior import Curvature, empirical_fisher
from .training import TrainingConfig
from .utility import evaluation_mode, flat_parameters, round_allocation, seed_everything


def train_local(local_model, global_model, task_state, client_index, dataset, config, generator, device):
    local_model.train()
    batches = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, generator=generator)
    optimizer = torch.optim.SGD(local_model.parameters(), lr=config.learning_rate)
    for _ in range(config.local_epochs):
        for x, y in batches:
            x, y = x.to(device), y.to(device, dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(local_model(x), y)
            if task_state is not None:
                with evaluation_mode(global_model, local_model):
                    # Shuffling makes this prefix a subsample of the current batch.
                    n = min(config.fisher_samples, len(y))
                    candidate = empirical_fisher(global_model, local_model, x[:n], y[:n], create_graph=True)
                    intra, inter = task_state.penalties(client_index, flat_parameters(local_model), candidate)
                if config.lambda_intra:
                    loss = loss + config.lambda_intra * intra
                if config.lambda_inter:
                    loss = loss + config.lambda_inter * inter
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"Nonfinite local objective for client {client_index}")
            torch.autograd.backward(loss, inputs=tuple(local_model.parameters()))
            optimizer.step()


def refresh_curvature(global_model, local_model, dataset, config, sample_indices, device):
    subset = Subset(dataset, sample_indices)
    loader = DataLoader(subset, batch_size=min(config.fisher_samples, len(subset)))
    with evaluation_mode(global_model, local_model):
        combined = None
        previous_count = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device, dtype=torch.long)
            fisher = empirical_fisher(global_model, local_model, x, y, create_graph=False)
            if combined is None:
                combined = fisher
            else:
                combined = Curvature.weighted_mean([(previous_count, combined), (len(y), fisher)])
            previous_count += len(y)
        return combined


class _InterruptibleDataset(Dataset):
    """Check the job's abort signal as the training loop consumes samples."""

    def __init__(self, dataset, context):
        self.dataset = dataset
        self.context = context

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        if self.context.is_aborted():
            raise RuntimeError("NVFlare job was aborted")
        return self.dataset[index]


class BayesPFCLClient:
    """One site's data, personalized model and posterior state.

    The server calls the published methods in protocol order. Training uses
    only this site's partition.
    """

    def __init__(self, data_root="data", device="cpu", download=False, shard_dir=None):
        self.data_root = data_root
        self.device = device
        self.download = download
        self.shard_dir = shard_dir
        self._lock = threading.Lock()
        self._expected = ("initialize", None, None)
        self._failed = False

    def _phase(self, key, operation, *args):
        """Run one protocol phase and label its reply with this site's position."""
        with self._lock:
            if collab.caller != "server":
                raise PermissionError("Only the server may drive a site's training phases")
            if collab.is_aborted:
                raise RuntimeError("NVFlare job was aborted")
            if self._failed:
                raise RuntimeError("This site failed in an earlier phase")
            if key != self._expected:
                raise ValueError(f"Received phase {key}, expected {self._expected}")
            try:
                result = operation(*args)
            except Exception:
                # A failed optimizer step may have partially updated the model. Keep
                # the site failed instead of replaying that step against mutated state.
                self._failed = True
                raise
            _, k, r = key
            result["client_index"] = self.index
            if k is not None:
                result["task_index"] = k
            if r is not None:
                result["round_index"] = r
            return result

    @collab.publish
    def initialize(self, config, dataset, num_clients, num_tasks, classes_per_task, alpha=1.0):
        """Load this site's partition and report its dimensions, sizes and class schedule."""
        return self._phase(("initialize", None, None), self._initialize,
                           config, dataset, num_clients, num_tasks, classes_per_task, alpha)

    @collab.publish
    def train(self, task_index, round_index, global_model, posterior=None):
        """Run local epochs from the received global model and return the personalized model."""
        return self._phase(("train", task_index, round_index), self._train,
                           task_index, round_index, global_model, posterior)

    @collab.publish
    def refresh(self, task_index, round_index, global_model):
        """Re-estimate current-task curvature at the aggregated model and return its summary."""
        return self._phase(("refresh", task_index, round_index), self._refresh,
                           task_index, round_index, global_model)

    @collab.publish
    def evaluate(self, task_index):
        """Return personalized accuracy on every task learned so far."""
        return self._phase(("evaluate", task_index, None), self._evaluate, task_index)

    def _initialize(self, config, dataset, num_clients, num_tasks, classes_per_task, alpha):
        index = collab.get_app_prop("client_index")
        if type(index) is not int or not 0 <= index < num_clients:
            raise ValueError(f"{collab.site_name} has no valid client index in the job configuration")
        self.index = index
        self.config = TrainingConfig(**config)
        self._device = torch.device(os.getenv("BAYES_PFCL_DEVICE") or self.device)
        root = os.getenv("BAYES_PFCL_DATA_ROOT") or self.data_root
        shard = os.getenv("BAYES_PFCL_SHARD_DIR") or self.shard_dir
        self.data = load_client_data(dataset, self.index, root, shard_dir=shard,
                                     seed=self.config.seed, num_clients=num_clients,
                                     num_tasks=num_tasks, classes_per_task=classes_per_task,
                                     alpha=alpha, download=self.download)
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
        self._expected = ("train", 0, 0)
        return {"input_shape": list(self.data.input_shape), "num_classes": self.data.num_classes,
                "num_clients": self.data.num_clients, "num_tasks": tasks,
                "task_sizes": [len(ds) for ds in self.data.train],
                "task_classes": [list(labels) for labels in self.data.task_classes], "device": str(self._device)}

    def _after_round(self, k, r):
        if r + 1 < self.rounds[k]:
            return "train", k, r + 1
        return "evaluate", k, None

    def _train(self, k, r, global_model, context):
        load_numpy_model(self.global_model, global_model)
        if self.local_model is None:
            self.local_model = copy.deepcopy(self.global_model)
            if self.regularized:
                self.posterior = ClientPosterior.initialize(
                    self.local_model, self.config.prior_precision, self.config.coupling_precision)
        dataset = _InterruptibleDataset(self.data.train[k], collab.context)
        if self.regularized:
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
        self._expected = ("refresh", k, r) if refresh else self._after_round(k, r)
        return {"local_model": model_to_numpy(self.local_model), "num_samples": len(dataset)}

    def _refresh(self, k, r, global_model):
        load_numpy_model(self.global_model, global_model)
        dataset = _InterruptibleDataset(self.data.train[k], collab.context)
        curvature = refresh_curvature(self.global_model, self.local_model, dataset, self.config,
                                      self.refresh_indices, self._device)
        summary = self.task_posterior.refresh(curvature)
        self._expected = self._after_round(k, r)
        return {"curvature": summary}

    def _evaluate(self, k):
        context = collab.context
        scores = [accuracy(self.local_model, _InterruptibleDataset(self.data.test[t], context),
                           self.config.batch_size, self._device) for t in range(k + 1)]
        if self.regularized:
            self.posterior = self.task_posterior.finish()
            self.task_posterior = None
        self._expected = ("train", k + 1, 0) if k + 1 < len(self.rounds) else None
        return {"accuracies": scores}
