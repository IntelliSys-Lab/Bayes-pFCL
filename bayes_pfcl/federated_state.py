"""NumPy messages for the federated coordinate-wise Gaussian posterior.

A site's fixed pre-task mean, its pair precision and its personal model stay
at that site during posterior synchronization. After refresh it sends only
its global diagonal and its contribution after eliminating the local leaf.
The server returns the corresponding sums from the other sites, including
the global ridge. Full-model FedAvg uses a separate state-dictionary message.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

from .posterior import (
    Curvature, _eliminate_local, _marginal_variance, _others, gaussian_penalties,
    initial_precision,
)
from .utility import flat_parameters


def _array(tensor: Tensor) -> np.ndarray:
    # A transport may modify its payload after enqueueing it. Always give the
    # sender and receiver independent storage, including CPU and scalar buffers.
    return tensor.detach().cpu().numpy().copy(order="C")


def _decode(value, template: Tensor, key: str) -> Tensor:
    if not isinstance(value, (np.ndarray, np.generic)):
        raise ValueError(f"{key} must be a NumPy array")
    array = np.asarray(value)
    expected_dtype = torch.empty((), dtype=template.dtype, device="cpu").numpy().dtype
    if array.shape != tuple(template.shape) or array.dtype != expected_dtype:
        raise ValueError(f"{key} must have shape {tuple(template.shape)} and dtype {expected_dtype}")
    return torch.from_numpy(array.copy(order="C")).to(template.device)


def model_to_numpy(model: nn.Module) -> dict[str, np.ndarray]:
    """Encode parameters and buffers, preserving integer counters and scalar shapes."""
    return {key: _array(value) for key, value in model.state_dict().items()}


@torch.no_grad()
def load_numpy_model(model: nn.Module, payload: Mapping) -> None:
    """Load one full model after validating every key, shape and dtype."""
    state = model.state_dict()
    if not isinstance(payload, Mapping) or set(payload) != set(state):
        raise ValueError("Model parameter and buffer names differ from the local architecture")
    decoded = {}
    for key, value in state.items():
        tensor = _decode(payload[key], value, key)
        if (tensor.is_floating_point() or tensor.is_complex()) and not torch.isfinite(tensor).all().item():
            raise ValueError(f"Nonfinite model values in {key}")
        decoded[key] = tensor
    model.load_state_dict(decoded, strict=True)


def _pair(payload: Mapping, keys: tuple[str, str], template: Tensor, *, positive: bool):
    if not isinstance(payload, Mapping) or set(payload) != set(keys):
        raise ValueError(f"Expected exactly the posterior fields {keys}")
    vectors = tuple(_decode(payload[key], template, key) for key in keys)
    for key, vector in zip(keys, vectors):
        allowed = vector > 0 if positive else vector >= 0
        if not (torch.isfinite(vector) & allowed).all().item():
            raise ValueError(f"Invalid precision values in {key}")
    if (vectors[1] > vectors[0]).any().item():
        raise ValueError("Schur complement exceeds its global diagonal")
    return vectors


class ServerPosterior:
    """Aggregate one summary per identified site, in stable client-index order."""

    def __init__(self, anchor: Tensor, diagonals: Sequence[Tensor], residuals: Sequence[Tensor]):
        self._anchor = anchor
        self._other_gg = _others(anchor, diagonals)
        self._other_schur = _others(anchor, residuals)

    @classmethod
    @torch.no_grad()
    def initialize(cls, global_model: nn.Module, num_clients: int, prior_precision=1.0, coupling_precision=0.1):
        if num_clients < 1:
            raise ValueError("At least one client is required")
        # Server summaries need no accelerator or client parameter values.
        dimension = sum(p.numel() for p in global_model.parameters())
        template = torch.empty(dimension, dtype=next(global_model.parameters()).dtype, device="cpu")
        anchor, block = initial_precision(template, prior_precision, coupling_precision)
        return cls(anchor, [block.gg] * num_clients, [_eliminate_local(block)] * num_clients)

    def context(self, client_index: int) -> dict[str, np.ndarray]:
        if not 0 <= client_index < len(self._other_gg):
            raise IndexError("Unknown client index")
        return {"other_gg": _array(self._other_gg[client_index]),
                "other_schur": _array(self._other_schur[client_index])}

    def refresh(self, summaries: Sequence[Mapping]) -> None:
        """Replace the complete synchronized set. Invalid input leaves it intact."""
        if len(summaries) != len(self._other_gg):
            raise ValueError("Provide one current posterior summary per client")
        pairs = [_pair(payload, ("gg", "schur"), self._anchor, positive=False) for payload in summaries]
        diagonals, residuals = zip(*pairs)
        self._other_gg, self._other_schur = _others(self._anchor, diagonals), _others(self._anchor, residuals)


@dataclass(frozen=True)
class ClientPosterior:
    """Only this site's task-boundary pair precision is required locally."""

    block: Curvature

    @classmethod
    @torch.no_grad()
    def initialize(cls, local_model: nn.Module, prior_precision=1.0, coupling_precision=0.1):
        _, block = initial_precision(flat_parameters(local_model), prior_precision, coupling_precision)
        return cls(block)

    @torch.no_grad()
    def begin_task(self, local_model: nn.Module, context: Mapping, client_index: int) -> ClientTask:
        return ClientTask(self.block, flat_parameters(local_model), context, client_index)


class ClientTask:
    """One site's task reference, round context and latest local precision."""

    def __init__(self, previous: Curvature, old_mean: Tensor, context: Mapping, client_index: int):
        if client_index < 0:
            raise ValueError("Client indices must be nonnegative")
        if (old_mean.shape, old_mean.device, old_mean.dtype) != (
            previous.ii.shape, previous.ii.device, previous.ii.dtype,
        ):
            raise ValueError("Task-start parameters must match the retained posterior")
        self._index = client_index
        self._previous = previous
        self._latest = previous
        self._old_mean = old_mean
        self.synchronize(context)
        self._old_var = _marginal_variance(previous, self._other_schur)

    def synchronize(self, context: Mapping) -> None:
        """Replace peer aggregates. The pre-task marginal variance stays frozen."""
        self._other_gg, self._other_schur = _pair(
            context, ("other_gg", "other_schur"), self._previous.ii, positive=True,
        )

    def _candidate(self, current: Curvature) -> Curvature:
        expected = self._previous.ii.shape
        if any(value.shape != expected for value in (current.gg, current.ii, current.gi)):
            raise ValueError("Candidate precision dimensions differ from the task reference")
        return self._previous + current

    def penalties(self, client: int, mean: Tensor, curvature: Curvature) -> tuple[Tensor, Tensor]:
        if client != self._index:
            raise ValueError("The received posterior context belongs to another client")
        return gaussian_penalties(self._candidate(curvature), mean, self._old_mean, self._old_var,
                                  self._other_gg, self._other_schur)

    @torch.no_grad()
    def refresh(self, curvature: Curvature) -> dict[str, np.ndarray]:
        """Replace current-task curvature after receiving the aggregated model."""
        block = self._candidate(curvature)
        summary = {"gg": _array(block.gg), "schur": _array(_eliminate_local(block))}
        self._latest = block
        return summary

    def finish(self) -> ClientPosterior:
        """Carry this site's final precision to the next task."""
        return ClientPosterior(self._latest)
