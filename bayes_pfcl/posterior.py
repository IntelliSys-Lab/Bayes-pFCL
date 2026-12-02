"""Gaussian penalties for a coordinate-wise star around the global model.

Each client contributes a symmetric 2 x 2 block per parameter coordinate. The
full precision couples all clients through a common global coordinate. The
task snapshot is fixed until the task ends (paper, Appendices F.1–F.4).

The paired-logit likelihood and the empirical Fisher approximation below are
implementation choices. Each task contributes a mean per-example Fisher,
giving equal curvature weight to tasks regardless of local dataset size.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.func import functional_call, grad, vmap
from torch.nn import functional as F


def flat_parameters(model: nn.Module) -> Tensor:
    """Return the model coordinates in named_parameters order, retaining autograd."""
    return torch.cat([p.reshape(-1) for p in model.parameters()])


def _layout(model: nn.Module) -> tuple:
    return tuple((name, p.shape, p.dtype, p.device) for name, p in model.named_parameters())


@dataclass(frozen=True)
class Curvature:
    """Global diagonal, local diagonal, and global–local cross diagonal."""

    gg: Tensor
    ii: Tensor
    gi: Tensor

    def __add__(self, other: Curvature) -> Curvature:
        return Curvature(self.gg + other.gg, self.ii + other.ii, self.gi + other.gi)

    def detached(self) -> Curvature:
        return Curvature(self.gg.detach(), self.ii.detach(), self.gi.detach())

    @staticmethod
    def weighted_mean(weighted_blocks: Iterable[tuple[int, Curvature]]) -> Curvature:
        """Pool batch-average Fisher blocks using their observation counts."""
        total = 0
        result = None
        for count, block in weighted_blocks:
            if count <= 0:
                raise ValueError("Each batch must have a positive observation count")
            weighted = Curvature(block.gg * count, block.ii * count, block.gi * count)
            result = weighted if result is None else result + weighted
            total += count
        if result is None:
            raise ValueError("At least one curvature block is required")
        return Curvature(result.gg / total, result.ii / total, result.gi / total)


def empirical_fisher(
    global_model: nn.Module,
    local_model: nn.Module,
    x: Tensor,
    y: Tensor,
    *,
    create_graph: bool = True,
    chunk_size: int = 4,
) -> Curvature:
    """Estimate joint curvature from per-example gradients of the paired NLL.

    The categorical likelihood uses softmax((global_logits + local_logits)/2).
    Take the outer product of each example's two score vectors, retain matching
    coordinates, and then average over examples. The global weights stay fixed
    during local optimization. Candidate derivatives include the dependence
    of *both* scores on the local weights. Call in eval mode for BatchNorm and
    dropout so individual scores use fixed buffers and a deterministic network.
    """
    if y.ndim != 1 or x.shape[0] != y.shape[0] or y.numel() == 0:
        raise ValueError("Expected x with one entry per label and a nonempty label vector")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if _layout(global_model) != _layout(local_model):
        raise ValueError("Global and local parameter names, shapes, devices, and dtypes must match")
    for model in (global_model, local_model):
        for layer in model.modules():
            if isinstance(layer, (nn.modules.batchnorm._BatchNorm, nn.modules.dropout._DropoutNd)) and layer.training:
                raise ValueError("Use model.eval() for deterministic empirical Fisher scores")

    global_params = {k: v.detach() for k, v in global_model.named_parameters()}
    local_params = {k: v if create_graph else v.detach() for k, v in local_model.named_parameters()}
    global_buffers = dict(global_model.named_buffers())
    local_buffers = dict(local_model.named_buffers())

    def sample_nll(g, p, example, label):
        inputs = (example.unsqueeze(0),)
        global_logits = functional_call(global_model, (g, global_buffers), inputs)
        local_logits = functional_call(local_model, (p, local_buffers), inputs)
        return F.cross_entropy((global_logits + local_logits) * 0.5, label.unsqueeze(0))

    batch_grad = vmap(grad(sample_nll, argnums=(0, 1)), in_dims=(None, None, 0, 0))

    def batch_blocks():
        for start in range(0, y.numel(), chunk_size):
            inputs = x[start:start + chunk_size]
            labels = y[start:start + chunk_size]
            g, p = batch_grad(global_params, local_params, inputs, labels)
            gg, ii, gi = [], [], []
            for name, g_score in g.items():
                p_score = p[name]
                gg.append(g_score.square().mean(0).reshape(-1))
                ii.append(p_score.square().mean(0).reshape(-1))
                gi.append((g_score * p_score).mean(0).reshape(-1))
            yield len(labels), Curvature(torch.cat(gg), torch.cat(ii), torch.cat(gi))

    with torch.set_grad_enabled(create_graph):
        result = Curvature.weighted_mean(batch_blocks())
    return result if create_graph else result.detached()


def _eliminate_local(block: Curvature) -> Tensor:
    """Schur contribution to the global precision after eliminating one leaf."""
    # Each pair is PSD by construction. A slightly negative residual can occur
    # in floating point for nearly rank-one blocks.
    return (block.gg - (block.gi / block.ii) * block.gi).clamp_min(0)


def _others(anchor: Tensor, values: Sequence[Tensor]) -> tuple[Tensor, ...]:
    """anchor + sum of all other clients, without subtractive cancellation."""
    left = []
    prefix = anchor
    for value in values:
        left.append(prefix)
        prefix = prefix + value
    suffix = torch.zeros_like(anchor)
    for i in range(len(values) - 1, -1, -1):
        left[i] = left[i] + suffix
        suffix = suffix + values[i]
    return tuple(left)


def _marginal_variance(block: Curvature, other_schur: Tensor) -> Tensor:
    schur = other_schur + _eliminate_local(block)
    return block.ii.reciprocal() + (block.gi / block.ii).square() / schur


def initial_precision(template: Tensor, prior_precision: float, coupling_precision: float) -> tuple[Tensor, Curvature]:
    """Independent ridge on every parameter and a quadratic global–local coupling."""
    if not math.isfinite(prior_precision) or prior_precision <= 0:
        raise ValueError("prior_precision must be finite and strictly positive")
    if not math.isfinite(coupling_precision) or coupling_precision < 0:
        raise ValueError("coupling_precision must be finite and nonnegative")
    anchor = torch.full_like(template, prior_precision)
    coupling = torch.full_like(template, coupling_precision)
    return anchor, Curvature(coupling, anchor + coupling, -coupling)


def gaussian_penalties(
    block: Curvature, mean: Tensor, old_mean: Tensor, old_var: Tensor,
    other_gg: Tensor, other_schur: Tensor,
) -> tuple[Tensor, Tensor]:
    """Compute the two penalties from one candidate leaf and peer aggregates."""
    if mean.shape != old_mean.shape:
        raise ValueError("Local mean vector must match the pre-task mean shape")
    new_var = _marginal_variance(block, other_schur)
    ratio = new_var / old_var
    intra = 0.5 * ((ratio - 1) - ratio.log() + (mean - old_mean).square() / old_var).sum()
    # The conditional 2 x 2 pair uses the raw global diagonal from every
    # peer. The local marginal above instead uses their Schur contributions.
    conditional_hub = other_gg + _eliminate_local(block)
    removed = (block.gi / block.ii) * block.gi
    inter = 0.5 * torch.log1p(removed / conditional_hub).sum()
    return intra, inter


@dataclass(frozen=True)
class StarPosterior:
    """Task-boundary state. All precision entries and means are length-d vectors.

    The full global diagonal is hub_prior + sum(block.gg); client i contributes
    the diagonal block block.ii and its only cross block block.gi. There are
    no direct local–local precision blocks.
    """

    hub_prior: Tensor
    blocks: tuple[Curvature, ...]
    global_mean: Tensor
    local_means: tuple[Tensor, ...]

    @classmethod
    def initialize(
        cls,
        global_model: nn.Module,
        local_models: Sequence[nn.Module],
        prior_precision: float = 1.0,
        coupling_precision: float = 0.1,
    ) -> StarPosterior:
        if not local_models or any(_layout(m) != _layout(global_model) for m in local_models):
            raise ValueError("At least one local model matching the global architecture is required")
        with torch.no_grad():
            g = flat_parameters(global_model)
            means = tuple(flat_parameters(m) for m in local_models)
            anchor, block = initial_precision(g, prior_precision, coupling_precision)
        return cls(anchor, (block,) * len(means), g, means)


class TaskPosterior:
    """Fixed pre-task reference and the latest synchronized current-task fit."""

    def __init__(self, previous: StarPosterior):
        self.previous = previous
        self._install(previous.blocks)
        self.old_variances = tuple(
            _marginal_variance(block, other)
            for block, other in zip(previous.blocks, self._other_schur)
        )

    def _install(self, blocks: tuple[Curvature, ...]) -> None:
        self._blocks = blocks
        self._other_gg = _others(self.previous.hub_prior, tuple(b.gg for b in blocks))
        self._other_schur = _others(self.previous.hub_prior, tuple(_eliminate_local(b) for b in blocks))

    def _candidate(self, client: int, curvature: Curvature) -> Curvature:
        if not 0 <= client < len(self.previous.blocks):
            raise IndexError("Client index outside task population")
        shape = self.previous.hub_prior.shape
        if any(v.shape != shape for v in (curvature.gg, curvature.ii, curvature.gi)):
            raise ValueError("Curvature vectors must match the model parameter dimension")
        return self.previous.blocks[client] + curvature

    def penalties(self, client: int, mean: Tensor, curvature: Curvature) -> tuple[Tensor, Tensor]:
        """Return KL(new marginal || pre-task marginal), I(global;local | others).

        Both scalars sum over all coordinates. The local candidate replaces
        this client's current-task estimate. Other clients use synchronized
        current-task contributions from the most recent refresh.
        """
        block = self._candidate(client, curvature)
        return gaussian_penalties(
            block, mean, self.previous.local_means[client], self.old_variances[client],
            self._other_gg[client], self._other_schur[client],
        )

    @torch.no_grad()
    def refresh(self, curvatures: Sequence[Curvature]) -> None:
        """Replace the current-task estimate, retaining earlier tasks exactly once."""
        if len(curvatures) != len(self.previous.blocks):
            raise ValueError("Provide exactly one current-task estimate per client")
        blocks = tuple(self._candidate(i, c.detached()) for i, c in enumerate(curvatures))
        self._install(blocks)

    @torch.no_grad()
    def finish(self, global_model: nn.Module, local_models: Sequence[nn.Module]) -> StarPosterior:
        """Store the latest joint precision at the task's final model parameters."""
        if len(local_models) != len(self._blocks):
            raise ValueError("Provide one final model per client")
        g = flat_parameters(global_model)
        means = tuple(flat_parameters(m) for m in local_models)
        if any(v.shape != self.previous.hub_prior.shape for v in (g, *means)):
            raise ValueError("Task-end parameter dimensions differ from the pre-task reference")
        return StarPosterior(self.previous.hub_prior, self._blocks, g, means)
