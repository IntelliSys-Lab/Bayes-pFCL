"""Helpers shared across modules: seeding, round scheduling, model state and atomic output."""

import random
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def round_allocation(total, tasks):
    if tasks < 1 or total < tasks:
        raise ValueError("total rounds must cover all tasks")
    quotient, remainder = divmod(total, tasks)
    return [quotient + int(i < remainder) for i in range(tasks)]


def flat_parameters(model: nn.Module) -> Tensor:
    """Return the model coordinates in named_parameters order, retaining autograd."""
    return torch.cat([p.reshape(-1) for p in model.parameters()])


def cpu_state(model):
    return {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}


@contextmanager
def evaluation_mode(*models):
    modes = [model.training for model in models]
    try:
        for model in models:
            model.eval()
        yield
    finally:
        for model, mode in zip(models, modes):
            model.train(mode)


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
