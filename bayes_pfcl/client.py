"""Local SGD and current-task Fisher estimates."""

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from .models import evaluation_mode
from .posterior import Curvature, empirical_fisher, flat_parameters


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
