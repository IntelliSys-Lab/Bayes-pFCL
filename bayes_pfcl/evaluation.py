"""Unmasked personalized accuracy and task-boundary forgetting (Eq. 26)."""

import torch
from torch.utils.data import DataLoader

from .utility import evaluation_mode


@torch.no_grad()
def accuracy(model, dataset, batch_size, device):
    correct = 0
    count = 0
    with evaluation_mode(model):
        for x, y in DataLoader(dataset, batch_size=batch_size):
            predictions = model(x.to(device)).argmax(dim=1)
            y = y.to(device)
            correct += (predictions == y).sum().item()
            count += y.numel()
    if not count:
        raise ValueError("Each client-task test partition must contain samples")
    return 100.0 * correct / count


def final_metrics(history):
    """Equation 26 with accuracy percentages at completed task boundaries."""
    if not history or not history[0]:
        raise ValueError("Expected accuracy history indexed by client, training task, evaluation task")
    tasks = len(history[0])
    final_accuracies = []
    forgetting = []
    for client in history:
        final_accuracies.extend(client[-1])
        for k in range(tasks - 1):
            best_previous = max(client[s][k] for s in range(k, tasks - 1))
            forgetting.append(best_previous - client[-1][k])
    return {
        "accuracy_percent": sum(final_accuracies) / len(final_accuracies),
        "forgetting_percentage_points": sum(forgetting) / len(forgetting) if forgetting else None,
    }
