"""Communication-round scheduling and full-model aggregation."""

import torch


def round_allocation(total, tasks):
    if tasks < 1 or total < tasks:
        raise ValueError("total rounds must cover all tasks")
    quotient, remainder = divmod(total, tasks)
    return [quotient + int(i < remainder) for i in range(tasks)]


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
