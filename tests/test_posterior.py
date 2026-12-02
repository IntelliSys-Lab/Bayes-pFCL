import unittest

import torch
from torch import nn

from bayes_pfcl.posterior import Curvature, StarPosterior, TaskPosterior, empirical_fisher
from bayes_pfcl.utility import flat_parameters


def dense_precision(anchor, blocks):
    """One independent dense (global + clients) precision per coordinate."""
    size = 1 + len(blocks)
    result = anchor.new_zeros((anchor.numel(), size, size))
    result[:, 0, 0] = anchor
    for leaf, block in enumerate(blocks, start=1):
        result[:, 0, 0] += block.gg
        result[:, leaf, leaf] = block.ii
        result[:, 0, leaf] = result[:, leaf, 0] = block.gi
    return result


class PosteriorTests(unittest.TestCase):
    def setUp(self):
        def model(offset):
            net = nn.Linear(2, 2, bias=False, dtype=torch.float64)
            with torch.no_grad():
                net.weight.copy_(torch.tensor([[0.2, -0.4], [0.6, 0.3]]) + offset)
            return net.eval()

        self.global_model = model(0.0)
        self.clients = [model(offset) for offset in (0.1, 0.2, -0.3)]
        self.old = StarPosterior.initialize(self.global_model, self.clients, 0.8, 0.4)
        self.task = TaskPosterior(self.old)
        ones = torch.ones_like(self.old.hub_prior)
        self.updates = [Curvature(ones * s, ones * 2 * s, -ones * s) for s in (0.1, 0.4, 0.7)]
        self.task.refresh(self.updates)

    def test_penalties_against_dense_gaussian(self):
        # Replace the middle client's synchronized block and move its mean.
        client = 1
        ones = torch.ones_like(self.old.hub_prior)
        candidate = Curvature(0.7 * ones, 0.6 * ones, 0.3 * ones)
        shift = ones * 0.2
        intra, inter = self.task.penalties(client, self.old.local_means[client] + shift, candidate)
        updates = self.updates.copy()
        updates[client] = candidate
        blocks = [previous + update for previous, update in zip(self.old.blocks, updates)]
        old = dense_precision(self.old.hub_prior, self.old.blocks)
        new = dense_precision(self.old.hub_prior, blocks)
        idx = client + 1
        old_var = old.inverse()[:, idx, idx]
        new_var = new.inverse()[:, idx, idx]
        expected_kl = 0.5 * ((new_var + shift.square()) / old_var - 1 + (old_var / new_var).log()).sum()
        pair = new[:, [0, idx]][:, :, [0, idx]]
        expected_mi = 0.5 * (pair.diagonal(dim1=1, dim2=2).log().sum(1) - pair.logdet()).sum()
        torch.testing.assert_close(intra, expected_kl, rtol=1e-10, atol=1e-12)
        torch.testing.assert_close(inter, expected_mi, rtol=1e-10, atol=1e-12)

    def test_repeated_refresh_counts_each_task_once(self):
        self.task.refresh(self.updates)
        state = self.task.finish(self.global_model, self.clients)
        for previous, updated, delta in zip(self.old.blocks, state.blocks, self.updates):
            for name in ("gg", "ii", "gi"):
                torch.testing.assert_close(getattr(updated, name), getattr(previous, name) + getattr(delta, name))

    def test_candidate_gradients_through_empirical_fisher(self):
        model = self.clients[1]
        x = torch.tensor([[0.8, 1.0], [-1.5, 0.1], [0.4, -0.3]], dtype=torch.float64)
        y = torch.tensor([0, 1, 1])

        def penalties(differentiable):
            block = empirical_fisher(self.global_model, model, x, y, create_graph=differentiable)
            return self.task.penalties(1, flat_parameters(model), block)

        for i, name in enumerate(("intra", "inter")):
            with self.subTest(penalty=name):
                # At the old mean the KL mean-shift gradient vanishes. Any
                # nonzero derivative here must therefore come from curvature.
                gradient = torch.autograd.grad(penalties(True)[i], model.weight)[0].flatten()
                coord = gradient.abs().argmax().item()
                derivative = gradient[coord].item()
                self.assertGreater(abs(derivative), 1e-6)
                value = model.weight.view(-1)[coord]
                with torch.no_grad():
                    original = value.clone()
                    step = 1e-5
                    try:
                        value.copy_(original + step)
                        above = penalties(False)[i].item()
                        value.copy_(original - step)
                        below = penalties(False)[i].item()
                    finally:
                        value.copy_(original)
                self.assertAlmostEqual(derivative, (above - below) / (2 * step), delta=1e-8)


if __name__ == "__main__":
    unittest.main()
