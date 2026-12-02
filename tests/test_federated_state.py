import io
import unittest

import numpy as np
import torch
from torch import nn

from bayes_pfcl.federated_state import ClientPosterior, ServerPosterior, load_numpy_model, model_to_numpy
from bayes_pfcl.posterior import Curvature, StarPosterior, TaskPosterior
from bayes_pfcl.utility import flat_parameters


def wire(payload):
    """Round-trip plain arrays with object deserialization disabled."""
    stream = io.BytesIO()
    np.savez(stream, **payload)
    stream.seek(0)
    with np.load(stream, allow_pickle=False) as arrays:
        return dict(arrays)


class FederatedStateTests(unittest.TestCase):
    @staticmethod
    def model():
        model = nn.Linear(2, 2, bias=False, dtype=torch.float64)
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[0.3, -0.2], [-0.4, 0.1]]))
        return model

    def check_schedule(self, variant):
        models = [self.model() for _ in range(3)]
        global_model = self.model()
        server = ServerPosterior.initialize(global_model, len(models))
        sites = [ClientPosterior.initialize(model) for model in models]
        reference = StarPosterior.initialize(global_model, models)
        for task_index in range(2):
            all_clients = TaskPosterior(reference)
            separate = [site.begin_task(model, wire(server.context(i)), i)
                        for i, (site, model) in enumerate(zip(sites, models))]
            for round_index in range(2):
                refresh = variant == "dynamic" or round_index == 1
                summaries, curvatures = [], []
                for i, (model, task) in enumerate(zip(models, separate)):
                    context = server.context(i)
                    self.assertEqual(set(context), {"other_gg", "other_schur"})
                    task.synchronize(wire(context))
                    with torch.no_grad():
                        model.weight.add_(0.02 * (1 + i + task_index))
                    mean = flat_parameters(model)
                    g = mean + i * 0.21
                    p = 0.5 - mean
                    candidate = Curvature(g.square(), p.square(), g * p)
                    expected = all_clients.penalties(i, mean, candidate)
                    actual = task.penalties(i, mean, candidate)
                    for a, b in zip(actual, expected):
                        torch.testing.assert_close(a, b)
                        da = torch.autograd.grad(a, mean, retain_graph=True)[0]
                        db = torch.autograd.grad(b, mean, retain_graph=True)[0]
                        torch.testing.assert_close(da, db)
                    if refresh:
                        curvatures.append(candidate)
                        payload = task.refresh(candidate)
                        self.assertEqual(set(payload), {"gg", "schur"})
                        summaries.append(wire(payload))
                if refresh:
                    server.refresh(summaries)
                    all_clients.refresh(curvatures)
            reference = all_clients.finish(global_model, models)
            sites = [task.finish() for task in separate]
            for old, site in zip(reference.blocks, sites):
                for name in ("gg", "ii", "gi"):
                    torch.testing.assert_close(getattr(old, name), getattr(site.block, name))

    def test_static_and_dynamic_match_central_values_and_gradients(self):
        for variant in ("static", "dynamic"):
            with self.subTest(variant=variant):
                self.check_schedule(variant)

    def test_refresh_messages_are_independent_and_invalid_batches_are_atomic(self):
        model = self.model()
        server = ServerPosterior.initialize(model, 2)
        site = ClientPosterior.initialize(model)
        old_context = server.context(0)
        task = site.begin_task(model, old_context, 0)
        old_context["other_gg"].fill(-9)
        self.assertTrue((server.context(0)["other_gg"] > 0).all())
        u = torch.ones_like(site.block.gg)
        fisher = Curvature(u, u, u)
        first = task.refresh(fisher)
        second = task.refresh(fisher)
        for key in first:
            np.testing.assert_array_equal(first[key], second[key])
        server.refresh([first, second])
        expected_context = server.context(0)
        first["gg"].fill(-3)
        second["schur"].fill(float("nan"))
        with self.assertRaises(ValueError):
            server.refresh([first, second])
        for key, expected in expected_context.items():
            np.testing.assert_array_equal(expected, server.context(0)[key])
        torch.testing.assert_close(site.block.gg, torch.full_like(u, 0.1))
        self.assertTrue((task.finish().block.gg > 0).all())

    def test_full_model_buffers_and_invalid_model_are_atomic(self):
        model = nn.Sequential(nn.Linear(2, 3), nn.BatchNorm1d(3))
        target = nn.Sequential(nn.Linear(2, 3), nn.BatchNorm1d(3))
        model[1].num_batches_tracked.fill_(21)
        payload = wire(model_to_numpy(model))
        self.assertEqual(payload["1.num_batches_tracked"].shape, ())
        load_numpy_model(target, payload)
        for name, value in model.state_dict().items():
            torch.testing.assert_close(target.state_dict()[name], value)
        payload["0.weight"].fill(73)
        self.assertFalse((model[0].weight == 73).all().item())
        before = model_to_numpy(target)
        payload["1.running_var"][0] = float("nan")
        with self.assertRaises(ValueError):
            load_numpy_model(target, payload)
        for key in before:
            np.testing.assert_array_equal(model_to_numpy(target)[key], before[key])


if __name__ == "__main__":
    unittest.main()
