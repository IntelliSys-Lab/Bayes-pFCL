"""Regression tests for the round schedule, evaluation, and training entry point."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch

from bayes_pfcl.data import load_federated_data
from bayes_pfcl.models import build_model
from bayes_pfcl.posterior import TaskPosterior
from bayes_pfcl.training import accuracy, final_metrics, main, round_allocation


class TrainingTests(unittest.TestCase):
    def test_total_rounds_are_distributed_across_tasks(self):
        self.assertEqual(round_allocation(400, 6), [67, 67, 67, 67, 66, 66])
        self.assertEqual(round_allocation(100, 4), [25] * 4)
        with self.assertRaises(ValueError):
            round_allocation(3, 4)

    def test_forgetting_uses_previous_best_and_keeps_improvements(self):
        # The first old task loses 6 points (81 -> 75), the second gains 10.
        history = [[[80.0], [81.0, 60.0], [75.0, 70.0, 100.0]]]
        result = final_metrics(history)
        self.assertEqual(result["forgetting_percentage_points"], -2.0)
        self.assertAlmostEqual(result["accuracy_percent"], 245.0 / 3)
        self.assertIsNone(final_metrics([[[80.0]]])["forgetting_percentage_points"])

    def test_cli_variants_and_ablation(self):
        data = load_federated_data("synthetic", seed=4, num_clients=2, num_tasks=2,
                                   classes_per_task=2)
        with tempfile.TemporaryDirectory() as tmp:
            cases = [("static", False, 2), ("dynamic", False, 4), ("dynamic", True, 0)]
            for variant, ablate, expected_refreshes in cases:
                with self.subTest(variant=variant, ablate=ablate):
                    run_dir = Path(tmp) / ("unregularized" if ablate else variant)
                    metrics = run_dir / "metrics.json"
                    checkpoint = run_dir / "models.pt"
                    args = [
                        "--dataset", "synthetic", "--variant", variant, "--seed", "4",
                        "--num-clients", "2", "--num-tasks", "2", "--classes-per-task", "2",
                        "--total-rounds", "4", "--batch-size", "64", "--fisher-samples", "1",
                        "--refresh-samples", "2", "--checkpoint", str(checkpoint),
                        "--output", str(metrics),
                    ]
                    if ablate:
                        args += ["--lambda-intra", "0", "--lambda-inter", "0"]
                    with patch.object(TaskPosterior, "refresh", autospec=True,
                                      side_effect=TaskPosterior.refresh) as refresh:
                        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                            result = main(args)
                    self.assertEqual(refresh.call_count, expected_refreshes)
                    self.assertEqual(result, json.loads(metrics.read_text()))
                    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
                    model = build_model(weights["input_shape"], weights["num_classes"], weights["model"])
                    model.load_state_dict(weights["global_model"])
                    self.assertEqual(len(weights["personalized_models"]), data.num_clients)
                    for i, state in enumerate(weights["personalized_models"]):
                        model.load_state_dict(state)
                        scores = [accuracy(model, task, 64, "cpu") for task in data.test[i]]
                        self.assertEqual(scores, result["accuracy_history_percent"][i][-1])


if __name__ == "__main__":
    unittest.main()
