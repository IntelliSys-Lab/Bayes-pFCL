"""Algorithm checks and two-site integration tests using the real NVFlare Simulator."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import torch

from bayes_pfcl.data import load_federated_data
from bayes_pfcl.models import build_model
from bayes_pfcl.evaluation import accuracy, final_metrics
from bayes_pfcl.server import round_allocation
from bayes_pfcl.training import main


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

    def run_toy_job(self, variant, ablate=False):
        data = load_federated_data("synthetic", seed=4, num_clients=2, num_tasks=2, classes_per_task=2)
        sites = ["site-1", "site-2"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            metrics = root / "metrics.json"
            models = root / "models.pt"
            args = [
                "--dataset", "synthetic", "--variant", variant, "--seed", "4", "--device", "cpu",
                "--num-clients", "2", "--num-tasks", "2", "--classes-per-task", "2",
                "--total-rounds", "3", "--batch-size", "64", "--fisher-samples", "1",
                "--refresh-samples", "2", "--sites", ",".join(sites), "--task-timeout", "120",
                "--workspace", str(root / "runs"), "--output", str(metrics), "--checkpoint", str(models),
            ]
            if ablate:
                args += ["--lambda-intra", "0", "--lambda-inter", "0"]
            try:
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    report = main(args)
            except RuntimeError as error:
                for log in (root / "runs").glob("*/simulator.log"):
                    self.fail(f"{error}\n{log.read_text(errors='replace')[-4000:]}")
                raise

            self.assertEqual(report["framework"], "nvflare")
            self.assertEqual(report["sites"], sites)
            self.assertEqual(report["rounds_by_task"], [2, 1])
            self.assertEqual(report, json.loads(metrics.read_text()))
            for key, value in final_metrics(report["accuracy_history_percent"]).items():
                self.assertAlmostEqual(report[key], value)
            checkpoint = torch.load(models, map_location="cpu", weights_only=True)
            self.assertEqual(checkpoint["sites"], sites)
            model = build_model(checkpoint["input_shape"], checkpoint["num_classes"], checkpoint["model"])
            model.load_state_dict(checkpoint["global_model"])
            self.assertEqual(len(checkpoint["personalized_models"]), len(sites))
            for i, state in enumerate(checkpoint["personalized_models"]):
                model.load_state_dict(state)
                scores = [accuracy(model, task, 64, "cpu") for task in data.test[i]]
                self.assertEqual(scores, report["accuracy_history_percent"][i][-1])
            return report

    def test_nvflare_dynamic_refreshes_each_round(self):
        self.assertEqual(self.run_toy_job("dynamic")["posterior_refreshes"], 3)

    def test_nvflare_static_refreshes_at_task_end(self):
        self.assertEqual(self.run_toy_job("static")["posterior_refreshes"], 2)

    def test_nvflare_unregularized_skips_refresh(self):
        self.assertEqual(self.run_toy_job("dynamic", ablate=True)["posterior_refreshes"], 0)


if __name__ == "__main__":
    unittest.main()
