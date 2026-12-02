import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from bayes_pfcl.data import load_federated_data


class FederatedDataTests(unittest.TestCase):
    def test_seeded_schedule_and_disjoint_samples(self):
        first = load_federated_data("synthetic", seed=41, alpha=0.3)
        second = load_federated_data("synthetic", seed=41, alpha=0.3)
        self.assertEqual(first.task_classes, second.task_classes)
        for client in first.task_classes:
            labels = [label for task in client for label in task]
            self.assertEqual(len(labels), len(set(labels)))

        examples = []
        for a, b in ((first.train, second.train), (first.test, second.test)):
            split_indices = []
            split_values = set()
            for i, client in enumerate(a):
                for k, task in enumerate(client):
                    self.assertEqual(task.indices, b[i][k].indices)
                    self.assertTrue(torch.equal(task[0][0], b[i][k][0][0]))
                    self.assertEqual({int(y) for _, y in task}, set(first.task_classes[i][k]))
                    split_indices.extend(task.indices)
                    split_values.update(tuple(x.tolist()) for x, _ in task)
            self.assertCountEqual(split_indices, range(len(a[0][0].dataset)))
            examples.append(split_values)
        self.assertTrue(examples[0].isdisjoint(examples[1]))

    def test_tinyimagenet_annotations_use_training_class_indices(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "tiny-imagenet-200"
            val = root / "val"
            (val / "images").mkdir(parents=True)
            annotations = []
            # Reverse WNID order in the annotation file. Pixel intensity identifies
            # the class independently of both the filename and the returned label.
            for label, wnid in reversed(list(enumerate(("n010", "n020", "n030")))):
                folder = root / "train" / wnid / "images"
                folder.mkdir(parents=True)
                for sample in range(2):
                    image = Image.new("RGB", (64, 64), (32 * (label + 1),) * 3)
                    image.save(folder / f"{wnid}_{sample}.JPEG")
                    filename = f"val_{len(annotations)}.JPEG"
                    image.save(val / "images" / filename)
                    annotations.append(f"{filename}\t{wnid}\t0\t0\t63\t63\n")
            (val / "val_annotations.txt").write_text("".join(annotations))
            data = load_federated_data("TinyImageNet", directory, seed=5, num_clients=2,
                                       num_tasks=3, classes_per_task=1)
            self.assertEqual(data.num_classes, 3)
            for split in (data.train, data.test):
                indices = [idx for client in split for task in client for idx in task.indices]
                self.assertCountEqual(indices, range(6))
                for i, client in enumerate(split):
                    for k, task in enumerate(client):
                        x, y = task[0]
                        self.assertEqual(tuple(x.shape), (3, 64, 64))
                        self.assertEqual(x.dtype, torch.float32)
                        self.assertEqual(round(float(x[0, 0, 0]) * 255), 32 * (y + 1))
                        self.assertEqual(data.task_classes[i][k], (y,))


if __name__ == "__main__":
    unittest.main()
