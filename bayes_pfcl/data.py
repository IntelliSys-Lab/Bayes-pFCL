"""Dataset adapters and disjoint client/task partitions for Bayes-pFCL."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Subset, TensorDataset


@dataclass
class FederatedData:
    train: list[list[Dataset]]
    test: list[list[Dataset]]
    input_shape: tuple[int, ...]
    num_classes: int
    num_clients: int
    num_tasks: int
    classes_per_task: int
    task_classes: list[list[tuple[int, ...]]]


_DEFAULTS = {
    "synthetic": (3, 2, 2),
    "emnist": (8, 6, 4),
    "cifar100": (10, 4, 20),
    "tinyimagenet": (10, 6, 30),
}


def _emnist_label(target):
    return int(target) - 1


def _tiny_data(root):
    from torchvision.datasets import ImageFolder
    from torchvision.datasets.folder import default_loader
    from torchvision.transforms import ToTensor

    base = root if (root / "train").is_dir() else root / "tiny-imagenet-200"
    if not (base / "train").is_dir() or not (base / "val").is_dir():
        raise FileNotFoundError(f"Extract tiny-imagenet-200 with train/ and val/ in {root}")
    transform = ToTensor()
    train = ImageFolder(base / "train", transform=transform, loader=default_loader)
    val = base / "val"
    if (val / "val_annotations.txt").is_file() and (val / "images").is_dir():
        samples = []
        seen = set()
        with (val / "val_annotations.txt").open() as annotations:
            for line in annotations:
                filename, label, *_ = line.split()
                path = val / "images" / filename
                if filename in seen or label not in train.class_to_idx or not path.is_file():
                    raise ValueError(f"Invalid TinyImageNet validation annotation: {filename}, {label}")
                seen.add(filename)
                samples.append((path, train.class_to_idx[label]))
        test = _LabeledImages(samples, transform, default_loader)
    else:
        test = ImageFolder(val, transform=transform, loader=default_loader)
        if test.class_to_idx != train.class_to_idx:
            raise ValueError("TinyImageNet train/val class directory names do not match")
    return train, test, train.targets, test.targets, (3, 64, 64), len(train.classes)


class _LabeledImages(Dataset):
    def __init__(self, samples, transform, loader):
        self.samples = samples
        self.targets = [label for _, label in samples]
        self.transform = transform
        self.loader = loader

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        return self.transform(self.loader(path)), label


def _vision_data(name, root, download):
    from torchvision import datasets, transforms

    if name == "tinyimagenet":
        return _tiny_data(root)
    transform = transforms.ToTensor()
    if name == "emnist":
        options = dict(split="letters", target_transform=_emnist_label)
        cls, shape, count = datasets.EMNIST, (1, 28, 28), 26
    else:
        options = {}
        cls, shape, count = datasets.CIFAR100, (3, 32, 32), 100
    train, test = [cls(root, train=flag, transform=transform, download=download, **options)
                   for flag in (True, False)]
    offset = int(name == "emnist")
    return (train, test, np.asarray(train.targets) - offset, np.asarray(test.targets) - offset,
            shape, count)


def _synthetic_data(seed, num_clients, count):
    generator = torch.Generator().manual_seed(seed)
    dimension = 8
    centers = torch.randn(count, dimension, generator=generator) * 2

    def draw(per_class):
        labels = torch.arange(count).repeat_interleave(per_class)
        noise = torch.randn(len(labels), dimension, generator=generator)
        return TensorDataset(centers[labels] + noise, labels), labels.numpy()

    train, train_y = draw(max(24, 12 * num_clients))
    test, test_y = draw(max(12, 6 * num_clients))
    return train, test, train_y, test_y, (dimension,), count


def _class_schedule(rng, count, clients, tasks, per_task):
    needed = tasks * per_task
    if needed > count:
        raise ValueError(f"{tasks} disjoint tasks of {per_task} classes need {needed} classes; found {count}")
    # One cyclic permutation distributes class coverage across clients. Shuffle within
    # each client's allotment so shared classes can occur at different task positions.
    order = rng.permutation(count)
    schedules = []
    for client in range(clients):
        selected = np.take(order, np.arange(client * needed, (client + 1) * needed), mode="wrap")
        rng.shuffle(selected)
        schedules.append([tuple(map(int, group)) for group in selected.reshape(tasks, per_task)])
    return schedules


def _split_indices(rng, indices, probabilities):
    # Reserve one example per eligible client before distributing the remaining examples.
    cells = len(probabilities)
    if len(indices) < cells:
        raise ValueError(f"Only {len(indices)} examples of one class for {cells} client/task cells")
    counts = 1 + rng.multinomial(len(indices) - cells, probabilities)
    values = rng.permutation(indices)
    return np.split(values, np.cumsum(counts)[:-1])


def _partition(rng, train_y, test_y, schedule, alpha):
    clients, tasks = len(schedule), len(schedule[0])
    train = [[[] for _ in range(tasks)] for _ in range(clients)]
    test = [[[] for _ in range(tasks)] for _ in range(clients)]
    eligible = {}
    for i, client in enumerate(schedule):
        for k, labels in enumerate(client):
            for label in labels:
                eligible.setdefault(label, []).append((i, k))
    for label, cells in sorted(eligible.items()):
        # Normalize gamma draws; for extremely small alpha all draws can underflow.
        weights = rng.gamma(alpha, 1.0, size=len(cells))
        if weights.max() == 0:
            weights[rng.integers(len(cells))] = 1
        weights /= weights.max()
        probabilities = weights / weights.sum()
        for y, result in ((train_y, train), (test_y, test)):
            groups = _split_indices(rng, np.flatnonzero(y == label), probabilities)
            for (i, k), group in zip(cells, groups):
                result[i][k].extend(group.tolist())
    return train, test


def _subsets(dataset, groups):
    result = []
    for i, client in enumerate(groups):
        tasks = []
        for k, indices in enumerate(client):
            if not indices:
                raise ValueError(f"Client {i}, task {k} has an empty split; revise the split or reduce N or K")
            tasks.append(Subset(dataset, indices))
        result.append(tasks)
    return result


def load_federated_data(name, root="data", *, seed=0, num_clients=None, num_tasks=None,
                        classes_per_task=None, alpha=1.0, download=False) -> FederatedData:
    """Load reproducible, sample-disjoint train/test client-task datasets; see DATASETS.md."""
    key = name.lower().replace("-", "").replace("_", "")
    key = {"emnistletters": "emnist", "tinyimagenet200": "tinyimagenet"}.get(key, key)
    if key not in _DEFAULTS:
        raise ValueError(f"Unknown dataset {name!r}; choices: {', '.join(_DEFAULTS)}")
    clients, tasks, per_task = [d if value is None else value for d, value in
                                zip(_DEFAULTS[key], (num_clients, num_tasks, classes_per_task))]
    if not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in (clients, tasks, per_task)):
        raise ValueError("num_clients, num_tasks and classes_per_task must be positive integers")
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be positive and finite")
    rng = np.random.default_rng(seed)
    root = Path(root).expanduser()
    if key == "synthetic":
        train, test, tr_y, te_y, shape, count = _synthetic_data(seed, clients, tasks * per_task)
    else:
        train, test, tr_y, te_y, shape, count = _vision_data(key, root, download)
    schedule = _class_schedule(rng, count, clients, tasks, per_task)
    tr, te = _partition(rng, np.asarray(tr_y), np.asarray(te_y), schedule, alpha)
    return FederatedData(_subsets(train, tr), _subsets(test, te), shape, count,
                         clients, tasks, per_task, schedule)
