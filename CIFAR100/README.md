# CIFAR-100

Training and evaluation use the 100 fine-grained CIFAR classes and the official train/test split.

The [configuration](configs/defaults.py) uses 10 clients, 4 tasks per client, 20 classes per task, 400 total rounds. Run from the repository root.

```bash
python CIFAR100/main.py --data-root ./data --download --device cuda:0
```

Append `--variant static` to synchronize posterior curvature at task boundaries. Dynamic runs synchronize after every round. Use a distinct `--output` path for each experiment to keep its metrics. The default is `CIFAR100/dump/metrics.json`.

See the [data guide](../DATASETS.md) for the required files and the [training guide](../README.md) for model choices, regularization and metrics.
