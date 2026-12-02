# Synthetic example

This small CPU example draws train and test features independently around common class centers. It exercises the complete training and evaluation loop.

The [configuration](configs/defaults.py) uses 3 clients, 2 tasks per client, 2 classes per task, 4 total rounds. Run from the repository root.

```bash
python Toy/main.py --checkpoint Toy/dump/models.pt
```

Append `--variant static` to synchronize posterior curvature at task boundaries. Dynamic runs synchronize after every round. Use a distinct `--output` path for each experiment to keep its metrics. The default is `Toy/dump/metrics.json`.

See the [data guide](../DATASETS.md) for the required files and the [training guide](../README.md) for model choices, regularization and metrics.
