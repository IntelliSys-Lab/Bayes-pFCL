# EMNIST Letters

Handwritten letters are remapped from the EMNIST labels 1–26 to output indices 0–25.

The [configuration](configs/defaults.py) uses 8 clients, 6 tasks per client, 4 classes per task, 400 total rounds. Run from the repository root.

```bash
python EMNIST/main.py --data-root ./data --download --device cuda:0
```

Append `--variant static` to synchronize posterior curvature at task boundaries. Dynamic runs synchronize after every round. Use a distinct `--output` path for each experiment to keep its metrics. The default is `EMNIST/dump/metrics.json`.

See the [data guide](../DATASETS.md) for the required files and the [training guide](../README.md) for model choices, regularization and metrics.
