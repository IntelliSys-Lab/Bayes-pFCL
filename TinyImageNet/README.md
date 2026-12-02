# TinyImageNet

The runner reads the training images and labeled validation images of Tiny ImageNet 200. Extract the archive before starting.

The [configuration](configs/defaults.py) uses 10 clients, 6 tasks per client, 30 classes per task, 100 total rounds, 2 local epochs. Run from the repository root.

```bash
python TinyImageNet/main.py --data-root /path/to/tiny-imagenet-200 --device cuda:0
```

Append `--variant static` to synchronize posterior curvature at task boundaries. Dynamic runs synchronize after every round. Use a distinct `--output` path for each experiment to keep its metrics. The default is `TinyImageNet/dump/metrics.json`.

See the [data guide](../DATASETS.md) for the required files and the [training guide](../README.md) for model choices, regularization and metrics.
