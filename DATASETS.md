# Data and client tasks

Run each entry point from the repository root. The task sequence belongs to the client. Labels have one meaning across clients, tasks and evaluation splits.

| Entry point | Input | Clients | Tasks per client | Classes per task |
|---|---|---:|---:|---:|
| `python EMNIST/main.py --data-root ./data --download` | EMNIST Letters | 8 | 6 | 4 |
| `python CIFAR100/main.py --data-root ./data --download` | CIFAR-100 fine labels | 10 | 4 | 20 |
| `python TinyImageNet/main.py --data-root ./data` | Extracted Tiny ImageNet 200 | 10 | 6 | 30 |
| `python Toy/main.py` | Generated eight-dimensional Gaussian features | 3 | 2 | 2 |

The image benchmark dimensions follow Table 8. The paper leaves the exact class schedules unspecified. The seeded procedure below defines the partitions used by this implementation. Use the same seed and inputs to compare methods on identical data.

## Image datasets

EMNIST Letters and CIFAR-100 use the respective torchvision training and test sets. Supplying `--download` asks torchvision to fetch missing files. Leave it off to use an existing local copy. EMNIST labels 1 through 26 map to 0 through 25 in both splits. CIFAR-100 uses the original fine-label indices 0 through 99.

For Tiny ImageNet, place the extracted archive at `<data-root>/tiny-imagenet-200/` or point `--data-root` directly at that directory. The loader uses training images and the labeled validation split for evaluation. In the original archive it reads the following paths.

```text
tiny-imagenet-200/
  train/<wnid>/images/<training-image>.JPEG
  val/images/<validation-image>.JPEG
  val/val_annotations.txt
```

An already reorganized validation tree at `val/<wnid>/` also works. Both splits use the index of each WordNet ID in the sorted training class list. The image model receives float32 channel-first tensors scaled to [0, 1].

For each image benchmark the loader shuffles the global class list, gives each client a cyclic slice of K × C distinct classes, shuffles that slice, and groups it into K tasks of C classes. A class can occur on multiple clients. Examples of each class are divided across those eligible clients using a seeded Dirichlet draw with concentration `alpha`. The two official splits share the resulting allocation probabilities. To keep every assigned class observable on each eligible client, each split reserves one example per eligible client before allocating the rest. Every selected example occurs in exactly one client and task within its split. When requesting fewer client/task slots than there are classes, the unselected classes are omitted from the partitions.

## Site-local data

For a simulation on public data, each site reads the same benchmark source and trains and evaluates on its assigned indices. `--download` prepares torchvision data under a shared file lock. In a multi-machine deployment, set `BAYES_PFCL_DATA_ROOT` to the local benchmark path at each site.

For physically separate samples, point `BAYES_PFCL_SHARD_DIR` on each site to its own prepared directory. The equivalent job argument is `--shard-dir`. An optional `{client_index}` placeholder expands to the zero-based index assigned by the ordered site list. The executor opens only its own manifest and arrays in this mode. The following manifest describes the first of two sites with four global classes and two tasks.

```json
{"dataset":"synthetic","client_index":0,"num_clients":2,"num_classes":4,
 "input_shape":[8],"task_classes":[[2,0],[3,1]]}
```

Save it as `client.json`. Store one numeric NumPy archive `task-0.npz`, `task-1.npz`, … next to it. Each archive contains `train_x`, `train_y`, `test_x`, and `test_y`. Inputs must be finite, with shape `(examples, *input_shape)`. Label vectors must contain integer global class IDs drawn from that task's class list. Keep the model dimensions and label meanings consistent across sites. A job bundle carries the site configuration and code. Data paths are opened by the client executors.

## Programmatic access

```python
from bayes_pfcl.data import load_federated_data

data = load_federated_data("synthetic", seed=7, alpha=0.5)
client, task = 0, 0
x, y = data.train[client][task][0]
print(x.shape, y, data.task_classes[client][task])
```

The corresponding held-out dataset is `data.test[client][task]`. Both return an input tensor and a global class index. The synthetic fixture draws train and test observations independently around shared class centers and needs no external files.
