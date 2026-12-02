# Bayes-pFCL: Bayesian Personalized Federated Continual Learning

Qingyang Yu, Yang Hua, Hao Wang (UIUC), Yue Ning, Qizhen Zhang, and Hao Wang (Stevens)<br>
*Advances in Neural Information Processing Systems (NeurIPS), 2026*<br>
[[Paper](https://ryougish1k1.github.io/assets/pdf/bayes-pfcl.pdf)] · [[OpenReview](https://openreview.net/forum?id=qV1obunXod)] · [[NeurIPS](https://neurips.cc/virtual/2026/poster/149379)] · [[Poster](https://ryougish1k1.github.io/assets/pdf/bayes-pfcl-poster.pdf)] · [[Slides](https://ryougish1k1.github.io/assets/pdf/bayes-pfcl-slides.pdf)] · [[Talk](https://recorder-v3.slideslive.com/?share=115310&s=aad0aa9e-e356-4950-b63e-43cb1c46eb45)]

## Updates

- **December 2, 2026** — Added NVIDIA FLARE Collab API training and job export for both Bayes-pFCL variants.
- **September 24, 2026** — Bayes-pFCL was accepted at NeurIPS 2026.

## Outline for This README

- [Brief Introduction](#brief-introduction)
- [Method Overview](#method-overview)
- [Benchmark Suite](#benchmark-suite)
- [Environment Installation](#environment-installation)
- [Code for Different Benchmarks](#code-for-different-benchmarks)
- [Running Experiments](#running-experiments)
- [Experimental Results](#experimental-results)
- [Reference](#reference)

## Brief Introduction

In personalized federated continual learning, each client learns its own sequence of tasks while collaborating through a shared global model. Bayes-pFCL addresses two questions at each update. How much should a client change what it learned on earlier tasks? How strongly should it depend on the global model when other clients see different data? The method expresses both as regularization terms in a Bayesian model. This repository implements the static and dynamic versions in NVIDIA FLARE.

## Method Overview

<p align="center">
  <img src="Figures/bayesian-models.png" width="82%" alt="Figure 2. The static model links global and client parameters across tasks. The dynamic model also tracks them across communication rounds.">
</p>

**Local update.** Each client starts a round from its latest personalized model. It minimizes cross-entropy plus two penalties. A Gaussian KL divergence measures how far its personalized posterior moves from the marginal posterior saved at the start of the task. Conditional mutual information measures dependence between its parameters and the global parameters given the other clients' parameters.

**Server update.** The server aggregates full model updates after every round, weighting each client by its number of current-task examples. Use `--aggregation uniform` for equal weights. The two variants in Figure 2 differ in when they refresh the shared posterior curvature. **Static** refreshes at the end of each task. **Dynamic** refreshes after each communication round. Each refresh replaces the current task's estimate, so repeated rounds count that task once.

<details>
<summary>Gaussian approximation used in this implementation</summary>

Algorithm 1 and Appendix F describe the training procedure and its Gaussian surrogates. This implementation averages the global and local logits for the categorical likelihood and estimates curvature with a per-example empirical Fisher. For each parameter coordinate it retains the global diagonal, each client diagonal and the matching global–client cross terms. A Schur complement gives the personalized marginal variance for the KL penalty. The conditional global–client precision block gives the log determinant for the mutual information penalty. Gradients flow through the candidate curvature during local training.

The prior uses unit precision on centered parameters and a global–client coupling of 0.1. By default, candidate curvature uses up to two examples per minibatch. Synchronized refreshes use up to eight fixed training examples per client and task. Command-line flags control the prior precisions and the two sampling budgets. See the [posterior implementation](bayes_pfcl/posterior.py) and [its dense-matrix checks](tests/test_posterior.py).

</details>

## Benchmark Suite

The three image benchmarks follow the task dimensions and total communication budgets in Table 8 of the paper. **Toy** generates eight-dimensional Gaussian features for a small CPU run and requires no download.

| Benchmark | Input | Clients | Tasks per client | Classes per task | Total rounds | Local epochs |
|---|---|---:|---:|---:|---:|---:|
| [EMNIST Letters](EMNIST/README.md) | Handwritten letters | 8 | 6 | 4 | 400 | 1 |
| [CIFAR-100](CIFAR100/README.md) | Images with fine labels | 10 | 4 | 20 | 400 | 1 |
| [TinyImageNet](TinyImageNet/README.md) | Tiny ImageNet 200 images | 10 | 6 | 30 | 100 | 2 |
| [Toy](Toy/README.md) | Synthetic Gaussian features | 3 | 2 | 2 | 4 | 1 |

Image runs use ResNet-18 with a small-image stem, batch size 64, learning rate 0.0001 and both regularization weights set to 1. Toy uses an MLP. Rounds are split evenly across tasks, with any remainder assigned to the earliest tasks. Each client uses one classifier over the global labels. The [data guide](DATASETS.md) describes downloads, seeded class schedules and Dirichlet allocation.

## Environment Installation

From the repository root, create and activate the Conda environment.

```bash
conda env create -f environment.yml
conda activate bayes-pfcl
```

For an existing Python environment, run `python -m pip install -r requirements.txt`. This release uses NVIDIA FLARE 2.9.1 and was tested with PyTorch 2.8.0 and torchvision 0.23.0. For GPU runs, install the PyTorch and torchvision builds for your CUDA runtime.

## Code for Different Benchmarks

Each benchmark has a launcher and a file containing its defaults. All four launchers run the same federated training code.

| Benchmark | Launcher | Defaults |
|---|---|---|
| EMNIST Letters | [EMNIST/main.py](EMNIST/main.py) | [EMNIST/configs/defaults.py](EMNIST/configs/defaults.py) |
| CIFAR-100 | [CIFAR100/main.py](CIFAR100/main.py) | [CIFAR100/configs/defaults.py](CIFAR100/configs/defaults.py) |
| TinyImageNet | [TinyImageNet/main.py](TinyImageNet/main.py) | [TinyImageNet/configs/defaults.py](TinyImageNet/configs/defaults.py) |
| Toy | [Toy/main.py](Toy/main.py) | [Toy/configs/defaults.py](Toy/configs/defaults.py) |

Training runs on the NVIDIA FLARE Collab API. The [job recipe](bayes_pfcl/job.py) pairs a [server workflow](bayes_pfcl/server.py) with a [client](bayes_pfcl/client.py) at each site. The server calls the `initialize`, `train`, `refresh` and `evaluate` methods that each client publishes. Clients train and evaluate locally. They return model updates after training, precision summaries at curvature refreshes, and accuracy values at task boundaries. The same two files contain the local objective and the aggregation rule. See also the [federated posterior state](bayes_pfcl/federated_state.py).

## Running Experiments

**Compare the variants on CPU.** Run both on the same generated data and write each result to a separate file.

```bash
python Toy/main.py --variant static --seed 7 --output Toy/dump/static.json
python Toy/main.py --variant dynamic --seed 7 --output Toy/dump/dynamic.json
```

**Run an image benchmark.** EMNIST Letters and CIFAR-100 support torchvision downloads. TinyImageNet reads an extracted dataset from the supplied path. Add `--model cnn` to use a smaller image model.

```bash
python EMNIST/main.py --device cuda:0 --download --variant dynamic
python CIFAR100/main.py --device cuda:0 --download --variant dynamic
python TinyImageNet/main.py --device cuda:0 --data-root ./data/tiny-imagenet-200 --variant dynamic
```

**Run ablations and save models.** Set one penalty weight to zero at a time. An optional checkpoint contains the final global and personalized state dictionaries, input shape and class count.

```bash
python Toy/main.py --seed 7 --lambda-intra 0 --output Toy/dump/no-intra.json
python Toy/main.py --seed 7 --lambda-inter 0 --output Toy/dump/no-inter.json
python Toy/main.py --checkpoint Toy/dump/models.pt
python -m unittest discover -s tests -v
```

**Inspect a simulator run.** Each launcher starts the NVIDIA FLARE Simulator with a persistent worker per site. CPU is the default. With `--device cuda:0`, all simulated clients share that GPU and the server aggregates on CPU. Each invocation creates a fresh `nvflare/run-*/` directory beside the requested metrics file. It contains the run settings, the exported job, the simulator workspace and `simulator.log`. Use `--workspace` to choose another parent directory or `--task-timeout` to change the default 1,800-second limit on each call to a site. Run a launcher with `--help` for all options.

**Export a job for provisioned sites.** Supply client identities in client-index order. The job deploys to exactly these sites and all of them must participate. The Collab API is a technical preview, so every site must run NVIDIA FLARE 2.9.0 or later and authorize the submitter's custom code. Set `BAYES_PFCL_DEVICE` on each client to select its device. Use `BAYES_PFCL_DATA_ROOT` for a local benchmark copy or `BAYES_PFCL_SHARD_DIR` for individually prepared site data. See the [site-local data guide](DATASETS.md#site-local-data).

```bash
python Toy/main.py --num-clients 2 --sites site-1,site-2 --export-job Toy/dump/jobs --checkpoint models.pt
```

Submit the exported `Toy/dump/jobs/bayes_pfcl_dynamic/` directory with `submit_job` in the FLARE admin console. The deployed server writes `metrics.json` and the requested `models.pt` in its job run directory. See the [NVIDIA FLARE Collab API guide](https://nvflare.readthedocs.io/en/2.9.1/user_guide/data_scientist_guide/collab_api.html).

## Experimental Results

Table 1 of the paper reports the means below. Accuracy is the final personalized accuracy averaged equally over clients and tasks. Forgetting is the mean drop in accuracy on earlier tasks, measured in percentage points. The TCGA-BRCA row reproduces the paper's aggregate results. The repository distributes runnable examples for the datasets in the [benchmark suite](#benchmark-suite).

| Dataset | Static accuracy (%) | Static forgetting (pp) | Dynamic accuracy (%) | Dynamic forgetting (pp) |
|---|---:|---:|---:|---:|
| EMNIST Letters | 79.34 | 3.46 | 83.01 | 3.34 |
| CIFAR-100 | 68.92 | 2.42 | 72.51 | 2.24 |
| TinyImageNet | 70.17 | 4.20 | 73.09 | 5.57 |
| TCGA-BRCA | 73.84 | 3.02 | 75.67 | 2.93 |

For a local run, the default output is `<benchmark>/dump/metrics.json`. The field `accuracy_history_percent[i][s][k]` is client `i`'s accuracy on task `k` after completing task `s`, evaluated over the full label space. Each row contains the tasks learned so far. For each old task, forgetting uses the best accuracy at an earlier task boundary minus its final accuracy (Eq. 26). Negative values indicate improvement. The JSON also records hyperparameters, site identities and devices, class schedules, rounds per task and the number of posterior refreshes. See the [metric implementation](bayes_pfcl/evaluation.py).

## Reference

```bibtex
@inproceedings{yu2026bayespfcl,
  title     = {Bayes-pFCL: Bayesian Personalized Federated Continual Learning},
  author    = {Yu, Qingyang and Hua, Yang and Wang, Hao and Ning, Yue and Zhang, Qizhen and Wang, Hao},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```
