# Bayes-pFCL

**Bayes-pFCL: Bayesian Personalized Federated Continual Learning**

Qingyang Yu, Yang Hua, Hao Wang (UIUC), Yue Ning, Qizhen Zhang, and Hao Wang (Stevens)

NeurIPS 2026 · [Paper](https://intellisys.haow.us/assets/pdf/qingyang-neurips2026.pdf)

A client learns a sequence of tasks while collaborating with other clients. Bayes-pFCL keeps a personalized model on each client and regularizes both how far the client's posterior moves from its pre-task state, and how strongly the local and global models depend on one another. This implementation follows Algorithm 1 and the Gaussian training surrogates in Appendix F.

![Static and dynamic Bayesian graphical models from Figure 2 of Bayes-pFCL](Figures/bayesian-models.png)

*Figure 2 from the paper. The left diagram represents the task-level model. The right diagram follows global and personalized models across communication rounds.*

## Quick start

From the repository root, create the environment and run both variants on generated data. Each command writes a separate result so the two histories can be compared.

```bash
conda env create -f environment.yml
conda activate bayes-pfcl
python Toy/main.py --variant dynamic --output Toy/dump/dynamic.json
python Toy/main.py --variant static  --output Toy/dump/static.json
```

For pip, use `python -m pip install -r requirements.txt` in an existing environment. GPU runs require a compatible PyTorch and torchvision pair. The Coder verification environment uses NVFlare 2.9.1, PyTorch 2.8.0 and torchvision 0.23.0.

## Federated execution with NVIDIA FLARE

Every benchmark launcher runs the NVFlare Simulator by default. The server waits for all configured sites in each phase. Each site keeps its personalized model, local optimizer inputs, task-start posterior and random generator. At the end of a training round it sends its model parameters and buffers for aggregation. At a curvature refresh it sends two vectors of precision summaries. The next round receives the global model and the site's aggregated posterior context. Task-boundary evaluation runs at each site and returns accuracy values. The [controller](bayes_pfcl/flare_controller.py) and [executor](bayes_pfcl/flare_executor.py) implement this exchange.

The simulator starts one persistent worker per site. CPU is the default. On a single host, `--device cuda:0` places all simulated clients on that GPU, so budget memory for concurrent client models and Fisher computations. For separate machines, set `BAYES_PFCL_DEVICE` on each client. The server aggregates on CPU. Each invocation creates a fresh run directory under `dump/nvflare/` beside the requested metrics output by default (or under `--workspace`). It contains the exported job, the simulator workspace, logs, and the server artifacts. For diagnostics use `simulator.log`. Set `--task-timeout` in seconds when a phase needs more than the default 1800 seconds.

To produce a job for a provisioned FLARE deployment, give it the identities of the clients. Their order maps to zero-based client indices. All listed sites are mandatory.

```bash
python Toy/main.py --num-clients 2 --sites site-1,site-2 \
  --export-job Toy/dump/jobs --checkpoint models.pt
```

The exported directory is `Toy/dump/jobs/bayes_pfcl_dynamic/`. It includes job metadata, component configurations and the Python sources. With NVFlare and the requirements installed on the machines, submit that directory to a provisioned system through the FLARE admin console using `submit_job`. The server writes `metrics.json` and, if requested, `models.pt` in its job run directory. The [site data guide](DATASETS.md#site-local-data) describes how to configure local inputs. See the [NVIDIA FedJob documentation](https://nvflare.readthedocs.io/en/2.9.1/programming_guide/fed_job_api.html) for deployment details.

## Benchmarks

The three image benchmarks use the task dimensions and total communication budgets in Table 8. Each directory contains its launcher, defaults, and running instructions. All benchmarks use the same training and evaluation code.

| Benchmark | Clients | Tasks per client | Classes per task | Total rounds | Local epochs |
|---|---:|---:|---:|---:|---:|
| [EMNIST Letters](EMNIST/README.md) | 8 | 6 | 4 | 400 | 1 |
| [CIFAR-100](CIFAR100/README.md) | 10 | 4 | 20 | 400 | 1 |
| [TinyImageNet](TinyImageNet/README.md) | 10 | 6 | 30 | 100 | 2 |
| [Toy](Toy/README.md) | 3 | 2 | 2 | 4 | 1 |

The image launchers default to a ResNet-18 with a small-image stem. The toy example uses an MLP. Use `--model cnn` on images for a smaller memory footprint while developing.

The paper configurations use a learning rate of 0.0001, batch size 64 and both regularization weights set to 1. A run distributes the total rounds as evenly as possible across tasks, assigning any remainder to the earliest tasks. Each client keeps a single classifier over the global labels. See the [data preparation guide](DATASETS.md) for the class schedules and Dirichlet allocation.

The [client update](bayes_pfcl/client.py), [server aggregation](bayes_pfcl/server.py) and [evaluation metrics](bayes_pfcl/evaluation.py) are shared across benchmark directories.

## Training and implementation choices

1. At the start of each task, retain the previous personalized means and joint precision as a fixed reference. Each client initializes a local round from its own last model.
2. Optimize local cross-entropy plus the weighted Gaussian KL to the pre-task **personalized marginal** and the Gaussian conditional mutual information between the global and local models given the other clients. Gradients flow through the candidate-dependent curvature.
3. Aggregate full models after local training. The default weights reflect the number of current-task examples per client. Use `--aggregation uniform` for equal weights. **Dynamic** refreshes synchronized curvature after every communication round. **Static** refreshes at the end of each task. Each refresh replaces that task's estimate, so reusing its data across rounds counts the task once in the accumulated precision.

The paper allows several curvature approximations. This implementation uses a categorical likelihood with the mean of the global and local logits and a per-example empirical Fisher. For each parameter coordinate it retains the global diagonal, each local diagonal and every matching global–local cross term. This star structure uses memory proportional to the number of clients times the parameter count. A Schur complement of the full star gives the personalized marginal variance. The conditional global–local precision block gives the inter-model log determinant. These two covariance computations are different. See [the Gaussian implementation](bayes_pfcl/posterior.py) and [the dense-matrix checks](tests/test_posterior.py).

The curvature prior uses independent unit precision on the centered parameters and a quadratic global–local coupling of 0.1 by default. Candidate curvature uses up to two examples per training minibatch. Synchronized curvature uses up to eight fixed training examples per client and task, with each task contributing its mean Fisher. The paper does not specify this likelihood, estimator or sampling budget. The implementation exposes these choices so an experiment can report them. The reported benchmark scores come from the paper. The release was checked with short training runs.

## Running and inspecting experiments

```bash
# Image benchmark with the paper's task counts and communication budget.
python CIFAR100/main.py --device cuda:0 --download --variant dynamic

# Disable each penalty separately on identical generated data.
python Toy/main.py --seed 7 --lambda-intra 0 --output Toy/dump/no-intra.json
python Toy/main.py --seed 7 --lambda-inter 0 --output Toy/dump/no-inter.json

# Save final global and personalized weights as well as metrics.
python Toy/main.py --checkpoint Toy/dump/models.pt
python -m unittest discover -s tests -v
```

The default output is `dump/metrics.json` inside the benchmark directory. `accuracy_history_percent[i][s][k]` is client `i`'s accuracy on task `k` after completing task `s`. Only learned tasks appear in each row. The final accuracy averages the last row equally over tasks and clients. Forgetting uses each old task's best earlier task-boundary accuracy minus its final accuracy, averaged equally over old tasks and clients (Eq. 26). Negative values record improvement on old tasks. The JSON also records the effective hyperparameters, site identities and devices, task labels, round allocation and the number of posterior refreshes. A checkpoint contains the final global and personalized state dictionaries, input shape and class count. Use `--help` on a launcher for the complete argument list.

## Results reported in the paper

Table 1 reports the following means (%). TCGA-BRCA appears here only as a result reported in the paper. Each accuracy averages across clients and tasks. Forgetting measures the change in accuracy on earlier tasks. TinyImageNet illustrates the trade-off because dynamic training had higher final accuracy and more forgetting.

| Dataset | Static accuracy | Static forgetting | Dynamic accuracy | Dynamic forgetting |
|---|---:|---:|---:|---:|
| EMNIST Letters | 79.34 | 3.46 | 83.01 | 3.34 |
| CIFAR-100 | 68.92 | 2.42 | 72.51 | 2.24 |
| TinyImageNet | 70.17 | 4.20 | 73.09 | 5.57 |
| TCGA-BRCA | 73.84 | 3.02 | 75.67 | 2.93 |

## Citation

```bibtex
@inproceedings{yu2026bayespfcl,
  title     = {Bayes-pFCL: Bayesian Personalized Federated Continual Learning},
  author    = {Yu, Qingyang and Hua, Yang and Wang, Hao and Ning, Yue and Zhang, Qizhen and Wang, Hao},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```
