# NAS4CL: Network Architecture Search for Class-Incremental Learning

This directory contains the code of NAS4CL, developed in the SW StarLab project
("차세대 자동화 인공지능 플랫폼 구축을 위한 핵심 원천 기술 및 통합 기술 솔루션 개발").
When new classes arrive, NAS4CL searches, for every task, where to attach LoCon modules to a frozen network and how
large they should be (layer positions and rank), and selects the LoCon expert of each input with class
distributions. It extends two works of our lab to class-incremental learning:
**TAS-LoRA** (CVPR 2026) for the supernet-based structure search, and
**ProbPrompt** (ECCV 2026, this repository) for the relevance score between a query feature and distributions.

## Overview

![overview](assets/overview.png)

For every new task t (5 classes), with the ResNet-18 backbone trained on the 50 base classes kept frozen:

1. **Structure search (TAS-LoRA style).** We search the LoCon structure of task t: the subset of the last 10 conv
   layers that get a LoCon module (1,023 position sets), the rank r ∈ {2, 4, 8}, and the number of experts ∈ {1, 2, 3, 4}
   (12,276 candidates per task).
2. **LoCon expert training.** The selected LoCon expert e_t is trained on the data of task t only. Experts of
   previous tasks are frozen and excluded from the forward pass.
3. **Class distribution storage.** We store the class distribution N(μ_c, Σ_c) of every class of task t in each LoCon
   feature space. No image of previous classes is stored.

### Supernet-based structure search

![search](assets/search.png)

- **Supernet training.** All candidates share the weights of one Mixture of LoCon supernet (10 layers, rank 8,
  4 experts), trained for 40 epochs on task t. Each iteration samples one subnet and trains only that part; a rank-r
  subnet uses the first r rank components (AutoFormer-style weight entanglement). As in TAS-LoRA, a router conditioned
  on the subnet structure gives the expert weights.
- **Subnet evaluation.** A candidate inherits the supernet weights, is trained briefly, and is scored on a validation
  set split from the training data: score = accuracy − α · params (α = 0.005 per M params).
- **Evolutionary search.** 24 initial candidates, then 3 rounds of 16 children from the top-6 parents by mutation and
  crossover (72 evaluations per task). The candidate with the highest score becomes e_t.

### Expert selection with class distributions

![inference](assets/inference.png)

At test time the task of an input is unknown. A learned router tends to select the most recent expert, so we select
the expert with class distributions instead, following the relevance score of ProbPrompt:

- **Relevance score.** In each LoCon feature space, the relevance of class c is softmax(−d²(q, N(μ_c, Σ_c)) / τ),
  where d is the Mahalanobis distance between the query feature q and the class distribution. Scores are summed per task.
- **Sequential task decision.** Starting from task 0, we decide whether the input belongs to each task in turn
  (stick-breaking), pick the task with the highest probability, and classify among the classes of that task with its
  LoCon expert.
- Unlike the diagonal prompt distributions of ProbPrompt, class distributions use a full covariance with a power
  transform (x^0.25) and shrinkage, which suits the correlated GAP features of a CNN. They need no training and do
  not change after their task.

## Setup

```bash
pip install -r requirements.txt
```

ImageNet-100 uses the 100 classes listed in `data/imagenet100.txt`. Set the ImageNet root with
`data.root=/path/to/ILSVRC2012` (default: `/dataset/ILSVRC2012`). All commands run from this directory.

## Usage

Any config value can be overridden on the command line as `key=value`.

```bash
# 1) Train ResNet-18 on the 50 base classes (300 epochs)
torchrun --nproc_per_node=2 scripts/train_base.py --config configs/base50_strong.yaml

# 2) Per-task LoCon structure search, expert training and evaluation (10 tasks of 5 classes)
#    reads results/base50_strong/seed0/ckpt/best.pth; candidates run on the GPUs in search.gpus
python scripts/run_cil_search_v2.py --config configs/cil_search_v23_stick.yaml search.gpus=0,1,2,3
```

Results are written to `results/<exp_name>/seed<seed>/`. `scripts/eval_candidate_v2.py` is the worker that the
search launches for each candidate. `configs/anchors/v1_winners.jsonl` holds per-task structures from an earlier
search, which seed the initial population.

## Results

ImageNet-100, ResNet-18, 50 base classes followed by 10 tasks of 5 classes. Mean acc. is the top-1 accuracy over
all seen classes averaged over the 11 stages (task 0 included); no task id is given at test time. All methods start
from the same base network.

| Method | Type | Storage | # Params | Mean acc. (%) |
|---|---|---|---|---|
| Joint learning (upper bound) | - | all data | - | 86.54 |
| Naive fine-tuning | - | none | 0 | 14.13 |
| MoE-Adapters4CL (CVPR'24) + LoCon | Expansion | none | 3.65M | 58.53 |
| DER (CVPR'21) | Expansion | 2,000 images | 112.3M | 66.19 |
| SLCA (ICCV'23) | Feature replay | 2,000 features | 0 | 70.31 |
| IDER (ICLR'26) | Exemplar-based | 2,000 images | 0 | 72.59 |
| FeCAM (NeurIPS'23) | Exemplar-free | class statistics | 0 | 80.55 |
| Ours (router) | Expansion + Search | - | 1.04M | 76.57 |
| **Ours (class distribution)** | Expansion + Search | class statistics | 0.36M | **81.90** |

Selected structure per task (accuracy on the classes of the new task):

| Task | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| New-task acc., no LoCon | 76.4 | 76.8 | 73.6 | 76.8 | 74.0 | 77.2 | 65.2 | 59.6 | 71.2 | 65.6 |
| New-task acc., searched LoCon | 84.4 | 80.8 | 76.0 | 87.6 | 76.4 | 79.2 | 70.0 | 62.0 | 72.0 | 67.6 |
| # layers (of 10) | 8 | 7 | 6 | 6 | 4 | 4 | 9 | 5 | 6 | 6 |
| Rank | 2 | 2 | 4 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| # experts | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| Cumulative params (K) | 55 | 91 | 152 | 178 | 195 | 222 | 277 | 302 | 332 | 358 |

Expert selection, with the LoCon experts fixed and only the selection changed (measured on a separately searched
network, hence 81.85 instead of 81.90):

| Expert selection | Mean acc. (%) | Last acc. (%) |
|---|---|---|
| Router (class probabilities of the classifier head summed per task) | 76.14 | 65.72 |
| One distribution per task (full covariance) | 60.22 | 43.74 |
| Class distribution, diagonal covariance (as in ProbPrompt) | 71.01 | 58.34 |
| Class distribution, full covariance + square-root transform | 78.10 | 68.70 |
| Class distribution, full covariance + power transform (x^0.25) | 81.07 | 72.62 |
| + distributions in every LoCon space, sequential task decision | **81.85** | **74.08** |

## Acknowledgements

This work was supported by the SW StarLab program of IITP. The structure search builds on TAS-LoRA, and the expert
selection builds on ProbPrompt. LoCon follows LyCORIS (ICLR 2024), and the Mixture of LoCon baseline follows
MoE-Adapters4CL (CVPR 2024).
