# Intervention-JEPA

## 1. Paper information

**Title:** Representing and Intervening: A Theory of Dynamic Invariance in World Models  
**Authors:** Shuren Qi, Tianwei Zhang, Xiangyu Chen, Dayang Wang, and Fenglei Fan  
**Status:** Preprint  
**Keywords:** World models, representation learning, dynamic invariance, causal intervention, Platonic representation hypothesis

### Abstract

A central problem in world modeling is learning representations reflecting physical laws. Unlike pixel or 3D reconstruction, the Joint-Embedding Predictive Architecture (JEPA) predicts states in a compact latent space, yet remains confined to passive observation on the *ladder of causation*: under combinatorial change, scaling passive data cannot ensure prediction in unseen conditions. Reliable generalization hinges on **dynamic invariance**—ensuring latent rollouts preserve physical equivalence laws under change beyond fitting observed trajectories. Ascending from observation to intervention, we generalize JEPA to *Intervention JEPA*: pairing the same instance before and after controlled changes extends learning from *zeroth-order states* to reusable *first-order interventional relations*, supporting *second-order dynamic invariance*.

1. **Formalization.** We formalize dynamic invariance as pathway equivalence between physical evolution and latent rollout, unifying within-representation *compositionality*, *constancy*, and *counterfactuality* with cross-representation *Platonic consistency*.
2. **Method.** We realize first-order relations as latent operators via differential-geometric *gauge* and *connection*, yielding closed-form solvability, statistical learnability, and dual collapse prevention within a joint objective.
3. **Theory and Experiments.** We prove zeroth- and first-order learning jointly bound active prediction risk while shared interventions guarantee Platonic representation consistency via symmetry breaking. Controlled visual-world and natural image–text experiments validate composition, constancy, and counterfactual action selection, substantially outperforming standard JEPA, Next-token BERT, MPNet, and Qwen3-8B in unpaired consistency, alignment stability, scaling efficiency, and zero-shot classification, retrieval, and generation, supporting the Platonic Representation Hypothesis.

## 2. Core files and components

### Method and model definitions

| File | Description |
| --- | --- |
| `src/worldrep/methods/intervention.py` | Closed-form orthogonal connection `orthogonal_fit` / `orthogonal_relation`, nullspace completion `polar_nearest_identity`, transport `transport`, and joint objective `first_order_objective` |
| `src/worldrep/methods/baselines/lejepa.py` | Zeroth-order LeJEPA and SIGReg objective |
| `src/worldrep/methods/vision/` | Spatial correspondence, visible-region risks, and outcome-aware Cayley refinement on $\mathrm{O}(d)$ |
| `src/worldrep/methods/text/` | Sentence-level feature and category/color outcome risks |
| `src/worldrep/models/` | Vision encoder (`LeJEPAVisionEncoder`), text encoder adapters, action predictor (`ActionPredictor`), and `OutcomeHead` |

### Experiments, configs, and reporting

| File | Description |
| --- | --- |
| `examples/minimal_intervention_jepa.py` | Self-contained CPU toy example verifying $O(1/n)$ learnability, zero-shot compositionality, and cross-modal symmetry breaking |
| `src/worldrep/experiments/internal/` | Controlled visual-world track: representation ablation, compositionality, finite-sample estimation, action dynamics, and counterfactual action selection (Tables 2, 3, 5, 6; Fig. 6) |
| `src/worldrep/experiments/external/` | Natural image–text track: text JEPA pretraining, Intervention JEPA post-training, unpaired mapping, COCO/Flickr30k transfer, filtered OOD splits, and caption decoding (Tables 7–9; Fig. 13) |
| `src/worldrep/reporting/` | LaTeX (`.tex`), Markdown (`.md`), and JSON builders for core tables and figure summaries |
| `configs/` | Minimal recipes and [`configs/paper/experiments.json`](configs/paper/experiments.json) / [`configs/paper/results.example.json`](configs/paper/results.example.json) |
| `docs/` | [`docs/PAPER_CODE_MAP.md`](docs/PAPER_CODE_MAP.md) and [`docs/IMPLEMENTATION_NOTES.md`](docs/IMPLEMENTATION_NOTES.md) |

## 3. Quick start and toy example

Run all commands from the repository root after installing the package in editable mode (`pip install -e .`).

```python
import torch
import torch.nn.functional as F
from worldrep.methods import first_order_objective, orthogonal_fit, transport

u0 = torch.randn(32, 16, requires_grad=True)
ug = torch.randn(32, 16, requires_grad=True)
q = torch.nn.Linear(16, 4)
y0, yg = torch.randint(0, 4, (32,)), torch.randint(0, 4, (32,))

r_g = orthogonal_fit((ug.detach().T @ u0.detach()) / len(u0))
fit1, nd1 = first_order_objective(
    u0,
    ug,
    r_g,
    q,
    feature_error=F.mse_loss,
    outcome_error=F.cross_entropy,
    source_outcome=(y0,),
    target_outcome=(yg,),
)
pred = transport(u0, r_g)
print(pred.shape, float(fit1), float(nd1))
```

Run the self-contained CPU toy example (no external datasets required) verifying closed-form $R_g$ learnability ($e_{\mathrm{risk}}(n), e_{\mathrm{op}}(n)$), unseen compositionality, and cross-modal symmetry breaking:

```bash
python examples/minimal_intervention_jepa.py
```

## 4. Official commands

### Controlled visual world (Tables 2, 3, 5, 6; Fig. 6)

Place the 100-class ImageNet subset (`configs/data/imagenet100.txt`) under `datasets/imagenet100/` and acquire the public starting encoder ([LeJEPA ViT-S/16](https://huggingface.co/OK-AI/lejepa-vits16-pretrain-in1k)):

```bash
worldrep init --workspace "$PWD"
```

Train the representation arms (**Passive JEPA**, **Intervention JEPA**, **Anchor Only**, and **Fit Only**):

```bash
torchrun --nproc_per_node=4 -m worldrep internal representation \
  --action train --config configs/internal/representation.yaml \
  --workspace "$PWD" --output outputs/worldrep/representation --device cuda

torchrun --nproc_per_node=4 -m worldrep internal representation \
  --action train --config configs/internal/representation_anchor.yaml \
  --workspace "$PWD" --output outputs/worldrep/representation-anchor --device cuda

torchrun --nproc_per_node=4 -m worldrep internal fitonly \
  --action train --config configs/internal/fitonly.json \
  --workspace "$PWD" --output outputs/worldrep/representation-fitonly --device cuda
```

Run finite-sample operator learnability (**Fig. 6**), frozen-base action dynamics (**Table 5**), and pre-execution counterfactual action selection (**Table 6**):

```bash
worldrep internal estimation --action evaluate --base joint \
  --workspace "$PWD" --output outputs/worldrep/estimation --device cuda

worldrep internal dynamics --action train --config configs/internal/dynamics.yaml \
  --workspace "$PWD" --output outputs/worldrep/dynamics --device cuda

worldrep internal decisions --action evaluate --base joint \
  --workspace "$PWD" --output outputs/worldrep/decisions --device cuda

worldrep internal composite --action evaluate --base joint \
  --workspace "$PWD" --output outputs/worldrep/composite --device cuda
```

### Natural image–text benchmarks (Tables 7–9; Fig. 13)

Place [COCO 2014](https://cocodataset.org/#download), [Flickr30k](https://shannon.cs.illinois.edu/DenotationGraph/) (Karpathy split CSV), and [Recap-DataComp-1B](https://huggingface.co/datasets/UCSC-VLAA/Recap-DataComp-1B) text shards under `datasets/prh/`.

```bash
worldrep external prepare --config configs/external/data.json \
  --output outputs/worldrep/external/data

worldrep external pretrain --config configs/external/pretraining33.json --case seed0 \
  --output outputs/worldrep/external/pretraining33/seed0

worldrep external train --config configs/external/posttraining33.json --case seed0-first \
  --output outputs/worldrep/external/posttraining33/seed0-first --device cuda

worldrep external prepare-features --config configs/external/features.json \
  --output outputs/worldrep/external/features/first --device cuda

worldrep external fit-map --config configs/external/mapping.json \
  --output outputs/worldrep/external/maps/first/seed-734796314/map.pt

worldrep external score-coco --config configs/external/score_coco.json \
  --output outputs/worldrep/external/coco/33m-first --device cuda

worldrep external score-flickr --config configs/external/score_flickr.json \
  --output outputs/worldrep/external/flickr/33m-first --device cuda

worldrep external caption-train --config configs/external/caption.json --case first \
  --output outputs/worldrep/external/caption/first --device cuda

worldrep external caption-evaluate --config configs/external/caption_evaluate.json \
  --output outputs/worldrep/external/caption-eval/33m-first --device cuda
```

Switch `--case` across `seed0`–`seed2` / `*-zero` / `*-first`, and switch `*33.json` / `caption.json` to `*109.json` for the 109M scale. Run `worldrep external list` for all subcommands.

### Table and figure reporting

Index completed measurements following [`configs/paper/results.example.json`](configs/paper/results.example.json) and build LaTeX, Markdown, and JSON summaries for Tables 2, 3, 5–9 and Figs. 6, 13:

```bash
worldrep report --results configs/paper/results.example.json --output outputs/report
```

### Verification and tests

```bash
worldrep verify
python -m unittest discover -s tests -v
```

## 5. Environment, citation, and statements

### Environment

- Python 3.10+ with `numpy`, `PyYAML`, and `torch` for the quickstart example, reporting, and tests (`pip install -e .`).
- Full Linux + CUDA 12.8 training specifications are pinned under [`environments/README.md`](environments/README.md).

### Citation

```bibtex
@misc{qi2026representing,
  title        = {Representing and Intervening: A Theory of Dynamic Invariance in World Models},
  author       = {Qi, Shuren and Zhang, Tianwei and Chen, Xiangyu and Wang, Dayang and Fan, Fenglei},
  howpublished = {Preprint},
  year         = {2026},
  url          = {https://github.com/ShurenQi/Intervention-JEPA}
}
```

### Statements

This repository builds upon pinned third-party implementations from [LeJEPA / DINOv2](src/worldrep/vendor/), [PRH-Proof](https://github.com/galilai-group/prh-proof), [Stable Pretraining](https://github.com/galilai-group/stable-pretraining), and [Unpaired Rosetta](https://github.com/dominik-schnaus/unpaired-rosetta). Original third-party notices and licenses are retained under `src/worldrep/vendor/`.

Copyright (c) 2026 Shuren Qi, Tianwei Zhang, Xiangyu Chen, Dayang Wang, and Fenglei Fan. Released under the [MIT License](LICENSE). Third-party components remain subject to their respective notices and licenses.
