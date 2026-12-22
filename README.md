# Intervention-JEPA

## 1. Paper information

**Title:** Representing and Intervening: A Theory of Dynamic Invariance in World Models<br>
**Authors:** Shuren Qi, Tianwei Zhang, Xiangyu Chen, Dayang Wang, and Fenglei Fan<br>
**Status:** Preprint<br>
**Keywords:** World models, representation learning, dynamic invariance, causal intervention, Platonic representation hypothesis

### Abstract

A central scientific problem in world modeling is learning internal representations that reflect the laws of the physical world. Rather than reconstructing pixels or 3D geometry, the Joint-Embedding Predictive Architecture (JEPA) predicts world states and their evolution directly in a compact latent space. Viewed through the *ladder of causation*, however, JEPA remains confined to passive observation: when environments vary combinatorially, scaling observed data alone cannot support reliable prediction under unseen conditions.

Overcoming this limitation hinges on **dynamic invariance**—ensuring that latent rollouts preserve physical equivalence laws under change, rather than merely fitting observed trajectories. Ascending the ladder of causation from observation to intervention, we generalize JEPA to *Intervention JEPA*. By pairing conditional branches of the same instance before and after controlled changes, we extend representation learning from *zeroth-order states* to reusable *first-order interventional relations*, supporting *second-order dynamic invariance* within and across representations. Our main contributions span three levels:

1. **Modeling.** We formalize dynamic invariance as a unified principle for world-model representations that subsumes within-representation *compositionality*, *constancy*, and *counterfactuality* alongside cross-representation *Platonic consistency*.
2. **Method.** We represent first-order interventional relations as latent state-transformation operators, characterize coordinate freedom and cross-condition transport via differential-geometric *gauge* and *connection*, and formulate an Intervention JEPA realization that jointly achieves closed-form solvability, statistical learnability, and nontriviality.
3. **Properties.** We formally decompose second-order dynamic invariance, proving that zeroth-order state and first-order relation learning jointly control within-representation discrepancies and active prediction risk, while shared first-order interventions guarantee Platonic representation consistency via symmetry breaking.

Internal mechanism studies in a controlled visual world show that Intervention JEPA reliably supports unseen compositions, task constancy, and counterfactual action selection. On natural image–text benchmarks, it substantially outperforms standard JEPA, Next-token BERT, MPNet, and Qwen3-8B in unpaired cross-modal consistency and alignment stability—empirically supporting the Platonic Representation Hypothesis while delivering stronger scaling efficiency and zero-shot transfer across classification, retrieval, and generation.

## 2. Project structure

### Core method, models, and data

| Path | Description |
| --- | --- |
| `src/worldrep/methods/intervention.py` | Shared orthogonal connection, transport, and first-order objective |
| `src/worldrep/methods/baselines/lejepa.py` | Zeroth-order LeJEPA and SIGReg objective |
| `src/worldrep/methods/vision/` | Visual spatial correspondence and Cayley refinement |
| `src/worldrep/methods/text/` | Text feature and outcome objectives |
| `src/worldrep/models/` | Vision/text encoders, action predictor, and outcome head |
| `src/worldrep/data/` | Controlled visual worlds and image–text datasets |

### Execution and configuration

| Path | Description |
| --- | --- |
| `toy_example.py` | Standalone CPU example on synthetic data |
| `src/worldrep/experiments/internal/` | Controlled visual-world experiments (Tables 2, 3, 5, 6; Fig. 6) |
| `src/worldrep/experiments/external/` | Natural image–text experiments (Tables 7–9; Fig. 13) |
| `src/worldrep/reporting/` | Table and figure summary generation |
| `configs/` | Experiment configurations and summary index template |
| `environments/` | Runtime dependency specifications |
| `tests/` | Unit tests |

## 3. Quick start and toy example

Run all commands from the repository root after installing the package (`pip install -e .`).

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

Run the standalone CPU toy example to check finite-sample operator learnability, unseen compositionality, and cross-modal symmetry breaking on synthetic data:

```bash
python toy_example.py
```

## 4. Official commands

### Controlled visual world (Tables 2, 3, 5, 6; Fig. 6)

Place the 100-class ImageNet subset (`configs/data/imagenet100.txt`) under `datasets/imagenet100/`, initialize the starting encoder ([LeJEPA ViT-S/16](https://huggingface.co/OK-AI/lejepa-vits16-pretrain-in1k)), and train the joint and passive representation arms:

```bash
worldrep init --workspace "$PWD"

torchrun --nproc_per_node=4 -m worldrep internal representation \
  --action train --config configs/internal/representation.yaml \
  --workspace "$PWD" --output outputs/worldrep/representation --device cuda
```

Switch to `configs/internal/representation_anchor.yaml` for the Anchor Only ablation, or run `worldrep internal fitonly --action train --config configs/internal/fitonly.json --output outputs/worldrep/representation-fitonly --device cuda` for Fit Only. Downstream estimation, dynamics, and counterfactual action selection use the trained checkpoints:

```bash
worldrep internal estimation --action evaluate --base joint --output outputs/worldrep/estimation --device cuda
worldrep internal dynamics   --action train    --config configs/internal/dynamics.yaml --output outputs/worldrep/dynamics --device cuda
worldrep internal decisions  --action evaluate --base joint --output outputs/worldrep/decisions --device cuda
worldrep internal composite  --action evaluate --base joint --output outputs/worldrep/composite --device cuda
```

### Natural image–text benchmarks (Tables 7–9; Fig. 13)

Place [COCO 2014](https://cocodataset.org/#download), [Flickr30k](https://shannon.cs.illinois.edu/DenotationGraph/), and [Recap-DataComp-1B](https://huggingface.co/datasets/UCSC-VLAA/Recap-DataComp-1B) shards under `datasets/prh/`. Run data preparation, text JEPA pretraining, and Intervention JEPA post-training:

```bash
worldrep external prepare  --config configs/external/data.json --output outputs/worldrep/external/data
worldrep external pretrain --config configs/external/pretraining33.json --case seed0 --output outputs/worldrep/external/pretraining33/seed0
worldrep external train    --config configs/external/posttraining33.json --case seed0-first --output outputs/worldrep/external/posttraining33/seed0-first --device cuda
```

Extract frozen features, fit unpaired Wasserstein–Procrustes maps, and evaluate COCO, Flickr30k (full and filtered splits), and caption generation:

```bash
worldrep external prepare-features --config configs/external/features.json --output outputs/worldrep/external/features/first --device cuda
worldrep external fit-map          --config configs/external/mapping.json  --output outputs/worldrep/external/maps/first/seed-734796314/map.pt
worldrep external score-coco       --config configs/external/score_coco.json   --output outputs/worldrep/external/coco/33m-first --device cuda
worldrep external score-flickr     --config configs/external/score_flickr.json --output outputs/worldrep/external/flickr/33m-first --device cuda
worldrep external caption-train    --config configs/external/caption.json --case first --output outputs/worldrep/external/caption/first --device cuda
worldrep external caption-evaluate --config configs/external/caption_evaluate.json --output outputs/worldrep/external/caption-eval/33m-first --device cuda
```

Change `--case` across `seed0`–`seed2` / `*-zero` / `*-first`, and use `*109.json` for the 109M scale. To aggregate completed measurements into LaTeX, Markdown, and JSON summaries, edit [`configs/paper/results.example.json`](configs/paper/results.example.json) and run:

```bash
worldrep report --results configs/paper/results.example.json --output outputs/report
```

## 5. Environment, citation, and statements

### Environment

- Python 3.10+
- PyTorch, NumPy, and PyYAML (`pip install -e .`)
- Full Linux + CUDA 12.8 training specifications are listed in [`environments/README.md`](environments/README.md)

### Citation

```bibtex
@misc{qi2026representing,
  title  = {Representing and Intervening: A Theory of Dynamic Invariance in World Models},
  author = {Qi, Shuren and Zhang, Tianwei and Chen, Xiangyu and Wang, Dayang and Fan, Fenglei},
  year   = {2026},
  note   = {Preprint}
}
```

### Statements

We gratefully acknowledge the authors of [LeJEPA / DINOv2](src/worldrep/vendor/), [PRH-Proof](https://github.com/galilai-group/prh-proof), [Stable Pretraining](https://github.com/galilai-group/stable-pretraining), and [Unpaired Rosetta](https://github.com/dominik-schnaus/unpaired-rosetta). Original notices and licenses for bundled third-party code are retained in `src/worldrep/vendor/`.

Copyright (c) 2026 Shuren Qi, Tianwei Zhang, Xiangyu Chen, Dayang Wang, and Fenglei Fan. Released under the [MIT License](LICENSE). Third-party components remain subject to their respective notices and licenses.
