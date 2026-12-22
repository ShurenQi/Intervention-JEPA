# Intervention-JEPA

Official minimal research repository for the IEEE TPAMI manuscript:

> **Representing and Intervening: A Theory of Dynamic Invariance in World Models**  
> Shuren Qi, Tianwei Zhang, Xiangyu Chen, Dayang Wang, and Fenglei Fan  
> Code: <https://github.com/ShurenQi/Intervention-JEPA>

This repository implements **Intervention JEPA**—extending Joint-Embedding Predictive Architectures (JEPA) from passive *zeroth-order state prediction* ($\mathcal{L}^{(0)}$) to reusable *first-order interventional connections* ($\Gamma_g(U) = R_g U S_g$, trained jointly via $\mathcal{L}_{\mathrm{fit}}^{(1)} + \mathcal{L}_{\mathrm{nd}}^{(1)}$)—and reproduces the core experimental tables and figures along both tracks of the paper:

- **Track A — Within-Representation Dynamic Invariance (Sec. 3.1):** Controlled visual-world experiments covering primitive ablations (**Table 2**), zero-shot compositionality (**Table 3**), finite-sample operator learnability (**Fig. 6**), counterfactual prediction (**Table 5**), and pre-execution active action selection (**Table 6**).
- **Track B — Cross-Representation Symmetry Breaking (Sec. 3.2):** Natural image–text benchmarks covering COCO unpaired Platonic consistency and zero-shot classification (**Table 7**), Flickr30k zero-shot retrieval and captioning (**Table 8**), filtered out-of-domain generalization (**Table 9**), and multi-seed alignment stability (**Fig. 13**).

---

## 1-Minute Quickstart (CPU, No External Datasets)

Run the standalone demonstration of the core `worldrep.methods.intervention` primitives on synthetic data (requires only Python 3.10+, `numpy`, and `torch`):

```bash
git clone https://github.com/ShurenQi/Intervention-JEPA.git
cd Intervention-JEPA
pip install -e .
python examples/minimal_intervention_jepa.py
```

The script directly invokes `orthogonal_fit`, `orthogonal_relation`, `transport`, and `first_order_objective` to verify:
1. Closed-form estimation of $R_g \in \mathrm{O}(d)$ (Proposition 3, Eq. 21) and its $O(1/n)$ decay in normalized excess fitting risk $e_{\mathrm{risk}}(n)$ and operator error $e_{\mathrm{op}}(n)$ (Proposition 4, Eqs. 22–23);
2. Zero-shot compositionality on an unseen composite pathway $R_{g_2} R_{g_1}$ (Proposition 6);
3. Cross-modal **symmetry breaking**: showing how zeroth-order state matching admits ambiguous rotations $W_\star Q$ whereas shared interventional connections $(R_{g,1}, R_{g,2})$ uniquely lock in $W_\star$ (Propositions 7–8, Fig. 4).

---

## Codebase Architecture

The package enforces strict one-way layering (`common` $\leftarrow$ `methods`/`models`/`data` $\leftarrow$ `experiments`, with an independent pure-Python `reporting` layer), statically checked by `worldrep verify`:

```text
src/worldrep/
├── methods/                       # Pure numerical core (zero dependency on runners)
│   ├── intervention.py            # orthogonal_fit, orthogonal_relation, transport, first_order_objective
│   ├── baselines/lejepa.py        # Zeroth-order LeJEPA / SIGReg objective L^(0)
│   ├── vision/                    # Spatial correspondence S_g, visible-region risks, Cayley refinement
│   └── text/                      # Sentence-level feature & category/color outcome risks
├── models/                        # Encoders (ViT-S/16, BERT), action predictor Phi_a, OutcomeHead
├── data/                          # Controlled ImageNet-100 worlds & COCO/Flickr30k/Recap text pipelines
├── experiments/
│   ├── internal/                  # Track A: representation, fitonly, estimation, dynamics, decisions, composite
│   └── external/                  # Track B: pretraining, posttraining, features, evaluation, caption
├── reporting/                     # English IEEEtran (.tex), Markdown (.md), and JSON builders
├── vendor/                        # Minimal pinned third-party subsets (hf_src, lejepa) with licenses
└── common/                        # Paths, I/O, hashing, and runtime bindings
examples/
└── minimal_intervention_jepa.py   # 1-minute self-contained CPU verification demo
configs/                           # Minimal experiment recipes & paper table/figure manifest
docs/
├── PAPER_CODE_MAP.md              # Bidirectional index: Propositions/Eqs./Tables/Figs <-> Code
└── IMPLEMENTATION_NOTES.md        # Engineering details streamlined in the main text
```

---

## Paper-to-Code Quick Map

See [`docs/PAPER_CODE_MAP.md`](docs/PAPER_CODE_MAP.md) for the full theorem/equation/figure index.

| Paper Component | Reference | Implementation |
| --- | --- | --- |
| Shared orthogonal connection $R_g \in \mathrm{O}(d)$ | Def. 5, Prop. 3, Eq. (21) | `src/worldrep/methods/intervention.py:orthogonal_fit` |
| Intervention transport $\Gamma_g(U) = R_g U S_g$ | Def. 5 | `src/worldrep/methods/intervention.py:transport` |
| Joint first-order objective $\mathcal{L}_{\mathrm{fit}}^{(1)} + \mathcal{L}_{\mathrm{nd}}^{(1)}$ | Def. 6, Alg. 1 | `src/worldrep/methods/intervention.py:first_order_objective` |
| Outcome-aware $\mathrm{O}(d)$ Cayley refinement (vision) | Alg. 1 | `src/worldrep/methods/vision/relations.py:refine_orthogonal` |
| Identity-nearest FP64 completion (text) | Sec. 3.2 | `src/worldrep/methods/intervention.py:polar_nearest_identity` |
| Tables 2–3 (Ablation & Compositionality: $e_{\mathrm{geo}}, e_{\mathrm{pho}}$) | Sec. 3.1.2 | `worldrep internal representation` / `fitonly` |
| Fig. 6 (Learnability: $e_{\mathrm{risk}}(n), e_{\mathrm{op}}(n)$) | Prop. 4, Sec. 3.1.2 | `worldrep internal estimation` |
| Tables 5–6 (Counterfactual Prediction & Active Decisions) | Thm. 1, Sec. 3.1.3 | `worldrep internal dynamics` / `decisions` / `composite` |
| Tables 7–9 & Fig. 13 (COCO, Flickr30k, Filtered OOD, Stability) | Props. 7–8, Sec. 3.2.2 | `worldrep external train` / `fit-map` / `score-coco` / `score-flickr` / `caption-*` |

---

## Full Paper Reproduction

For full-scale Linux + CUDA 12.8 reproduction, install the pinned environments described in [`environments/README.md`](environments/README.md):

```bash
# Track A environment (Python 3.10)
python3.10 -m venv .venvs/internal
.venvs/internal/bin/pip install -r environments/internal.txt
.venvs/internal/bin/pip install --no-deps -e .

# Track B environment (Python 3.12)
python3.12 -m venv .venvs/external
.venvs/external/bin/pip install -r environments/external.txt
.venvs/external/bin/pip install --no-deps -r environments/upstream.txt
.venvs/external/bin/pip install --no-deps -e .
```

### Track A: Controlled Visual World (Tables 2, 3, 5, 6 & Fig. 6)

1. Place the 100-class ImageNet subset (`configs/data/imagenet100.txt`) under `datasets/imagenet100/` and download/verify the public starting encoder ([LeJEPA ViT-S/16](https://huggingface.co/OK-AI/lejepa-vits16-pretrain-in1k)):
   ```bash
   worldrep init --workspace "$PWD"
   ```
2. Train and evaluate **Passive JEPA** (`zero`), **Intervention JEPA** (`joint`), **Anchor Only** (`anchor`), and **Fit Only** (`fitonly`) for **Tables 2–3**:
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
3. Run finite-sample operator learnability (**Fig. 6**), frozen-base action dynamics (**Table 5**), and pre-execution counterfactual action selection (**Table 6**):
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

### Track B: Cross-Modal Platonic Consistency (Tables 7–9 & Fig. 13)

1. Place [COCO 2014](https://cocodataset.org/#download), [Flickr30k](https://shannon.cs.illinois.edu/DenotationGraph/) (Karpathy split CSV), and [Recap-DataComp-1B](https://huggingface.co/datasets/UCSC-VLAA/Recap-DataComp-1B) text shards under `datasets/prh/`.
2. Prepare matched `red`/`blue` intervention pairs, pretrain/post-train text encoders, extract frozen features, fit unpaired Wasserstein–Procrustes maps $W_\star$, and evaluate COCO, Flickr30k (full & filtered OOD splits), and captioning:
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
   *(Switch `--case` across `seed0..seed2` / `*-zero` / `*-first` and switch `*33.json` / `caption.json` to `*109.json` for the 109M scale; run `worldrep external list` for all subcommands.)*

### Building Paper Tables & Figure Data

Once evaluation outputs are indexed in a `results.json` file (copy and adapt [`configs/paper/results.example.json`](configs/paper/results.example.json); see also [`configs/paper/experiments.json`](configs/paper/experiments.json)), generate English IEEEtran `.tex` tables, Markdown summaries, and JSON data for **Tables 2, 3, 5–9** and **Figs. 6, 13**:

```bash
worldrep report --results configs/paper/results.example.json --output outputs/report
```

---

## Verification & Tests

Verify package layering/imports and run the unit test suite:

```bash
worldrep verify
python -m unittest discover -s tests -v
```

---

## Implementation Notes & Acknowledgments

- **Engineering details** intentionally streamlined in the paper (4-channel visual `OutcomeHead`, gradient-norm weight calibration at `carrier_layer: 6`, FP64 `polar_nearest_identity` nullspace completion) are documented transparently in [`docs/IMPLEMENTATION_NOTES.md`](docs/IMPLEMENTATION_NOTES.md).
- **Upstream components**: This codebase builds upon pinned subsets/commits of [LeJEPA / DINOv2](src/worldrep/vendor/), [PRH-Proof](https://github.com/galilai-group/prh-proof), [Stable Pretraining](https://github.com/galilai-group/stable-pretraining), and [Unpaired Rosetta](https://github.com/dominik-schnaus/unpaired-rosetta). Original licenses are preserved in `src/worldrep/vendor/`.

---

## Citation

If you find this theory or codebase useful, please cite:

```bibtex
@article{qi2026representing,
  title   = {Representing and Intervening: A Theory of Dynamic Invariance in World Models},
  author  = {Qi, Shuren and Zhang, Tianwei and Chen, Xiangyu and Wang, Dayang and Fan, Fenglei},
  journal = {IEEE Transactions on Pattern Analysis and Machine Intelligence},
  year    = {2026}
}
```
