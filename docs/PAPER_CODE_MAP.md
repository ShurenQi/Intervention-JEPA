# Paper-to-Code Reference Map

Complete bidirectional index connecting the finalized TPAMI manuscript
(*"Representing and Intervening: A Theory of Dynamic Invariance in World Models"*)
to exact modules and functions in this repository.

## 1. Theory & Method (Section 2)

| Paper Element | Symbol / Concept | Code Location |
| --- | --- | --- |
| **Def. 1–2** | World state, observation, zeroth-order JEPA $\mathcal{L}^{(0)} = \mathcal{L}_{\mathrm{fit}}^{(0)} + \lambda \mathcal{L}_{\mathrm{nd}}^{(0)}$ | `src/worldrep/methods/baselines/lejepa.py` (`GlobalEppsPulley`, `GlobalSlicing`, `LeJEPALoss`) |
| **Def. 3** | Dynamic invariance (within-representation & cross-representation) | Tested across `src/worldrep/experiments/internal/` and `src/worldrep/experiments/external/` |
| **Prop. 2 & Def. 5** | Gauge-covariant shared orthogonal connection $\Gamma_g(U) = R_g U S_g$, $R_g \in \mathrm{O}(d)$ | `src/worldrep/methods/intervention.py` (`transport`, `orthogonal_fit`) |
| **Prop. 3 / Eq. (21)** | Closed-form Procrustes estimator $\widehat{R}_g = \operatorname{polar}(\widehat{C}_g)$ | `src/worldrep/methods/intervention.py:orthogonal_fit`, `src/worldrep/methods/vision/relations.py` (`OperatorMoments`, `refine_orthogonal`) |
| **Prop. 4 / Eqs. (22)–(23)** | Finite-sample learnability: normalized excess risk $e_{\mathrm{risk}}(n)$ and operator error $e_{\mathrm{op}}(n)$ | `src/worldrep/experiments/internal/analysis/measurements/estimation.py` (`estimate_rows`, `summarize`) |
| **Def. 6 & Prop. 5** | Joint objective $\mathcal{L}_{\mathrm{IJEPA}} = \mathcal{L}^{(0)} + \lambda_{\mathrm{fit}}^{(1)}\mathcal{L}_{\mathrm{fit}}^{(1)} + \lambda_{\mathrm{nd}}^{(1)}\mathcal{L}_{\mathrm{nd}}^{(1)}$ | `src/worldrep/methods/intervention.py:first_order_objective`, `src/worldrep/methods/vision/losses.py`, `src/worldrep/methods/text/losses.py` |
| **Algorithm 1** | Alternating relation update (detached $R_g$) and encoder/readout gradient step | Vision: `src/worldrep/experiments/internal/representation/training.py`; Text: `src/worldrep/experiments/external/posttraining.py` |
| **Prop. 6 & Thm. 1** | Second-order discrepancy bounds & active prediction risk $\mathcal{R}_{\mathrm{act}}$ | Action model: `src/worldrep/models/dynamics.py`; Planning: `src/worldrep/experiments/internal/decisions/planning.py` |
| **Props. 7–8 (Fig. 4)** | Cross-modal Platonic consistency via symmetry breaking ($W_\star R_{g,1} = R_{g,2} W_\star$) | Text shaping: `src/worldrep/experiments/external/posttraining.py`; Unpaired $W_\star$: `src/worldrep/experiments/external/evaluation.py:fit_map`; Synthetic verification: `examples/minimal_intervention_jepa.py` |

## 2. Core Experiments, Tables & Figures (Section 3)

| Artifact | Section | Key Metrics | Experiment Entry Point | Reporting Builder |
| --- | --- | --- | --- | --- |
| **Table 2** | 3.1.2 | Primitive $e_{\mathrm{geo}}, e_{\mathrm{pho}}$ across Passive JEPA, Fit Only, Anchor Only, Intervention JEPA | `worldrep internal representation` & `fitonly` | `reporting/internal.py:build_table2_ablation` |
| **Table 3** | 3.1.2 | Unseen 2/3-step compositionality ($e_{\mathrm{geo}}, e_{\mathrm{pho}}$) | `worldrep internal representation --action evaluate` | `reporting/internal.py:build_table3_composition` |
| **Fig. 6** | 3.1.2 | Finite-sample $e_{\mathrm{risk}}(n)$ and $e_{\mathrm{op}}(n)$ vs. sample budget $n$ | `worldrep internal estimation` | `reporting/internal.py:build_fig6_estimation` |
| **Table 5** | 3.1.3 | Counterfactual prediction across $g \to a$ and $a \to g$ pathways | `worldrep internal dynamics` | `reporting/internal.py:build_table5_counterfactual` |
| **Table 6** | 3.1.3 | Active counterfactual action selection ($\operatorname{Succ}$, $e_{\mathrm{task}}$, Eq. 40) | `worldrep internal decisions` & `composite` | `reporting/internal.py:build_table6_decisions` |
| **Table 7** | 3.2.2 | COCO unpaired FOSCTTM ($10^{-4}$) & zero-shot CIFAR-10/100, ImageNet-100 | `worldrep external fit-map` & `score-coco` | `reporting/external.py:build_table7_coco` |
| **Table 8** | 3.2.2 | Flickr30k FOSCTTM, zero-shot R@1, CIDEr, BLEU-4 | `worldrep external score-flickr` & `caption-*` | `reporting/external.py:build_table8_flickr` |
| **Table 9** | 3.2.2 | Filtered Flickr30k splits (`No "Red"/"Blue"`, `No Trained Categories`) | `worldrep external score-flickr` | `reporting/external.py:build_table9_ood` |
| **Fig. 13** | 3.2.2 | Multi-seed unpaired alignment stability (`min/Q25/mean/Q75/max` FOSCTTM) | Aggregated from Tables 7–9 runs | `reporting/external.py:build_fig13_stability` |
