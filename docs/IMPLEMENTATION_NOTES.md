# Implementation Notes

To keep the TPAMI manuscript focused on scientific mechanisms, several engineering choices are intentionally deferred to the code release. This document records those details transparently.

## 1. Row-Carrier Convention & Detached Connections
In `src/worldrep/methods/intervention.py`, patch and sentence representations $U$ are stored row-wise (`[B, M, D]` or `[B, D]`). Channel transport $\Gamma_g(U) = R_g U S_g$ therefore computes `U @ R.T` followed by optional spatial resampling `S_g`. During each encoder update step, `R` is explicitly detached (`R.detach()`) while gradients flow through both encoded endpoints `U0` and `Ug`, matching Algorithm 1.

## 2. Visual World Model (`configs/internal/representation.yaml`)
- **Carrier Layer (`carrier_layer: 6`):** Patch carriers $U$ are extracted at intermediate block 6 of the ViT-S/16 encoder (`src/worldrep/models/vision.py`), preserving spatial geometry while retaining semantic richness.
- **4-Channel Training `OutcomeHead` vs. 3-Channel Evaluation Probe:** During representation training, `OutcomeHead` (`src/worldrep/methods/vision/objectives.py`) predicts 3 linear-RGB channels plus 1 object-box occupancy channel where bounding-box annotations are available. For all reported photometric metrics ($e_{\mathrm{pho}}$, Tables 2, 3, 5, 6), a fresh **3-channel linear RGB probe** is fitted on training splits and frozen prior to evaluation.
- **Automatic Gradient-Norm Weight Calibration:** Instead of hand-tuning raw loss scales across modalities, the visual runner calibrates $(\lambda_{\mathrm{fit}}^{(1)}, \lambda_{\mathrm{nd}}^{(1)})$ at initialization so that first-order gradients match a target fraction (`initial_first_order_gradient_fraction: 0.2`) of the zeroth-order LeJEPA gradient norm.
- **Outcome-Aware Cayley Refinement:** After closed-form Procrustes SVD initialization (`orthogonal_fit`), the visual adapter (`src/worldrep/methods/vision/relations.py:refine_orthogonal`) optionally performs backtracking Cayley updates on $\mathrm{O}(d)$ to jointly align feature fitting and outcome anchoring while preserving exact orthogonality.

## 3. Cross-Modal Text Intervention (`configs/external/posttraining*.json`)
- **Identity-Nearest FP64 Nullspace Completion:** Because the calibration set of matched `red`/`blue` scenes can have fewer samples than the embedding width $d$, the empirical cross-moment $\widehat{C}_g$ may be rank-deficient. `polar_nearest_identity` (`src/worldrep/methods/intervention.py`) performs an FP64 SVD and chooses the orthogonal completion on the unobserved nullspace that minimizes $\|R_g - I_d\|_F$, ensuring well-defined, non-arbitrary behavior on unperturbed directions.
- **Frozen Visual Anchor & Unpaired Evaluation:** DINOv2 ViT-B/14 is kept strictly frozen throughout, and the cross-modal map $W_\star \in \mathrm{O}(d)$ is fitted via unpaired Wasserstein–Procrustes (`src/worldrep/experiments/external/evaluation.py:fit_map`) on disjoint COCO image and caption pools without using $R_g$.

## 4. Metric Definitions Alignment
- **Geometric error ($e_{\mathrm{geo}}$):** Variance-normalized feature squared error on the common visible patch region (`R_feature_SSE / target_spectrum.trace`).
- **Photometric error ($e_{\mathrm{pho}}$):** Linear-RGB mean squared error scaled by $10^{3}$ (`R_RGB_MSE * 1000`).
- **Statistical learnability ($e_{\mathrm{risk}}(n)$ and $e_{\mathrm{op}}(n)$):** `estimation.py` records both total held-out error and **normalized excess fitting risk** $e_{\mathrm{risk}}(n) = (\mathcal{L}_{\mathrm{fit},g}^{(1)}(\widehat{R}_g) - \mathcal{L}_{\mathrm{fit},g}^{(1)}(R_g^\circ)) / \mathrm{Var}(U_g)$ (Eq. 22) alongside **normalized operator error** $e_{\mathrm{op}}(n)$ (Eq. 23) relative to the full-pool reference $R_g^\circ$.
