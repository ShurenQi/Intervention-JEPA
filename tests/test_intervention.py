import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import yaml

from worldrep.data.controlled.dataset import build_protocol
from worldrep.data.controlled.protocol import RigidPrimitive, SamplingMap, centers, warp
from worldrep.data.text import verify_word_edit
from worldrep.experiments.internal.decisions.planning import (
    candidate_actions,
    public_geometry,
)
from worldrep.methods import (
    first_order_objective,
    intervention,
    orthogonal_fit,
    orthogonal_relation,
    polar_nearest_identity,
    transport,
)
from worldrep.methods.baselines.lejepa import LeJEPALoss
from worldrep.methods.text.losses import first_order_loss, outcome_loss
from worldrep.methods.vision import relations
from worldrep.methods.vision.losses import first_order_terms
from worldrep.methods.vision.objectives import LossWeights, outcome_sse, patch_sse
from worldrep.models.dynamics import ActionPredictor, pure_warp
from worldrep.models.readouts import OutcomeHead
from worldrep.models.vision import LeJEPAVisionEncoder

ROOT = Path(__file__).resolve().parents[1]


class InterventionTests(unittest.TestCase):
    def test_orthogonal_fit_recovers_exact_rotation(self):
        gen = torch.Generator().manual_seed(7)
        q, _ = torch.linalg.qr(torch.randn(8, 8, generator=gen))
        u0 = torch.randn(128, 8, generator=gen)
        ug = u0 @ q.T
        r_hat = orthogonal_fit(ug.T @ u0)
        self.assertTrue(torch.allclose(r_hat @ r_hat.T, torch.eye(8), atol=1e-5))
        self.assertTrue(torch.allclose(r_hat, q, atol=1e-5))

    def test_polar_nearest_identity_completes_rank_deficient_nullspace(self):
        angle = np.pi / 2
        block = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        cross = np.zeros((6, 6), dtype=np.float64)
        cross[:2, :2] = block
        r_hat, _, rank = polar_nearest_identity(cross)
        self.assertEqual(rank, 2)
        self.assertTrue(np.allclose(r_hat @ r_hat.T, np.eye(6), atol=1e-10))
        self.assertTrue(np.allclose(r_hat[:2, :2], block, atol=1e-10))
        self.assertTrue(np.allclose(r_hat[2:, 2:], np.eye(4), atol=1e-10))

    def test_first_order_objective_detaches_R_and_propagates_to_both_views(self):
        gen = torch.Generator().manual_seed(11)
        u0 = torch.randn(16, 6, generator=gen, requires_grad=True)
        ug = torch.randn(16, 6, generator=gen, requires_grad=True)
        r = torch.eye(6, requires_grad=True)
        q = nn.Linear(6, 3)
        y0 = torch.randint(0, 3, (16,), generator=gen)
        yg = torch.randint(0, 3, (16,), generator=gen)

        fit1, nd1 = first_order_objective(
            u0,
            ug,
            r,
            q,
            feature_error=F.mse_loss,
            outcome_error=F.cross_entropy,
            source_outcome=(y0,),
            target_outcome=(yg,),
        )
        (fit1 + nd1).backward()
        self.assertIsNotNone(u0.grad)
        self.assertIsNotNone(ug.grad)
        self.assertIsNone(r.grad)

    def test_orthogonal_relation_and_transport_consistency(self):
        gen = torch.Generator().manual_seed(19)
        q, _ = torch.linalg.qr(torch.randn(10, 10, generator=gen))
        src = torch.randn(64, 10, generator=gen)
        tgt = src @ q.T
        r_hat = orthogonal_relation(src, tgt)
        pred = transport(src, r_hat)
        self.assertLess((pred - tgt).abs().max().item(), 1e-4)

    def test_visual_carrier_and_global_projection_share_only_early_path(self):
        torch.manual_seed(1428)
        model = LeJEPAVisionEncoder(
            channels=12,
            depth=4,
            heads=3,
            projector_hidden=16,
            projector_dim=8,
            image_size=32,
            patch_size=16,
            carrier_layer=2,
        )
        image = torch.rand(2, 3, 32, 32)
        model.zero_embeddings(image)[:, 0].sum().backward()
        for layer in (0, 3):
            self.assertGreater(
                sum(
                    float(p.grad.abs().sum())
                    for p in model.backbone.blocks[layer].parameters()
                    if p.grad is not None
                ),
                0,
            )
        model.zero_grad(set_to_none=True)
        carrier = model(torch.randn(2, 3, 32, 32))
        self.assertEqual(carrier.shape, (2, 4, 12))
        carrier[:, 0, 0].sum().backward()
        self.assertTrue(any(p.grad is not None for p in model.backbone.blocks[0].parameters()))
        self.assertTrue(all(p.grad is None for p in model.backbone.blocks[3].parameters()))

    def test_text_and_spatial_adapters_match_reference_gradients(self):
        torch.manual_seed(1183)
        source = torch.randn(5, 4, requires_grad=True)
        target = torch.randn(5, 4, requires_grad=True)
        r_mat = torch.randn(4, 4, requires_grad=True)
        q = nn.Linear(4, 5)
        ref_q = copy.deepcopy(q)
        x = source.detach().clone().requires_grad_()
        y = target.detach().clone().requires_grad_()
        category, color = torch.tensor([0, 1, 2, 1, 0]), torch.tensor([0, 1, 0, 1, 1])
        transported = x @ r_mat.detach().T
        expected_fit = (transported - y).square().mean()
        expected_nd = 0.5 * (
            outcome_loss(ref_q(x), category, color)
            + outcome_loss(ref_q(transported), category, 1 - color)
        )
        fit, nd = first_order_loss(q, r_mat, source, target, category, color)
        torch.testing.assert_close(fit, expected_fit, rtol=0, atol=0)
        torch.testing.assert_close(nd, expected_nd, rtol=0, atol=0)
        (fit + 0.7 * nd).backward()
        (expected_fit + 0.7 * expected_nd).backward()
        torch.testing.assert_close(source.grad, x.grad, rtol=0, atol=0)
        torch.testing.assert_close(target.grad, y.grad, rtol=0, atol=0)
        self.assertIsNone(r_mat.grad)

        class Encoder(nn.Module):
            patch_hw = (2, 2)

            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(3, 3)

            def forward(self, image):
                return self.linear(image.flatten(2).transpose(1, 2))

        torch.manual_seed(7381)
        encoder, head = Encoder(), nn.Linear(3, 4)
        old_encoder, old_head = copy.deepcopy(encoder), copy.deepcopy(head)
        grid = centers((2, 2), torch.empty(())).unsqueeze(0).repeat(3, 1, 1, 1)
        valid = torch.tensor(
            [[1.0, 0.5, 1.0, 0.0], [0.5, 1.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]]
        )
        mapping = SamplingMap(grid, valid)
        batch = SimpleNamespace(
            o0=torch.randn(3, 3, 2, 2),
            og=torch.randn(3, 3, 2, 2),
            g=torch.tensor([0, 1, 0]),
            intervention_query=SimpleNamespace(mapping=mapping),
            pullback=SamplingMap(grid, valid.flip(1)),
            outcome0=torch.randn(3, 4, 4),
            outcomeg=torch.randn(3, 4, 4),
            boxes_available=torch.tensor([1.0, 0.0, 0.5]),
        )
        r_vis = torch.randn(2, 3, 3, requires_grad=True)
        u0, ug = old_encoder(batch.o0), old_encoder(batch.og)
        matrices = r_vis.detach().to(u0).index_select(0, batch.g)
        tr = warp(torch.bmm(u0, matrices.transpose(1, 2)), mapping, (2, 2))
        exp_fit = patch_sse(tr, ug, valid)
        src_p, end_p = old_head(torch.cat((u0, tr), dim=0)).chunk(2, dim=0)
        exp_nd = 0.5 * (
            outcome_sse(src_p, batch.outcome0, batch.pullback.valid, batch.boxes_available)
            + outcome_sse(end_p, batch.outcomeg, valid, batch.boxes_available)
        )
        actual = first_order_terms(encoder, head, r_vis, batch)
        torch.testing.assert_close(actual["fit1"], exp_fit, rtol=0, atol=0)
        torch.testing.assert_close(actual["nd1"], exp_nd, rtol=0, atol=0)
        (actual["fit1"] + 0.3 * actual["nd1"]).backward()
        (exp_fit + 0.3 * exp_nd).backward()
        self.assertIsNone(r_vis.grad)

    def test_lejepa_action_predictor_cayley_and_planning(self):
        torch.manual_seed(123)
        lejepa_loss = LeJEPALoss(slices=32, lamb=0.05, t_max=3.0, points=17)
        z = torch.randn(4, 8, 12, requires_grad=True)
        total, terms = lejepa_loss(z, n_global=2, step=1)
        total.backward()
        self.assertIsNotNone(z.grad)
        self.assertGreaterEqual(terms["fit0"].item(), 0.0)

        predictor = ActionPredictor(channels=16, patch_hw=(4, 4), heads=4, depth=2)
        src = torch.randn(2, 16, 16)
        act = torch.tensor([[0.05, -0.04], [-0.03, 0.06]])
        torch.testing.assert_close(
            predictor(src, act), pure_warp(src, act, patch_hw=(4, 4)), atol=1e-5, rtol=1e-5
        )

        head = OutcomeHead(channels=8)
        moments = relations.OperatorMoments(8, torch.device("cpu"))
        moments.add(
            torch.randn(6, 4, 8),
            torch.randn(6, 4, 8),
            torch.randn(6, 4, 4),
            torch.ones(6, 4),
            torch.ones(6),
            [str(i) for i in range(6)],
        )
        with patch(
            "worldrep.methods.vision.relations.orthogonal_fit",
            wraps=intervention.orthogonal_fit,
        ) as shared:
            r_mat, _ = relations.solve_joint_relations(
                [moments], head, LossWeights(0.0, 0.2, 0.3), steps=4
            )
        self.assertEqual(shared.call_count, 1)
        self.assertLess((r_mat[0].T @ r_mat[0] - torch.eye(8)).abs().max().item(), 1e-4)

        rep_cfg = yaml.safe_load(
            (ROOT / "configs/internal/representation.yaml").read_text(encoding="utf-8")
        )
        protocol = build_protocol(rep_cfg)
        cands = candidate_actions(protocol.action_radius, fraction=0.6)
        self.assertEqual(cands.shape, (9, 2))
        actions = cands.unsqueeze(0).repeat(2, 1, 1)
        for prim in RigidPrimitive:
            _, transported, common = public_geometry(actions, prim, protocol)
            self.assertEqual(transported.shape, (2, 9, 2))
            self.assertTrue(bool(common.any(dim=1).all()))

        span = verify_word_edit(
            "A red bus parked on the street.",
            "A blue bus parked on the street.",
            "red",
        )
        self.assertEqual(span, (2, 5))

    def test_toy_example_runs(self):
        spec = importlib.util.spec_from_file_location("toy_example", ROOT / "toy_example.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        r1 = module.demo_within_representation(seed=0)
        r2 = module.demo_symmetry_breaking(seed=1)
        self.assertGreater(r1["e_geo_reduction_pct"], 95.0)
        self.assertLess(r2["equiv_err_true"], 1e-4)
        self.assertGreater(r2["equiv_err_ambig"], 0.5)


if __name__ == "__main__":
    unittest.main()
