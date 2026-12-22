"""Tests for core Intervention JEPA mathematical primitives and quickstart demo."""

import importlib.util
from pathlib import Path
import unittest

import numpy as np
import torch
import torch.nn.functional as F

from worldrep.methods import (
    first_order_objective,
    orthogonal_fit,
    orthogonal_relation,
    polar_nearest_identity,
    transport,
)


class InterventionCoreTests(unittest.TestCase):
    def test_orthogonal_fit_recovers_exact_rotation(self):
        gen = torch.Generator().manual_seed(7)
        q, _ = torch.linalg.qr(torch.randn(8, 8, generator=gen))
        u0 = torch.randn(128, 8, generator=gen)
        ug = u0 @ q.T
        r_hat = orthogonal_fit(ug.T @ u0)
        self.assertTrue(torch.allclose(r_hat @ r_hat.T, torch.eye(8), atol=1e-5))
        self.assertTrue(torch.allclose(r_hat, q, atol=1e-5))

    def test_polar_nearest_identity_completes_rank_deficient_nullspace(self):
        # Cross moment only observes the first 2 coordinates of a 6D space
        angle = np.pi / 2
        block = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        cross = np.zeros((6, 6), dtype=np.float64)
        cross[:2, :2] = block
        r_hat, singular, rank = polar_nearest_identity(cross)
        self.assertEqual(rank, 2)
        self.assertTrue(np.allclose(r_hat @ r_hat.T, np.eye(6), atol=1e-10))
        self.assertTrue(np.allclose(r_hat[:2, :2], block, atol=1e-10))
        self.assertTrue(np.allclose(r_hat[2:, 2:], np.eye(4), atol=1e-10))

    def test_first_order_objective_detaches_R_and_propagates_to_both_views(self):
        gen = torch.Generator().manual_seed(11)
        u0 = torch.randn(16, 6, generator=gen, requires_grad=True)
        ug = torch.randn(16, 6, generator=gen, requires_grad=True)
        r = torch.eye(6, requires_grad=True)
        q = torch.nn.Linear(6, 3)
        y0 = torch.randint(0, 3, (16,), generator=gen)
        yg = torch.randint(0, 3, (16,), generator=gen)

        fit1, nd1 = first_order_objective(
            u0,
            ug,
            r,
            q,
            feature_error=lambda a, b: F.mse_loss(a, b),
            outcome_error=lambda logits, target: F.cross_entropy(logits, target),
            source_outcome=(y0,),
            target_outcome=(yg,),
        )
        (fit1 + nd1).backward()
        self.assertIsNotNone(u0.grad)
        self.assertIsNotNone(ug.grad)
        self.assertIsNone(r.grad)  # R_g must remain detached during encoder update

    def test_orthogonal_relation_and_transport_consistency(self):
        gen = torch.Generator().manual_seed(19)
        q, _ = torch.linalg.qr(torch.randn(10, 10, generator=gen))
        src = torch.randn(64, 10, generator=gen)
        tgt = src @ q.T
        r_hat = orthogonal_relation(src, tgt)
        pred = transport(src, r_hat)
        self.assertLess((pred - tgt).abs().max().item(), 1e-4)

    def test_minimal_quickstart_demo_passes(self):
        demo_path = (
            Path(__file__).resolve().parents[1]
            / "examples/minimal_intervention_jepa.py"
        )
        spec = importlib.util.spec_from_file_location("minimal_demo", demo_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        r1 = module.demo_within_representation(seed=0)
        r2 = module.demo_symmetry_breaking(seed=1)
        self.assertGreater(r1["e_geo_reduction_pct"], 95.0)
        self.assertLess(r2["equiv_err_true"], 1e-4)
        self.assertGreater(r2["equiv_err_ambig"], 0.5)


if __name__ == "__main__":
    unittest.main()
