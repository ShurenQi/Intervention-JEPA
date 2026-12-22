"""The shared intervention computation preserves each modality's empirical risk."""

import copy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "The formal numerical environments supply torch")
class InterventionCore(unittest.TestCase):
    def test_visual_carrier_and_global_projection_share_only_the_early_path(self):
        from worldrep.models.vision import LeJEPAVisionEncoder

        torch.manual_seed(1428)
        model = LeJEPAVisionEncoder(
            channels=12, depth=4, heads=3, projector_hidden=16,
            projector_dim=8, image_size=32, patch_size=16, carrier_layer=2,
        )
        image = torch.rand(2, 3, 32, 32)
        model.zero_embeddings(image)[:, 0].sum().backward()
        for layer in (0, 3):
            self.assertGreater(
                sum(float(p.grad.abs().sum()) for p in model.backbone.blocks[layer].parameters()
                    if p.grad is not None), 0,
            )
        self.assertTrue(any(p.grad is not None for p in model.backbone.cva_module_proj.parameters()))
        model.zero_grad(set_to_none=True)
        carrier = model(torch.randn(2, 3, 32, 32))
        self.assertEqual(carrier.shape, (2, 4, 12))
        carrier[:, 0, 0].sum().backward()
        self.assertTrue(any(p.grad is not None for p in model.backbone.blocks[0].parameters()))
        self.assertTrue(all(p.grad is None for p in model.backbone.blocks[3].parameters()))
        self.assertTrue(all(p.grad is None for p in model.backbone.cva_module_proj.parameters()))

    def test_text_objective_preserves_values_gradients_and_readout_calls(self):
        from torch import nn
        from worldrep.methods import intervention
        from worldrep.methods.text.losses import first_order_loss, outcome_loss

        torch.manual_seed(1183)
        source = torch.randn(5, 4, requires_grad=True)
        target = torch.randn(5, 4, requires_grad=True)
        R = torch.randn(4, 4, requires_grad=True)
        q = nn.Linear(4, 5)
        reference_q = copy.deepcopy(q)
        x = source.detach().clone().requires_grad_()
        y = target.detach().clone().requires_grad_()
        category, color = torch.tensor([0, 1, 2, 1, 0]), torch.tensor([0, 1, 0, 1, 1])
        transported = x @ R.detach().T
        expected_fit = (transported - y).square().mean()
        expected_nd = 0.5 * (
            outcome_loss(reference_q(x), category, color)
            + outcome_loss(reference_q(transported), category, 1 - color)
        )
        calls = []
        hook = q.register_forward_pre_hook(lambda _, args: calls.append(args[0].shape))
        try:
            with patch(
                "worldrep.methods.text.losses.first_order_objective",
                wraps=intervention.first_order_objective,
            ) as shared:
                fit, nd = first_order_loss(q, R, source, target, category, color)
            self.assertEqual(shared.call_count, 1)
            self.assertEqual(calls, [source.shape, source.shape])
        finally:
            hook.remove()
        torch.testing.assert_close(fit, expected_fit, rtol=0, atol=0)
        torch.testing.assert_close(nd, expected_nd, rtol=0, atol=0)
        (fit + 0.7 * nd).backward()
        (expected_fit + 0.7 * expected_nd).backward()
        for actual, expected in [(source.grad, x.grad), (target.grad, y.grad)]:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for actual, expected in zip(q.parameters(), reference_q.parameters()):
            torch.testing.assert_close(actual.grad, expected.grad, rtol=0, atol=0)
        self.assertIsNone(R.grad)

    def test_spatial_objective_preserves_risks_gradients_and_joint_readout(self):
        from torch import nn
        from worldrep.data.controlled.protocol import SamplingMap, centers, warp
        from worldrep.methods import intervention
        from worldrep.methods.vision.losses import first_order_terms
        from worldrep.methods.vision.objectives import outcome_sse, patch_sse

        class Encoder(nn.Module):
            patch_hw = (2, 2)

            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(3, 3)

            def forward(self, image):
                return self.linear(image.flatten(2).transpose(1, 2))

        torch.manual_seed(7381)
        encoder, q = Encoder(), nn.Linear(3, 4)
        old_encoder, old_q = copy.deepcopy(encoder), copy.deepcopy(q)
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
        R = torch.randn(2, 3, 3, requires_grad=True)
        U0, Ug = old_encoder(batch.o0), old_encoder(batch.og)
        with torch.autocast(device_type="cpu", enabled=False):
            matrices = R.detach().to(U0).index_select(0, batch.g)
            channels = torch.bmm(U0, matrices.transpose(1, 2))
        transported = warp(channels, mapping, (2, 2))
        expected_fit = patch_sse(transported, Ug, valid)
        source, endpoint = old_q(torch.cat((U0, transported), dim=0)).chunk(2, dim=0)
        expected_nd = 0.5 * (
            outcome_sse(
                source, batch.outcome0, batch.pullback.valid, batch.boxes_available
            )
            + outcome_sse(endpoint, batch.outcomeg, valid, batch.boxes_available)
        )
        calls = []
        hook = q.register_forward_pre_hook(lambda _, args: calls.append(args[0].shape))
        try:
            with patch(
                "worldrep.methods.vision.losses.first_order_objective",
                wraps=intervention.first_order_objective,
            ) as shared:
                actual = first_order_terms(encoder, q, R, batch)
            self.assertEqual(shared.call_count, 1)
            self.assertEqual(calls, [torch.Size([6, 4, 3])])
        finally:
            hook.remove()
        torch.testing.assert_close(actual["fit1"], expected_fit, rtol=0, atol=0)
        torch.testing.assert_close(actual["nd1"], expected_nd, rtol=0, atol=0)
        (actual["fit1"] + 0.3 * actual["nd1"]).backward()
        (expected_fit + 0.3 * expected_nd).backward()
        for current, previous in [(encoder, old_encoder), (q, old_q)]:
            for a, b in zip(current.parameters(), previous.parameters()):
                torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
        self.assertIsNone(R.grad)

    def test_orthogonal_fit_matches_torch_svd(self):
        from worldrep.methods.intervention import orthogonal_fit

        torch.manual_seed(726)
        C = torch.randn(4, 4, dtype=torch.float64)
        U, _, Vh = torch.linalg.svd(C)
        torch.testing.assert_close(orthogonal_fit(C), U @ Vh, rtol=0, atol=0)

    def test_visual_relation_estimator_calls_shared_orthogonal_fit(self):
        from torch import nn
        from worldrep.methods import intervention
        from worldrep.methods.vision import relations
        from worldrep.methods.vision.objectives import LossWeights

        torch.manual_seed(640)
        moments = relations.OperatorMoments(3, torch.device("cpu"))
        X, Y = torch.randn(3, 4, 3), torch.randn(3, 4, 3)
        moments.add(
            X, Y, torch.randn(3, 4, 4), torch.ones(3, 4), torch.ones(3), ["a", "b", "c"]
        )
        q = SimpleNamespace(readout=nn.Linear(3, 4))
        with patch(
            "worldrep.methods.vision.relations.orthogonal_fit",
            wraps=intervention.orthogonal_fit,
        ) as shared:
            R, _ = relations.solve_joint_relations(
                [moments], q, LossWeights(0, 0.2, 0.3), steps=0
            )
        self.assertEqual(shared.call_count, 1)
        self.assertEqual(R.shape, torch.Size([1, 3, 3]))


if __name__ == "__main__":
    unittest.main()
