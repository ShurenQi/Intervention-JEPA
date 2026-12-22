"""Substantive reproducibility, cross-module schema, and real pipeline tests."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import torch

from worldrep.data.controlled.protocol import SamplingMap, centers
from worldrep.data.records import evaluation_groups
from worldrep.experiments.external.evaluation import score as score_flickr_groups
from worldrep.methods.baselines.lejepa import LeJEPALoss
from worldrep.methods.vision.losses import first_order_terms
from worldrep.methods.vision.objectives import LossWeights
from worldrep.methods.vision.relations import OperatorMoments, solve_joint_relations
from worldrep.models.readouts import OutcomeHead
from worldrep.models.vision import LeJEPAVisionEncoder
from worldrep.reporting.cli import build as build_report
from worldrep.reporting.external import OOD_GROUPS

ROOT = Path(__file__).resolve().parents[1]


def _run_mini_algorithm1(seed):
    """Execute 3 alternating steps of Algorithm 1 on a miniature ViT encoder."""
    torch.manual_seed(seed)
    model = LeJEPAVisionEncoder(
        channels=24,
        depth=4,
        heads=4,
        projector_hidden=32,
        projector_dim=16,
        image_size=32,
        patch_size=16,
        carrier_layer=2,
    )
    head = OutcomeHead(24)
    lejepa = LeJEPALoss(slices=32, lamb=0.05, t_max=3.0, points=17)
    opt = torch.optim.AdamW(
        [*model.parameters(), *head.parameters()], lr=1e-3, weight_decay=0.0
    )

    grid = centers((2, 2), torch.empty(())).unsqueeze(0).repeat(4, 1, 1, 1)
    valid = torch.ones(4, 4)
    mapping = SamplingMap(grid, valid)
    weights = LossWeights(1.0, 0.2, 0.1)

    gen = torch.Generator().manual_seed(seed + 100)
    losses = []
    relations = None
    for step in range(3):
        o0 = torch.randn(4, 3, 32, 32, generator=gen)
        og = torch.randn(4, 3, 32, 32, generator=gen)
        views = [torch.randn(4, 3, 32, 32, generator=gen) for _ in range(3)]
        outcome0 = torch.randn(4, 4, 4, generator=gen)
        outcomeg = torch.randn(4, 4, 4, generator=gen)
        g_ids = torch.tensor([0, 1, 0, 1], dtype=torch.long)

        # Step A of Algorithm 1: Closed-form R_g + Cayley refinement (detached)
        with torch.no_grad():
            u0_cal, ug_cal = model(o0), model(og)
            moments = []
            for prim in (0, 1):
                m = OperatorMoments(24, torch.device("cpu"))
                idx = (g_ids == prim).nonzero().flatten()
                m.add(
                    u0_cal[idx],
                    ug_cal[idx],
                    outcomeg[idx],
                    valid[idx],
                    torch.ones(len(idx)),
                    [f"{step}_{int(i)}" for i in idx],
                )
                moments.append(m)
            relations, _ = solve_joint_relations(moments, head, weights, steps=2)

        # Step B of Algorithm 1: Joint L^(0) + L_fit^(1) + L_nd^(1) gradient step
        opt.zero_grad(set_to_none=True)
        z = torch.stack([model.zero_embeddings(v) for v in views], dim=0)
        l0, _ = lejepa(z, n_global=2, step=step)
        batch = SimpleNamespace(
            o0=o0,
            og=og,
            g=g_ids,
            intervention_query=SimpleNamespace(mapping=mapping),
            pullback=mapping,
            outcome0=outcome0,
            outcomeg=outcomeg,
            boxes_available=torch.ones(4),
        )
        terms = first_order_terms(model, head, relations, batch)
        loss = l0 + weights.fit1 * terms["fit1"] + weights.nd1 * terms["nd1"]
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    return model.state_dict(), head.state_dict(), relations, losses


class ReproducibilityTests(unittest.TestCase):
    def test_algorithm1_mini_training_is_deterministic_and_checkpoint_recoverable(self):
        m1, h1, r1, l1 = _run_mini_algorithm1(seed=2026)
        m2, h2, r2, l2 = _run_mini_algorithm1(seed=2026)
        self.assertEqual(l1, l2)
        torch.testing.assert_close(r1, r2, atol=0.0, rtol=0.0)
        for key in m1:
            torch.testing.assert_close(m1[key], m2[key], atol=0.0, rtol=0.0)
        for key in h1:
            torch.testing.assert_close(h1[key], h2[key], atol=0.0, rtol=0.0)

        # Verify orthogonality of learned R_g and exact checkpoint save/reload
        for g in range(r1.shape[0]):
            err = (r1[g].T @ r1[g] - torch.eye(24)).abs().max().item()
            self.assertLess(err, 1e-4)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "checkpoint.pt"
            torch.save({"model": m1, "head": h1, "relations": r1}, ckpt)
            reloaded = torch.load(ckpt, map_location="cpu", weights_only=True)
            model_a = LeJEPAVisionEncoder(
                channels=24, depth=4, heads=4, projector_hidden=32,
                projector_dim=16, image_size=32, patch_size=16, carrier_layer=2,
            ).eval()
            model_a.load_state_dict(reloaded["model"], strict=True)
            probe = torch.randn(2, 3, 32, 32)
            with torch.no_grad():
                out = model_a(probe)
            self.assertEqual(out.shape, (2, 4, 24))
            self.assertTrue(torch.isfinite(out).all())

    def test_flickr_evaluation_groups_to_score_to_table9_schema_contract(self):
        """Real evaluation_groups -> score() -> reporting Table 9 & Fig. 13 end-to-end."""
        photo_ids = [101, 102, 103, 104, 105, 106]
        captions = [
            ["A red bus drives past."],
            ["A blue car waits outside."],
            ["A dog runs in a grassy park."],
            ["A surfer rides a big ocean wave."],
            ["A mountain peak at sunset."],
            ["A red train crosses a bridge."],
        ]
        categories = {"bus": ("bus",), "car": ("car",), "train": ("train",)}
        groups = evaluation_groups(photo_ids, captions, shared={106}, categories=categories)

        # Schema contract: every Table 9 / Fig. 13 key in reporting MUST exist in evaluation_groups
        for key, _ in OOD_GROUPS:
            self.assertIn(key, groups)

        # Run real score() from external/evaluation.py with an exact identity mapping
        class IdentityMap:
            @staticmethod
            def similarity(x, y):
                return x @ y.T

        torch.manual_seed(5)
        x = torch.nn.functional.normalize(torch.randn(6, 16), dim=-1)
        y = x.clone()
        scored = score_flickr_groups(torch, IdentityMap(), x, y, groups)
        for key, _ in OOD_GROUPS:
            self.assertAlmostEqual(scored[key]["foscttm"], 0.0, places=6)
            self.assertAlmostEqual(scored[key]["r1"], 1.0, places=6)

        # Feed real scored output through worldrep report subprocess
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            flickr_summary = tdir / "flickr_summary.json"
            flickr_summary.write_text(
                json.dumps(
                    {
                        "state": "completed",
                        "runs": [
                            {"solver_seed": 1, "scores": scored},
                            {"solver_seed": 2, "scores": scored},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            results_json = tdir / "results.json"
            results_json.write_text(
                json.dumps(
                    {
                        "external": {
                            "references": str(ROOT / "configs/data/references.json"),
                            "flickr": {"33M:first": str(flickr_summary)},
                        }
                    }
                ),
                encoding="utf-8",
            )
            out_dir = tdir / "report"
            env = dict(os.environ)
            env["PYTHONPATH"] = str(ROOT / "src")
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "worldrep",
                    "report",
                    "--results",
                    str(results_json),
                    "--output",
                    str(out_dir),
                ],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            t9 = json.loads((out_dir / "external/table-9.json").read_text("utf-8"))
            self.assertEqual(
                t9["summary"]["33M:first"]["without_red_or_blue_mentions"]["r1"]["mean"],
                100.0,
            )
            self.assertEqual(
                t9["summary"]["33M:first"]["without_trained_category_mentions"]["foscttm"]["mean"],
                0.0,
            )
            fig13 = json.loads((out_dir / "external/fig-13-stability.json").read_text("utf-8"))
            self.assertIn("flickr_filtered_33m", fig13["panels"])

    def test_results_example_json_schema_is_valid(self):
        example = json.loads(
            (ROOT / "configs/paper/results.example.json").read_text(encoding="utf-8")
        )
        self.assertIn("internal", example)
        self.assertIn("external", example)
        self.assertTrue((ROOT / example["external"]["references"]).is_file())


if __name__ == "__main__":
    unittest.main()
