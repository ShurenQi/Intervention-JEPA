import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from worldrep.common.io import file_lock, identity, read_json, write_json
from worldrep.common.partition import partition
from worldrep.common.runtime import offline_mode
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


def _run_mini_training(seed):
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


class TrainingAndRuntimeTests(unittest.TestCase):
    def test_mini_training_is_deterministic(self):
        m1, h1, r1, l1 = _run_mini_training(seed=2026)
        m2, h2, r2, l2 = _run_mini_training(seed=2026)
        self.assertEqual(l1, l2)
        torch.testing.assert_close(r1, r2, atol=0.0, rtol=0.0)
        for key in m1:
            torch.testing.assert_close(m1[key], m2[key], atol=0.0, rtol=0.0)
        for key in h1:
            torch.testing.assert_close(h1[key], h2[key], atol=0.0, rtol=0.0)

    def test_flickr_groups_score_and_report_pipeline(self):
        photo_ids = [101, 102, 103, 104, 105, 106]
        captions = [
            ["A red bus drives past."],
            ["A blue car waits outside."],
            ["A dog runs in a grassy park."],
            ["A surfer rides a big ocean wave."],
            ["A mountain peak at sunset."],
            ["A red train crosses a bridge."],
        ]
        groups = evaluation_groups(
            photo_ids, captions, shared={106}, categories={"bus": ("bus",), "car": ("car",), "train": ("train",)}
        )
        for key, _ in OOD_GROUPS:
            self.assertIn(key, groups)

        class IdentityMap:
            @staticmethod
            def similarity(x, y):
                return x @ y.T

        torch.manual_seed(5)
        x = torch.nn.functional.normalize(torch.randn(6, 16), dim=-1)
        scored = score_flickr_groups(torch, IdentityMap(), x, x.clone(), groups)
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            fsum = tdir / "flickr.json"
            fsum.write_text(
                json.dumps({"state": "completed", "runs": [{"solver_seed": 1, "scores": scored}]}),
                encoding="utf-8",
            )
            rfile = tdir / "results.json"
            rfile.write_text(
                json.dumps(
                    {
                        "external": {
                            "references": str(ROOT / "configs/data/references.json"),
                            "flickr": {"33M:first": str(fsum)},
                        }
                    }
                ),
                encoding="utf-8",
            )
            build_report(rfile, tdir / "out")
            t9 = json.loads((tdir / "out/external/table-9.json").read_text("utf-8"))
            self.assertEqual(
                t9["summary"]["33M:first"]["without_red_or_blue_mentions"]["r1"]["mean"],
                100.0,
            )

    def test_common_utilities(self):
        with patch.dict(os.environ, {"WORLDREP_OFFLINE": "1"}, clear=True):
            self.assertTrue(offline_mode())
        self.assertEqual(identity({"b": 2, "a": 1}), identity({"a": 1, "b": 2}))
        for n in range(10):
            rows = [list(range(n))[partition(n, r, 3)] for r in range(3)]
            self.assertEqual(sum(rows, []), list(range(n)))
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            with file_lock(p / "worker.lock"):
                write_json(p / "state.json", {"ok": True})
            self.assertEqual(read_json(p / "state.json"), {"ok": True})


if __name__ == "__main__":
    unittest.main()
