"""End-to-end consistency, config, model, protocol, and CLI subprocess tests."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml

from worldrep.data.controlled.dataset import build_protocol
from worldrep.data.controlled.protocol import RigidPrimitive
from worldrep.data.text import verify_word_edit
from worldrep.experiments.external.cli import configuration as external_configuration
from worldrep.experiments.internal.analysis.measurements import estimation
from worldrep.experiments.internal.decisions import composite as composite_mod
from worldrep.experiments.internal.decisions.planning import (
    candidate_actions,
    public_geometry,
)
from worldrep.experiments.internal.dynamics.training import (
    read_config as read_dynamics_config,
)
from worldrep.experiments.internal.representation.configuration import (
    read_config as read_rep_config,
)
from worldrep.methods.baselines.lejepa import LeJEPALoss
from worldrep.methods.vision.objectives import LossWeights
from worldrep.methods.vision.relations import OperatorMoments, solve_joint_relations
from worldrep.models.dynamics import ActionPredictor, pure_warp
from worldrep.models.readouts import OutcomeHead

ROOT = Path(__file__).resolve().parents[1]
REPO_URL = "https://github.com/ShurenQi/Intervention-JEPA"


class EndToEndConsistencyTests(unittest.TestCase):
    def test_all_internal_configs_load_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            idx_path = Path(tmp) / "data/imagenet100/index.json"
            idx_path.parent.mkdir(parents=True)
            idx_path.write_text(
                json.dumps(
                    {
                        "records": [
                            {"id": f"train_{i}", "split": "train"} for i in range(4000)
                        ]
                        + [{"id": f"dev_{i}", "split": "dev"} for i in range(256)]
                    }
                ),
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"WORLDREP_INTERNAL_ASSETS": tmp}):
                rep_cfg = read_rep_config(ROOT / "configs/internal/representation.yaml")
                anchor_cfg = read_rep_config(
                    ROOT / "configs/internal/representation_anchor.yaml"
                )
                fitonly_cfg = read_rep_config(ROOT / "configs/internal/fitonly.json")

        self.assertEqual(rep_cfg["relation"]["carrier_layer"], 6)
        self.assertEqual(rep_cfg["train"]["variants"], ["joint", "zero"])
        self.assertEqual(anchor_cfg["train"]["variants"], ["anchor"])
        self.assertEqual(anchor_cfg["common_initialization"], rep_cfg["output"])
        self.assertEqual(fitonly_cfg["train"]["variants"], ["fitonly"])
        self.assertEqual(fitonly_cfg["common_initialization"], rep_cfg["output"])

        dyn_cfg = read_dynamics_config(ROOT / "configs/internal/dynamics.yaml")
        self.assertEqual(dyn_cfg["inputs"]["representation_output"], rep_cfg["output"])

        dec_cfg = json.loads((ROOT / "configs/internal/decisions.json").read_text("utf-8"))
        self.assertEqual(dec_cfg["inputs"]["action_outputs"]["joint"], dyn_cfg["output"])

        comp_cfg = composite_mod.read_config(ROOT / "configs/internal/composite.json")
        self.assertEqual(comp_cfg["inputs"]["action_outputs"]["joint"], dyn_cfg["output"])

        est_cfg = estimation.configuration()
        self.assertEqual(est_cfg["bases"], ["joint", "anchor", "zero"])
        self.assertEqual(est_cfg["train_originals"], 2048)

    def test_all_external_configs_and_cases_load_cleanly(self):
        external_dir = ROOT / "configs/external"
        for path in sorted(external_dir.glob("*.json")):
            raw = json.loads(path.read_text(encoding="utf-8"))
            cases = raw.get("cases")
            if cases:
                for case_name in cases:
                    cfg = external_configuration(path, case_name)
                    self.assertIn("task", cfg)
                    self.assertEqual(cfg["metadata"]["case"], case_name)
            else:
                cfg = external_configuration(path)
                self.assertIn("task", cfg)

    def test_vision_lejepa_action_predictor_and_cayley_refinement(self):
        torch.manual_seed(123)
        # 1. Zeroth-order LeJEPA loss (L^(0))
        lejepa_loss = LeJEPALoss(slices=32, lamb=0.05, t_max=3.0, points=17)
        z = torch.randn(4, 8, 12, requires_grad=True)
        total, terms = lejepa_loss(z, n_global=2, step=1)
        total.backward()
        self.assertIsNotNone(z.grad)
        self.assertGreaterEqual(terms["fit0"].item(), 0.0)
        self.assertGreaterEqual(terms["nd0"].item(), 0.0)

        # 2. Frozen-base ActionPredictor initialized identically to pure_warp
        predictor = ActionPredictor(channels=16, patch_hw=(4, 4), heads=4, depth=2)
        src = torch.randn(2, 16, 16)
        act = torch.tensor([[0.05, -0.04], [-0.03, 0.06]])
        pred0 = predictor(src, act)
        warp0 = pure_warp(src, act, patch_hw=(4, 4))
        self.assertEqual(pred0.shape, src.shape)
        torch.testing.assert_close(pred0, warp0, atol=1e-5, rtol=1e-5)

        # 3. Outcome-aware O(d) Cayley refinement preserves exact orthogonality
        head = OutcomeHead(channels=8)
        moments = OperatorMoments(8, torch.device("cpu"))
        x = torch.randn(6, 4, 8)
        y = torch.randn(6, 4, 8)
        moments.add(x, y, torch.randn(6, 4, 4), torch.ones(6, 4), torch.ones(6), [str(i) for i in range(6)])
        r_mat, _ = solve_joint_relations([moments], head, LossWeights(0.0, 0.2, 0.3), steps=4)
        self.assertEqual(r_mat.shape, (1, 8, 8))
        ortho_err = (r_mat[0].T @ r_mat[0] - torch.eye(8)).abs().max().item()
        self.assertLess(ortho_err, 1e-4)

    def test_controlled_planning_geometry_and_text_red_blue_swap(self):
        rep_cfg = yaml.safe_load(
            (ROOT / "configs/internal/representation.yaml").read_text(encoding="utf-8")
        )
        protocol = build_protocol(rep_cfg)
        cands = candidate_actions(protocol.action_radius, fraction=0.6)
        self.assertEqual(cands.shape, (9, 2))
        actions = cands.unsqueeze(0).repeat(2, 1, 1)
        for prim in RigidPrimitive:
            inter_map, transported, common = public_geometry(actions, prim, protocol)
            self.assertEqual(transported.shape, (2, 9, 2))
            self.assertTrue(bool(common.any(dim=1).all()))
            self.assertEqual(inter_map.valid.shape[0], 2)

        span = verify_word_edit(
            "A red bus parked on the street.",
            "A blue bus parked on the street.",
            "red",
        )
        self.assertEqual(span, (2, 5))

    def test_cli_subprocesses_and_metadata_alignment(self):
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT / "src")
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["KMP_DUPLICATE_LIB_OK"] = "TRUE"

        for args in (
            ["-m", "worldrep", "--version"],
            ["-m", "worldrep", "--help"],
            ["-m", "worldrep", "verify"],
            ["-m", "worldrep", "internal", "list"],
            ["-m", "worldrep", "external", "list"],
        ):
            proc = subprocess.run(
                [sys.executable, *args],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"Command {args} failed: {proc.stderr}")

        # Verify project URL, documentation links, and paper manifest alignment
        for rel in ("README.md", "pyproject.toml", "CITATION.cff", "configs/paper/experiments.json"):
            text = (ROOT / rel).read_text(encoding="utf-8")
            self.assertIn(REPO_URL, text, f"Missing repository URL in {rel}")

        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        for match in re.finditer(r"\[[^\]]+\]\(([^)]+)\)", readme):
            target = match.group(1)
            if target.startswith(("http://", "https://", "#")):
                continue
            self.assertTrue(
                (ROOT / target).exists(), f"Broken local link in README.md: {target}"
            )


if __name__ == "__main__":
    unittest.main()
