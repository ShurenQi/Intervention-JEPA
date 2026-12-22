from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from worldrep import cli
from worldrep.experiments.external.cli import configuration as external_configuration
from worldrep.experiments.internal.analysis.measurements import estimation
from worldrep.experiments.internal.decisions import composite as composite_mod
from worldrep.experiments.internal.dynamics.training import (
    read_config as read_dynamics_config,
)
from worldrep.experiments.internal.representation.configuration import (
    read_config as read_rep_config,
)

ROOT = Path(__file__).resolve().parents[1]


class EstimationAndConfigTests(unittest.TestCase):
    def test_estimate_rows_outputs_excess_risk_and_operator_error(self):
        rng = np.random.default_rng(42)
        repeats, n_budgets, primitives, channels = 2, 3, 4, 4
        budgets = [8, 16, 32]
        true_rots = [np.linalg.qr(rng.normal(size=(channels, channels)))[0] for _ in range(primitives)]

        buckets = np.zeros((repeats, n_budgets, primitives, channels, channels))
        ex = np.zeros((repeats, n_budgets, primitives))
        ey = np.zeros((repeats, n_budgets, primitives))
        for r in range(repeats):
            for b, count in enumerate((8, 8, 16)):
                for g in range(primitives):
                    x = rng.normal(size=(count, channels))
                    y = x @ true_rots[g].T + 0.1 * rng.normal(size=(count, channels))
                    buckets[r, b, g] = y.T @ x
                    ex[r, b, g] = float(np.sum(x * x))
                    ey[r, b, g] = float(np.sum(y * y))

        x_dev = rng.normal(size=(64, channels))
        dev = dict(
            cross=np.stack(
                [(x_dev @ true_rots[g].T).T @ x_dev / len(x_dev) for g in range(primitives)]
            ),
            covariance=np.stack([x_dev.T @ x_dev / len(x_dev) for _ in range(primitives)]),
            energy_x=np.full(primitives, float(np.mean(np.sum(x_dev * x_dev, axis=1)))),
            energy_y=np.full(primitives, float(np.mean(np.sum(x_dev * x_dev, axis=1)))),
            mean_y=np.zeros((primitives, channels)),
            visible_patches=np.ones(primitives),
        )
        rows, spectra, relations = estimation.estimate_rows(buckets, ex, ey, dev, budgets, 32)
        self.assertEqual(len(rows), repeats * n_budgets * primitives)
        self.assertEqual(spectra.shape, (len(rows), channels))
        self.assertEqual(relations.shape, (len(rows), channels, channels))
        small = np.mean([r["excess_risk"] for r in rows if r["originals"] == 8])
        large = np.mean([r["excess_risk"] for r in rows if r["originals"] == 32])
        self.assertLessEqual(large, small)

    def test_internal_and_external_configs_load_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            idx_path = Path(tmp) / "data/imagenet100/index.json"
            idx_path.parent.mkdir(parents=True)
            idx_path.write_text(
                json.dumps(
                    {
                        "records": [{"id": f"train_{i}", "split": "train"} for i in range(4000)]
                        + [{"id": f"dev_{i}", "split": "dev"} for i in range(256)]
                    }
                ),
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"WORLDREP_INTERNAL_ASSETS": tmp}):
                rep_cfg = read_rep_config(ROOT / "configs/internal/representation.yaml")
                anchor_cfg = read_rep_config(ROOT / "configs/internal/representation_anchor.yaml")
                fitonly_cfg = read_rep_config(ROOT / "configs/internal/fitonly.json")

        self.assertEqual(anchor_cfg["common_initialization"], rep_cfg["output"])
        self.assertEqual(fitonly_cfg["common_initialization"], rep_cfg["output"])
        dyn_cfg = read_dynamics_config(ROOT / "configs/internal/dynamics.yaml")
        self.assertEqual(dyn_cfg["inputs"]["representation_output"], rep_cfg["output"])
        comp_cfg = composite_mod.read_config(ROOT / "configs/internal/composite.json")
        self.assertEqual(comp_cfg["inputs"]["action_outputs"]["joint"], dyn_cfg["output"])
        est_cfg = estimation.configuration()
        self.assertEqual(est_cfg["bases"], ["joint", "anchor", "zero"])

        for path in sorted((ROOT / "configs/external").glob("*.json")):
            raw = json.loads(path.read_text(encoding="utf-8"))
            if raw.get("cases"):
                for case_name in raw["cases"]:
                    cfg = external_configuration(path, case_name)
                    self.assertIn("task", cfg)
            else:
                self.assertIn("task", external_configuration(path))

    def test_cli_lists_core_tasks(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            cli.main(["internal", "list"])
        self.assertEqual(
            set(json.loads(buf.getvalue())),
            {"representation", "fitonly", "estimation", "dynamics", "decisions", "composite"},
        )
        buf = io.StringIO()
        with redirect_stdout(buf):
            cli.main(["external", "list"])
        tasks = json.loads(buf.getvalue())
        self.assertIn("score-coco", tasks)
        self.assertIn("score-flickr", tasks)
        self.assertIn("caption-evaluate", tasks)


if __name__ == "__main__":
    unittest.main()
