"""Tests for finite-sample estimation (e_risk, e_op) and top-level CLI commands."""

import io
import json
from contextlib import redirect_stdout
import unittest

import numpy as np

from worldrep import cli
from worldrep.experiments.internal.analysis.measurements.estimation import (
    estimate_rows,
)


class EstimationAndCLITests(unittest.TestCase):
    def test_estimate_rows_outputs_excess_risk_and_operator_error(self):
        rng = np.random.default_rng(42)
        repeats, n_budgets, primitives, channels = 2, 3, 4, 4
        budgets = [8, 16, 32]
        true_rots = []
        for _ in range(primitives):
            q, _ = np.linalg.qr(rng.normal(size=(channels, channels)))
            true_rots.append(q)

        # Synthetic sufficient statistics matching bucket schema
        buckets = np.zeros((repeats, n_budgets, primitives, channels, channels))
        ex = np.zeros((repeats, n_budgets, primitives))
        ey = np.zeros((repeats, n_budgets, primitives))
        sizes = [8, 8, 16]
        for r in range(repeats):
            for b, count in enumerate(sizes):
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
            covariance=np.stack(
                [x_dev.T @ x_dev / len(x_dev) for _ in range(primitives)]
            ),
            energy_x=np.full(primitives, float(np.mean(np.sum(x_dev * x_dev, axis=1)))),
            energy_y=np.full(primitives, float(np.mean(np.sum(x_dev * x_dev, axis=1)))),
            mean_y=np.zeros((primitives, channels)),
            visible_patches=np.ones(primitives),
        )
        rows, spectra, relations = estimate_rows(buckets, ex, ey, dev, budgets, 32)
        self.assertEqual(len(rows), repeats * n_budgets * primitives)
        self.assertEqual(spectra.shape, (len(rows), channels))
        self.assertEqual(relations.shape, (len(rows), channels, channels))
        for row in rows:
            self.assertIn("excess_risk", row)
            self.assertIn("operator_error", row)
            self.assertGreaterEqual(row["excess_risk"], 0.0)
            self.assertGreaterEqual(row["operator_error"], 0.0)
        # Excess risk decreases from smallest budget (8) to largest budget (32)
        small = np.mean([r["excess_risk"] for r in rows if r["originals"] == 8])
        large = np.mean([r["excess_risk"] for r in rows if r["originals"] == 32])
        self.assertLessEqual(large, small)

    def test_cli_lists_core_internal_and_external_tasks(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            cli.main(["internal", "list"])
        internal_tasks = json.loads(buf.getvalue())
        self.assertEqual(
            set(internal_tasks),
            {"representation", "fitonly", "estimation", "dynamics", "decisions", "composite"},
        )

        buf = io.StringIO()
        with redirect_stdout(buf):
            cli.main(["external", "list"])
        external_tasks = json.loads(buf.getvalue())
        self.assertIn("train", external_tasks)
        self.assertIn("score-coco", external_tasks)
        self.assertIn("score-flickr", external_tasks)
        self.assertIn("caption-evaluate", external_tasks)


if __name__ == "__main__":
    unittest.main()
