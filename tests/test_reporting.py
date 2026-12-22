"""End-to-end tests for English IEEEtran reporting (Tables 2, 3, 5-9 & Figs. 6, 13)."""

import json
from pathlib import Path
import tempfile
import unittest

from worldrep.reporting.cli import build
from worldrep.reporting.internal import (
    DECISION_COMPOSITES,
    GEOMETRIC_WORDS,
    PHOTOMETRIC_WORDS,
    PRIMITIVES,
)


def _dummy_rep_node(scale):
    prims = {
        p: {
            "fresh_TRAIN_q": {
                "target_spectrum": {"trace": 100.0},
                "coordinate_feature_SSE": 40.0,
                "R_feature_SSE": 10.0 * scale,
                "coordinate_RGB_MSE": 0.050,
                "R_RGB_MSE": 0.010 * scale,
            }
        }
        for p in PRIMITIVES
    }
    words = {
        w: {
            "fresh_TRAIN_q": {
                "coordinate_feature_SSE": 50.0,
                "R_feature_SSE": 8.0 * scale,
                "coordinate_RGB_MSE": 0.040,
                "R_RGB_MSE": 0.008 * scale,
            }
        }
        for w in (*GEOMETRIC_WORDS, *PHOTOMETRIC_WORDS)
    }
    mirrors = {
        angle: {
            "fresh_TRAIN_q": {
                "source_spectrum": {"trace": 100.0},
                "target_spectrum": {"trace": 100.0},
            }
        }
        for angle in ("90", "180", "270")
    }
    return {"primitives": prims, "words": words, "unseen_mirror_starts": mirrors}


def _dummy_action_eval(scale):
    squares = {}
    for p in PRIMITIVES:
        squares[p] = {
            "feature_paths": {
                "coordinate_lhs": {"normalized_feature_SSE": 0.8},
                "coordinate_rhs": {"normalized_feature_SSE": 0.8},
                "lhs": {"normalized_feature_SSE": 0.1 * scale},
                "rhs": {"normalized_feature_SSE": 0.1 * scale},
            },
            "readouts": {
                "balanced_TRAIN_q": {
                    "paths": {
                        "coordinate_lhs": {"RGB_MSE": 0.04},
                        "coordinate_rhs": {"RGB_MSE": 0.04},
                        "lhs": {"RGB_MSE": 0.005 * scale},
                        "rhs": {"RGB_MSE": 0.005 * scale},
                    }
                }
            },
        }
    return {"evaluation": {"squares": squares}}


class ReportingTests(unittest.TestCase):
    def test_build_core_internal_and_external_tables_and_figures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Internal fixtures (Tables 2, 3, 5, 6 & Fig. 6)
            (root / "rep_main.json").write_text(
                json.dumps(
                    {
                        "variants": {
                            "zero": {"nodes": {"100": _dummy_rep_node(2.0)}},
                            "joint": {"nodes": {"100": _dummy_rep_node(0.5)}},
                        }
                    }
                ),
                encoding="utf-8",
            )
            (root / "rep_anchor.json").write_text(
                json.dumps({"variants": {"anchor": {"nodes": {"100": _dummy_rep_node(1.4)}}}}),
                encoding="utf-8",
            )
            (root / "rep_fitonly.json").write_text(
                json.dumps({"variants": {"fitonly": {"nodes": {"100": _dummy_rep_node(1.2)}}}}),
                encoding="utf-8",
            )
            (root / "act_init.json").write_text(json.dumps(_dummy_action_eval(3.0)), encoding="utf-8")
            (root / "act_joint.json").write_text(json.dumps(_dummy_action_eval(0.6)), encoding="utf-8")

            for group, queries in (("single", PRIMITIVES), ("composite", DECISION_COMPOSITES)):
                for arm, succ, risk in (("zero", 0.70, 0.002), ("joint", 0.98, 0.0001)):
                    d = root / "dec" / group / arm
                    d.mkdir(parents=True, exist_ok=True)
                    for q in queries:
                        (d / f"query-{q}.json").write_text(
                            json.dumps(
                                {
                                    "methods": {
                                        "connection_lhs": {
                                            "success": {"mean": succ},
                                            "risk": {"mean": risk},
                                        }
                                    }
                                }
                            ),
                            encoding="utf-8",
                        )

            (root / "est.json").write_text(
                json.dumps(
                    {
                        "base": "joint",
                        "curves": {
                            "ROT": [
                                {
                                    "originals": 16,
                                    "e_risk_mean": 0.08,
                                    "e_risk_p10_p90": [0.07, 0.09],
                                    "e_op_mean": 0.04,
                                    "e_op_p10_p90": [0.03, 0.05],
                                    "mean": 0.12,
                                    "repeated_subset_p10_p90": [0.11, 0.13],
                                    "action_variability_mean": 0.04,
                                }
                            ]
                        },
                    }
                ),
                encoding="utf-8",
            )

            # 2. External fixtures (Tables 7, 8, 9 & Fig. 13)
            (root / "coco_first.json").write_text(
                json.dumps(
                    {
                        "runs": [
                            {"metrics": {"foscttm": 0.0046, "CIFAR-10": 0.895, "CIFAR-100": 0.718, "ImageNet-100": 0.670}},
                            {"metrics": {"foscttm": 0.0048, "CIFAR-10": 0.893, "CIFAR-100": 0.715, "ImageNet-100": 0.668}},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            (root / "flickr_first.json").write_text(
                json.dumps(
                    {
                        "runs": [
                            {
                                "scores": {
                                    "full": {"foscttm": 0.0247, "r1": 0.241},
                                    "without_red_or_blue_mentions": {"foscttm": 0.0232, "r1": 0.252},
                                    "without_trained_category_mentions": {"foscttm": 0.0256, "r1": 0.231},
                                }
                            },
                            {
                                "scores": {
                                    "full": {"foscttm": 0.0253, "r1": 0.239},
                                    "without_red_or_blue_mentions": {"foscttm": 0.0238, "r1": 0.250},
                                    "without_trained_category_mentions": {"foscttm": 0.0260, "r1": 0.229},
                                }
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            (root / "cap_first.json").write_text(
                json.dumps({"runs": [{"metrics": {"CIDEr": 0.280, "BLEU-4": 0.121}}]}),
                encoding="utf-8",
            )

            results_file = root / "results.json"
            results_file.write_text(
                json.dumps(
                    {
                        "internal": {
                            "representations": {
                                "main": "rep_main.json",
                                "anchor": "rep_anchor.json",
                                "fitonly": "rep_fitonly.json",
                            },
                            "actions": {"initial": "act_init.json", "joint": "act_joint.json"},
                            "decisions": {
                                "single": {"zero": "dec/single/zero", "joint": "dec/single/joint"},
                                "composite": {"zero": "dec/composite/zero", "joint": "dec/composite/joint"},
                            },
                            "estimation": "est.json",
                        },
                        "external": {
                            "references": str(
                                Path(__file__).resolve().parents[1]
                                / "configs/data/references.json"
                            ),
                            "coco": {"33M:first": "coco_first.json"},
                            "flickr": {"33M:first": "flickr_first.json"},
                            "caption": {"33M:first": "cap_first.json"},
                        },
                    }
                ),
                encoding="utf-8",
            )

            out = root / "report"
            report = build(results_file, out)
            self.assertEqual(
                set(report["artifacts"]["internal"]),
                {"table-2", "table-3", "table-5", "table-6", "fig-6"},
            )
            self.assertEqual(
                set(report["artifacts"]["external"]),
                {"table-7", "table-8", "table-9", "fig-13"},
            )
            t2_tex = (out / "internal/table-2.tex").read_text(encoding="utf-8")
            self.assertIn("Spatial Shift", t2_tex)
            self.assertIn("Intervention JEPA", t2_tex)
            self.assertIn("tab:report-primitives", t2_tex)
            t7_tex = (out / "external/table-7.tex").read_text(encoding="utf-8")
            self.assertIn("Upper-bound references", t7_tex)
            self.assertIn("Procrustes", t7_tex)
            self.assertIn("20.00--50.00", t7_tex)
            self.assertIn("Mainstream language models", t7_tex)
            self.assertIn("Intervention JEPA", t7_tex)
            self.assertNotIn("\\parencite", t7_tex)
            t9_json = json.loads((out / "external/table-9.json").read_text(encoding="utf-8"))
            self.assertIsNotNone(
                t9_json["summary"]["33M:first"]["without_red_or_blue_mentions"]["foscttm"]
            )
            self.assertIsNotNone(
                t9_json["summary"]["33M:first"]["without_trained_category_mentions"]["r1"]
            )
            fig13 = json.loads((out / "external/fig-13-stability.json").read_text(encoding="utf-8"))
            self.assertIn("q25", fig13["panels"]["coco"]["33M:first"])
            fig6 = json.loads((out / "internal/fig-6-estimation.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(fig6["curves"]["joint"]["ROT"][0]["e_risk_mean"], 0.08)


if __name__ == "__main__":
    unittest.main()
