"""Static architecture, layering, and import-integrity tests."""

from pathlib import Path
import tempfile
import unittest

from worldrep.verification import structure


class ArchitectureTests(unittest.TestCase):
    def test_package_dependencies_and_import_targets(self):
        result = structure(Path(__file__).resolve().parents[1])
        self.assertEqual(result["errors"], [])
        self.assertTrue(result["passed"])

    def test_dependency_cycle_is_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / "src/worldrep/models"
            package.mkdir(parents=True)
            (package.parent / "__init__.py").write_text("", encoding="utf-8")
            (package / "__init__.py").write_text("", encoding="utf-8")
            (package / "first.py").write_text(
                "def load():\n    from worldrep.models import second\n",
                encoding="utf-8",
            )
            (package / "second.py").write_text(
                "from worldrep.models.first import load\n",
                encoding="utf-8",
            )
            result = structure(root)
            self.assertFalse(result["passed"])
            self.assertIn(
                {"dependency_cycle": ["worldrep.models.first", "worldrep.models.second"]},
                result["errors"],
            )

    def test_reverse_layer_dependency_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for rel in ("src/worldrep/methods", "src/worldrep/experiments"):
                (root / rel).mkdir(parents=True)
                (root / rel / "__init__.py").write_text("", encoding="utf-8")
            (root / "src/worldrep/__init__.py").write_text("", encoding="utf-8")
            (root / "src/worldrep/experiments/runner.py").write_text(
                "def run():\n    pass\n", encoding="utf-8"
            )
            (root / "src/worldrep/methods/bad.py").write_text(
                "from worldrep.experiments.runner import run\n", encoding="utf-8"
            )
            result = structure(root)
            self.assertFalse(result["passed"])
            self.assertTrue(
                any("reverse_dependency" in err for err in result["errors"])
            )

    def test_scientific_layers_exist(self):
        root = Path(__file__).resolve().parents[1] / "src/worldrep"
        for name in (
            "methods",
            "models",
            "data",
            "experiments",
            "reporting",
            "vendor",
            "common",
        ):
            self.assertTrue((root / name / "__init__.py").is_file(), name)


if __name__ == "__main__":
    unittest.main()
