"""Tests for `audit/lint_import_boundaries.py`: the import-layer ratchet."""

import shutil
import sys
import textwrap
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "audit"))

from lint_import_boundaries import BASELINE, audit  # noqa: E402

SCRATCH = REPO / "tests" / "_scratch_boundaries"


def build_tree(files):
    """Write a throwaway `src/` tree and return its root."""
    root = SCRATCH
    shutil.rmtree(root, ignore_errors=True)
    for rel, text in files.items():
        path = root / "src" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text), encoding="utf-8")
    return root


class TestImportBoundaryLint(unittest.TestCase):
    def tearDown(self):
        shutil.rmtree(SCRATCH, ignore_errors=True)

    def test_upward_import_is_reported(self):
        root = build_tree({
            "configs/__init__.py": "",
            "configs/config.py": "from ..pipeline import runner\n",
            "pipeline/__init__.py": "",
            "pipeline/runner.py": "",
        })
        result = audit(root, baseline={})
        self.assertIn("src.configs.config -> pipeline", result["new"])

    def test_same_layer_and_downward_imports_are_allowed(self):
        root = build_tree({
            "configs/__init__.py": "",
            "data/__init__.py": "",
            "data/loader.py": "from ..configs import config\n",
            "models/__init__.py": "",
            "models/net.py": "from ..data import loader\nfrom ..evaluation import score\n",
            "evaluation/__init__.py": "",
            "evaluation/score.py": "",
            "pipeline/__init__.py": "",
            "pipeline/runner.py": "from ..models import net\nfrom ..evaluation import score\n",
        })
        result = audit(root, baseline={})
        self.assertEqual(result["new"], {}, result["new"])

    def test_relative_level_resolution_is_exact(self):
        # `from ...models` inside pipeline.deployment.bundle -> src.models (downward, ok)
        # `from . import sibling` stays inside the same package (ok)
        root = build_tree({
            "models/__init__.py": "",
            "pipeline/__init__.py": "",
            "pipeline/deployment/__init__.py": "from . import bundle\n",
            "pipeline/deployment/bundle.py": "from ...models import net\n",
        })
        result = audit(root, baseline={})
        self.assertEqual(result["new"], {}, result["new"])

    def test_cli_is_entry_only(self):
        root = build_tree({
            "pipeline/__init__.py": "",
            "pipeline/cli.py": "",
            "pipeline/runner.py": "from .cli import main\n",
        })
        result = audit(root, baseline={})
        self.assertIn("src.pipeline.runner -> pipeline.cli", result["new"])
        self.assertEqual(result["new"]["src.pipeline.runner -> pipeline.cli"][0][2], "entry-only")

    def test_entry_script_may_call_the_cli(self):
        root = build_tree({
            "run_pipeline.py": "from pipeline.cli import main\n",
            "pipeline/__init__.py": "",
            "pipeline/cli.py": "",
        })
        result = audit(root, baseline={})
        self.assertEqual(result["new"], {}, result["new"])

    def test_stale_baseline_entry_fails_the_ratchet(self):
        root = build_tree({
            "configs/__init__.py": "",
            "pipeline/__init__.py": "",
            "pipeline/runner.py": "",
        })
        result = audit(root, baseline={"src.configs.config -> pipeline": "no longer real"})
        self.assertEqual(result["new"], {})
        self.assertIn("src.configs.config -> pipeline", result["stale"])

    def test_real_tree_has_no_new_inversion_and_no_stale_entry(self):
        result = audit(REPO)
        self.assertEqual(result["new"], {}, f"new import inversion(s): {result['new']}")
        self.assertEqual(result["stale"], {}, f"stale baseline entr(ies): {result['stale']}")
        # Ngưỡng chống audit quét rỗng: cây sau đợt xoá evaluation/scripts
        # 2026-12-17 còn 20 module.
        self.assertGreater(result["files"], 15)
        self.assertLessEqual(len(result["baseline"]), len(BASELINE))


if __name__ == "__main__":
    unittest.main(verbosity=2)
