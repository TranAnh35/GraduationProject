"""Executable contracts that replace prose rules in AGENTS.md / README.md.

CPU-only, stdlib + json, no TDMS/GPU I/O. Run with:
    python -m unittest discover -s src/tests -p 'test_context_audit.py'
"""

from __future__ import annotations

import contextlib
import json
import shutil
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CC = REPO / "src"
sys.path.insert(0, str(REPO / "audit"))

from lint_doc_links import DEFAULT_DOCS, find_dangling_links  # noqa: E402
from lint_doc_budget import ALLOWED as ALLOWED_DOCS  # noqa: E402
from lint_doc_budget import audit as audit_docs  # noqa: E402

AGENTS = REPO / "AGENTS.md"
CONFIG = CC / "configs" / "pipeline.json"
AGENTS_BYTE_BUDGET = 4096  # nâng từ 3072 khi thêm mục "Cách làm việc và tài liệu" theo yêu cầu người dùng (2026-12-16)


@contextlib.contextmanager
def scratch_dir():
    """Repo-local scratch dir: the harness sandbox denies writes under mkdtemp's 0700 dirs."""
    path = REPO / "tests" / "_scratch"
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


class TestDocLinkLint(unittest.TestCase):
    def test_lint_catches_dangling_relative_link(self):
        with scratch_dir() as root:
            doc = root / "doc.md"
            doc.write_text("see [missing](gone.md) and [ok](exists.md)\n", encoding="utf-8")
            (root / "exists.md").write_text("ok\n", encoding="utf-8")
            broken = find_dangling_links(["doc.md"], root)
            self.assertEqual(len(broken), 1, broken)
            self.assertEqual(broken[0][1], "gone.md")

    def test_lint_ignores_external_and_anchor_links(self):
        with scratch_dir() as root:
            doc = root / "doc.md"
            doc.write_text(
                "[site](https://example.com) [mail](mailto:a@b) [anchor](#top)\n",
                encoding="utf-8",
            )
            self.assertEqual(find_dangling_links(["doc.md"], root), [])

    def test_all_agent_facing_docs_have_resolving_links(self):
        broken = find_dangling_links(DEFAULT_DOCS, REPO)
        self.assertEqual(broken, [], f"Dangling links in agent-facing docs: {broken}")


class TestInstructionBudget(unittest.TestCase):
    def test_agents_md_stays_under_byte_budget(self):
        self.assertTrue(AGENTS.is_file(), "root AGENTS.md is missing")
        size = AGENTS.stat().st_size
        self.assertLessEqual(
            size,
            AGENTS_BYTE_BUDGET,
            f"AGENTS.md grew to {size}B (budget {AGENTS_BYTE_BUDGET}B); move rules into code/tests",
        )


class TestReadmeConfigContract(unittest.TestCase):
    """Numeric claims that used to be README.md prose are now config assertions."""

    @classmethod
    def setUpClass(cls):
        cls.cfg = json.loads(CONFIG.read_text(encoding="utf-8"))

    def test_single_pipeline_entrypoint(self):
        # Đường canonical đã bị xoá ở G0 (PLAN.md mục 9); còn duy nhất src/train.py.
        self.assertTrue((CC / "train.py").is_file())
        self.assertFalse((CC / "run_pipeline.py").exists())

    def test_training_contract(self):
        t = self.cfg["training"]
        self.assertEqual(t["warmup_epochs"], 10)
        self.assertEqual(t["continuation_epochs"], 100)
        self.assertTrue(t["early_stopping_enabled"])
        self.assertEqual(t["early_stopping_monitor"], "source_validation_loss")
        self.assertEqual(t["early_stopping_min_epochs"], 30)
        self.assertEqual(t["early_stopping_patience"], 15)
        self.assertAlmostEqual(t["early_stopping_min_delta"], 0.0001)
        self.assertEqual(t["grid_stride"], 4)

    def test_frozen_jepa_and_matched_backbone_contract(self):
        self.assertFalse(self.cfg["pretraining_enabled"])
        self.assertFalse(self.cfg["jepa_trainable"])
        self.assertEqual(self.cfg["model_architecture"], "matched_mlp")


class TestDocBudget(unittest.TestCase):
    """The prose rule "keep the docs small" is now an allowlist plus a byte budget."""

    def test_only_allowlisted_narrative_docs_exist(self):
        result = audit_docs(REPO)
        self.assertEqual(
            result["unexpected"], [],
            "unexpected narrative docs: move their content into config/tests or delete them",
        )

    def test_docs_stay_under_budget(self):
        result = audit_docs(REPO)
        self.assertLessEqual(result["total_bytes"], result["budget_bytes"], result)
        self.assertFalse(
            ALLOWED_DOCS,
            "narrative docs live outside the package; the in-src allowlist must stay empty",
        )

    def test_lint_links_of_every_surviving_doc(self):
        for rel in DEFAULT_DOCS:
            self.assertTrue((REPO / rel).is_file(), f"lint target vanished: {rel}")


class TestClaimBoundaryContract(unittest.TestCase):
    """specs/01 prose table -> configs/pipeline.json report.claim_boundary, enforced here.

    The status/open-items registry lived in `src/writing/generated/status.json`; the writing
    subsystem was removed (manuscript paused), so only the config-side invariants remain.
    Re-introduce the status checks together with a status source when writing resumes.
    """

    @classmethod
    def setUpClass(cls):
        cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
        cls.report = cfg["report"]
        cls.claims = cls.report["claim_boundary"]

    def test_no_duplicate_claims(self):
        names = [c["claim"] for c in self.claims]
        self.assertEqual(len(names), len(set(names)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
