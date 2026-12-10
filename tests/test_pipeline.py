"""Focused CPU regression checks for the single pipeline; no campaign execution."""
from __future__ import annotations

import contextlib
import csv
import hashlib
import importlib
import io
import itertools
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(ROOT.parents[0]))
sys.path.insert(0, str(ROOT))

from pipeline.config import PipelineConfig, PipelineConfigError
from pipeline.paths import code_root, experiments_root, resolve_run_root
from pipeline.protocols import AXES, SPECIMENS, build_roles
from pipeline.providers import (
    CoordinateBatchProvider, CoordinateSchedule, CoordinateTrace, DataAccessError, GridEpochSchedule, SourceAnnotationResolver,
    grid_epoch_update_count, validate_stage_access,
)
from pipeline.training import make_model, branch_from_shared_warmup, seed_everything
from pipeline.tta import prepare_entropy_tta, reset_entropy_tta, entropy_update
from pipeline.evaluation import (_commit_and_score_readout, _nearest_source_normal_distance,
                                _select_tta_hyperparameters, _write_score_tables)
from pipeline.pilot import _pilot_phase_update_counts
from pipeline.diagnostics import _valid_source_sample_batch
from pipeline.runner import _source_selection_validator
from pipeline.artifacts import build_matrix_budget, _inventory_matches_data_paths, _load_fixed_inventory, project_root
from pipeline.planner import expand_dag
from pipeline.cli import _resolve_spec
from models.legacy_inference import compute_module_state_sha256


def inventory():
    records = []
    for index, cell in enumerate(itertools.product(AXES["sensor"], SPECIMENS, AXES["waveform"], AXES["liftoff"])):
        sensor, specimen, waveform, liftoff = cell
        name = f"{sensor}_{specimen}_{waveform}_{liftoff}.tdms"
        records.append({"scan_id": name, "relative_path": name, "path": name,
                        "sha256": f"{index:064x}", "metadata": dict(zip(
                            ("sensor", "specimen", "waveform", "liftoff"), cell))})
    return {"scans": records, "inventory_fingerprint": "fixture"}


class PipelineChecks(unittest.TestCase):
    def test_inventory_cache_reuses_only_verified_fixed_dataset_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = {"raw_data_dir": "data", "gt_dir": "data/ground_truth",
                     "transform_csv": "data/ground_truth/transform.csv"}
            cached = {
                "raw_data_dir": str((root / "data").resolve()),
                "gt_dir": str((root / "data/ground_truth").resolve()),
                "transform_csv": str((root / "data/ground_truth/transform.csv").resolve()),
                "raw_content_hashes_verified": True, "scan_count": 81,
                "scans": [{} for _ in range(81)],
            }
            self.assertTrue(_inventory_matches_data_paths(cached, paths, root))
            self.assertFalse(_inventory_matches_data_paths(cached, {**paths, "raw_data_dir": "other"}, root))
            self.assertFalse(_inventory_matches_data_paths(
                {**cached, "raw_content_hashes_verified": False}, paths, root))
            cache = root / ".pipeline_cache" / "inventory_v4.json"
            cache.parent.mkdir()
            cache.write_text(json.dumps(cached), encoding="utf-8")
            with patch("pipeline.artifacts.build_inventory", side_effect=AssertionError("must reuse cache")):
                self.assertEqual(_load_fixed_inventory(paths, root, root / "run", resume=False), cached)

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.config = PipelineConfig.from_file(ROOT / "configs" / "pipeline.json")

    def test_output_location_is_project_level_and_cwd_independent(self):
        expected = ROOT.parents[0] / "experiments" / "pect_pipeline" / "main"
        self.assertEqual(resolve_run_root(), expected.resolve())
        self.assertEqual(resolve_run_root("trial"), experiments_root() / "trial")
        self.assertEqual(code_root(), ROOT)
        with self.assertRaises(ValueError):
            resolve_run_root(ROOT / "experiments")

    def test_primary_config_uses_source_grid_epoch_budget(self):
        training = self.config.data["training"]
        self.assertEqual((training["grid_stride"], training["warmup_epochs"],
                          training["continuation_epochs"]), (4, 10, 100))
        self.assertTrue(training["early_stopping_enabled"])
        self.assertEqual(training["early_stopping_monitor"], "source_validation_loss")
        self.assertEqual((training["early_stopping_min_epochs"], training["early_stopping_patience"]), (30, 15))
        self.assertEqual((training["warmup_updates"], training["continuation_updates"]), (1, 1))
        roles = build_roles(inventory(), self.config.data["studies"])
        updates = grid_epoch_update_count(
            len(roles["source_groups"][0]["source_fit_files"]), training["grid_stride"],
            training["source_batch_size"], training["warmup_epochs"],
        )
        self.assertGreater(updates, training["warmup_epochs"])
        dag = expand_dag(self.config, roles)
        warmup_job = next(job for job in dag["jobs"] if job["stage"] == "source_warmup")
        self.assertEqual(warmup_job["updates"], updates)

    def test_research_config_rejects_short_or_random_training(self):
        for changes in ({"warmup_epochs": 4}, {"continuation_epochs": 29}, {"grid_stride": 0}):
            data = self.config.to_dict()
            data["training"].update(changes)
            with self.assertRaises(PipelineConfigError):
                PipelineConfig.from_dict(data)

    def test_evaluation_accepts_training_receipt_field_from_runner(self):
        from pipeline.evaluation import run_main_evaluation
        receipt = {"status": "TRAINING_COMPLETE", "completed_training_phases": 2, "expected_training_phases": 2}
        preflight = {"status": "PASS", "requested_config_fingerprint": self.config.fingerprint()}
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            with patch("pipeline.evaluation.run_source_diagnostics", side_effect=RuntimeError("entered diagnostics")):
                with self.assertRaisesRegex(RuntimeError, "entered diagnostics"):
                    run_main_evaluation(self.config, Path(directory), {}, {}, preflight, receipt)
            with self.assertRaisesRegex(ValueError, "all configured"):
                run_main_evaluation(self.config, Path(directory), {}, {}, preflight,
                                    {**receipt, "completed_training_phases": 1})

    def test_direct_tta_metadata_does_not_require_a_jepa_pin(self):
        from pipeline.evaluation import _checkpoint_metadata
        data = self.config.to_dict()
        data["families"], data["pretrained_models"] = ["direct"], {}
        config = PipelineConfig.from_dict(data)
        self.assertEqual(_checkpoint_metadata(config, "direct"), {
            "checkpoint_candidate_id": "INDEPENDENT_DIRECT_BACKBONE", "pretraining_scope": "not_applicable_direct",
            "model_architecture": "matched_mlp"})

    def test_object_candidates_retain_low_confidence_peaks_for_ap_and_froc(self):
        from pipeline.evaluation import _detection_candidates
        values = np.full((32, 32), 0.01, dtype=np.float32)
        values[8, 8], values[24, 24] = 0.2, 0.9
        candidates = _detection_candidates(values, "scan")
        coordinates = {(row["x"], row["y"]) for row in candidates}
        self.assertIn((8., 8.), coordinates)
        self.assertIn((24., 24.), coordinates)
        self.assertTrue(any(row["score"] < 0.1 for row in candidates))

    def test_new_runs_use_current_default_config_while_resume_uses_saved_config(self):
        with tempfile.TemporaryDirectory() as directory:
            run_root = Path(directory)
            saved = run_root / "requested_config.json"
            saved.write_text("{}", encoding="utf-8")
            args = SimpleNamespace(spec=None, root="fixture", resume=False, lock=False)
            with patch("pipeline.paths.resolve_run_root", return_value=run_root):
                self.assertEqual(_resolve_spec(args), (project_root() / "configs" / "pipeline.json").resolve())
                args.resume = True
                self.assertTrue(_resolve_spec(args).samefile(saved))
                args.resume = False
                args.lock = True
                self.assertTrue(_resolve_spec(args).samefile(saved))

    def test_one_runtime_and_no_import_of_removed_orchestration(self):
        for name in ("pipeline.cli", "pipeline.runner", "pipeline.evaluation", "pipeline.deployment.bundle",
                     "pipeline.deployment.inference", "evaluation.score", "knowledge.build"):
            importlib.import_module(name)
        for name in ("run_all.py", "run_campaign.py", "campaign", "pipeline/stages.py",
                     "pipeline/worker.py", "deployment/online.py", "pipeline/schema_v4.py"):
            self.assertFalse((ROOT / name).exists(), name)

    def test_roles_cover_all_conditions_and_keep_query_out_of_adaptation(self):
        roles = build_roles(inventory(), self.config.data["studies"])
        self.assertEqual((len(roles["arms"]), len(roles["source_groups"])), (25, 10))
        for arm in roles["arms"]:
            adapt, query = set(arm["target_adapt_files"]), set(arm["target_query_files"])
            self.assertFalse(adapt & query)
            self.assertFalse(set(arm["source_fit_files"]) & (adapt | query))
            self.assertEqual(adapt | query, set(arm["target_eval_files"]))
            if arm["study_id"] == "AXIS":
                self.assertEqual((len(adapt), len(query)), (21, 6))
        targets = {name for arm in roles["arms"] for name in arm["target_eval_files"]}
        self.assertEqual(len(targets), 81)
        budget = build_matrix_budget(self.config, roles)
        self.assertEqual((budget["pretraining_jobs"], budget["final_downstream_states"],
                          budget["prediction_cells"], budget["scan_predictions"]), (0, 510, 900, 19548))

    def test_source_schedules_are_reproducible_independent_of_call_order(self):
        first = CoordinateSchedule("group", 42, "continuation", ["a", "b"])
        second = CoordinateSchedule("group", 42, "continuation", ["a", "b"])
        expected = first.draw(3, 8)
        second.draw(9, 8)
        self.assertEqual(expected, second.draw(3, 8))

    def test_source_validation_coordinates_are_a_fixed_regular_grid(self):
        from pipeline.diagnostics import _sample_indices
        labels = np.zeros(270 * 270, dtype=np.uint8)
        first = _sample_indices(labels, role="source_selection", group_id="g", scan_id="s", seed=42)
        second = _sample_indices(labels, role="source_selection", group_id="g", scan_id="s", seed=99)
        self.assertTrue(np.array_equal(first, second))
        rows, cols = first // 270, first % 270
        self.assertEqual(len(first), 54 * 54)
        self.assertEqual(set(np.diff(np.unique(rows))), {5})
        self.assertEqual(set(np.diff(np.unique(cols))), {5})

    def test_source_selection_validator_runs_on_direct_raw_batches(self):
        runtime = SimpleNamespace(source_group={"source_selection_files": ["heldout"]},
                                  source_group_id="g", class_weights=torch.ones(2))
        features = np.zeros((4, 25, 128), dtype=np.float32)
        features[1::2, :, :] = 0.25
        labels = np.asarray([0, 1, 0, 1], dtype=np.int8)
        ledger = [{"scan_id": "heldout", "sampled_coordinates": 4}]
        with patch("pipeline.diagnostics._scan_samples", return_value=(features, labels, ledger)):
            callback = _source_selection_validator(runtime, "direct", 42, "cpu")
        metrics = callback(make_model("direct", "source_only").eval(), 1, 2)
        self.assertTrue(all(np.isfinite(metrics[key]) for key in ("loss", "ap", "roc_auc")))

    def test_source_validation_loss_uses_source_weights_and_macro_scan_aggregation(self):
        runtime = SimpleNamespace(source_group={"source_selection_files": ["a", "b"]}, source_group_id="g",
                                  class_weights=torch.tensor([0.5, 3.0]))
        logits = torch.tensor([[1., -1.], [0., 1.], [0., 3.], [1., 0.], [2., 0.], [3., 0.]])
        labels = np.asarray([0, 1, 0, 0, 0, 1], dtype=np.int8)
        features = np.zeros((6, 128), dtype=np.float32)
        features[:, :2] = logits.numpy()
        ledger = [{"scan_id": "a", "sampled_coordinates": 2}, {"scan_id": "b", "sampled_coordinates": 4}]
        model = torch.nn.Linear(128, 2, bias=False)
        with torch.no_grad():
            model.weight.zero_()
            model.weight[:, :2].copy_(torch.eye(2))
        with patch("pipeline.diagnostics._scan_samples", return_value=(features, labels, ledger)) as sample:
            callback = _source_selection_validator(runtime, "jepa_full", 42, "cpu")
        metrics = callback(model, 1, 1)
        self.assertTrue(model.training)
        self.assertEqual(sample.call_args.args[2], "source_selection")
        target = torch.from_numpy(labels).long()
        ce_a = torch.nn.functional.cross_entropy(logits[:2], target[:2], weight=runtime.class_weights)
        ce_b = torch.nn.functional.cross_entropy(logits[2:], target[2:], weight=runtime.class_weights)
        expected = float((ce_a + ce_b) / 2)
        self.assertAlmostEqual(metrics["loss"], expected, places=6)
        global_loss = float(torch.nn.functional.cross_entropy(logits, target, weight=runtime.class_weights))
        self.assertNotAlmostEqual(metrics["loss"], global_loss, places=3)
        self.assertAlmostEqual(metrics["ap"], 0.625)
        self.assertAlmostEqual(metrics["roc_auc"], 0.5)

    def test_single_class_source_validation_keeps_auc_ap_na_and_finite_loss(self):
        runtime = SimpleNamespace(source_group={"source_selection_files": ["a"]}, source_group_id="g",
                                  class_weights=torch.tensor([0.5, 3.0]))
        with patch("pipeline.diagnostics._scan_samples", return_value=(np.zeros((4, 128), dtype=np.float32),
                   np.zeros(4, dtype=np.int8), [{"scan_id": "a", "sampled_coordinates": 4}])):
            callback = _source_selection_validator(runtime, "jepa_full", 42, "cpu")
        metrics = callback(make_model("jepa_full"), 1, 1)
        self.assertTrue(np.isfinite(metrics["loss"]))
        self.assertIsNone(metrics["ap"])
        self.assertIsNone(metrics["roc_auc"])

    def test_grid_epoch_covers_unique_coordinates_rotates_offset_and_resumes(self):
        first = GridEpochSchedule("g", 42, "source_continuation", ["a", "b"], stride=3, epoch=0)
        same_seed = GridEpochSchedule("g", 42, "source_continuation", ["a", "b"], stride=3, epoch=0)
        other_epoch = GridEpochSchedule("g", 42, "source_continuation", ["a", "b"], stride=3, epoch=1)
        self.assertNotEqual(first.offset, other_epoch.offset)
        observed = []
        prefix = first.draw(4, 0)
        observed.extend(zip(prefix.scan_ids, prefix.rows, prefix.cols))
        state = first.state_dict()
        resumed = GridEpochSchedule("g", 42, "source_continuation", ["a", "b"], stride=3, epoch=0)
        resumed.load_state_dict(state)
        while True:
            try:
                trace = resumed.draw(4, len(observed))
            except StopIteration:
                break
            observed.extend(zip(trace.scan_ids, trace.rows, trace.cols))
        full = []
        while True:
            try:
                trace = same_seed.draw(4, len(full))
            except StopIteration:
                break
            full.extend(zip(trace.scan_ids, trace.rows, trace.cols))
        self.assertEqual(observed, full)
        self.assertEqual(len(full), len(set(full)))
        self.assertEqual(len(full), 2 * len(range(first.offset[0], 270, 3)) * len(range(first.offset[1], 270, 3)))
        self.assertEqual(grid_epoch_update_count(2, 3, 64, 1), (len(full) + 63) // 64)

    def test_target_grid_cycles_while_source_loader_finishes_its_epoch(self):
        from pipeline.runtime import ContextRuntime

        class Provider:
            def __init__(self, role):
                self.role = role
                self.traces = []

            def batch(self, trace, *, labels, label_purpose=None):
                self.traces.append(trace)
                result = {"x": torch.zeros(len(trace.rows), 25, 128),
                          "coordinate_trace_fingerprint": f"{self.role}-{len(self.traces)}"}
                if labels:
                    result["y"] = torch.zeros(len(trace.rows), dtype=torch.long)
                return result

        runtime = ContextRuntime.__new__(ContextRuntime)
        runtime.source_group_id = "grid-fixture"
        runtime.source_fit_ids = ("source-a", "source-b")
        runtime.target_adapt_ids = ("target-a",)
        providers = {}
        runtime.provider = lambda family, role, stage, coordinate_only=False: providers.setdefault(
            role, Provider(role))
        source_batch = runtime.batch_factory("direct", "source_fit", "source_fit", 42,
                                             "da_continuation", 1, grid_stride=270)
        target_batch = runtime.batch_factory("direct", "target_adapt", "target_adapt", 42,
                                             "da_continuation", 1, grid_stride=270)
        source_rows, target_rows = [], []
        for update in (1, 2):
            source_rows.append(source_batch(update))
            target_rows.append(target_batch(update))
        self.assertEqual([row["sampler_epoch"] for row in source_rows], [1, 1])
        self.assertEqual([row["sampler_batch"] for row in source_rows], [1, 2])
        self.assertEqual([row["sampler_epoch"] for row in target_rows], [1, 2])
        self.assertNotIn("y", target_rows[0])
        self.assertEqual(len(providers["source_fit"].traces), 2)
        self.assertEqual(len(providers["target_adapt"].traces), 2)

    def test_jepa_training_reads_persistent_feature_map_provider(self):
        from pipeline.runtime import ContextRuntime

        class Provider:
            def batch(self, trace, *, labels, label_purpose=None):
                return {"x": torch.zeros(len(trace.rows), 128),
                        "y": torch.zeros(len(trace.rows), dtype=torch.long),
                        "coordinate_trace_fingerprint": "cached-feature-map"}

        runtime = ContextRuntime.__new__(ContextRuntime)
        runtime.source_group_id = "latent-cache-fixture"
        runtime.source_fit_ids = ("source-a",)
        calls = []
        runtime.provider = lambda family, role, stage, *, model_locked=False, coordinate_only=False: (
            calls.append(coordinate_only) or Provider())
        batch_factory = runtime.batch_factory("jepa_full", "source_fit", "source_fit", 42,
                                               "source_warmup", 1, grid_stride=270)
        batch = batch_factory(1)
        self.assertEqual(calls, [False])
        self.assertEqual(batch["x"].shape, (1, 128))

    def test_feature_cache_reuses_latent_map_across_runtime_instances(self):
        import pipeline.runtime as runtime_module

        extraction_count = {"value": 0}
        class FakeExtractor:
            def __init__(self, frozen, batch_size):
                self.frozen = frozen

            def extract_full_cscan(self, signal, *, bg_ref_energy):
                extraction_count["value"] += 1
                return np.zeros((270, 270, 128), dtype=np.float32)

        frozen = SimpleNamespace(
            state_sha256="a" * 64, extractor_recipe_sha256="b" * 64,
            extractor_recipe={"star_radii": [2, 4, 7]},
        )
        with tempfile.TemporaryDirectory(dir=ROOT) as directory, \
                patch.object(runtime_module, "FrozenFeatureMapExtractor", FakeExtractor):
            def make_runtime():
                runtime = runtime_module.ContextRuntime.__new__(runtime_module.ContextRuntime)
                runtime.frozen_models = {"full": frozen}
                runtime.scan_by_id = {"scan": {"sha256": "c" * 64}}
                runtime.transform_sha256 = "d" * 64
                runtime.reference = {"identity": "e" * 64, "bg_energy": 0.0}
                runtime.campaign_root = Path(directory)
                runtime._features = {}
                runtime._extractors = {}
                runtime._normalized_signal = lambda scan_id: np.zeros((270, 270, 128), dtype=np.float32)
                return runtime

            first = make_runtime()
            first._feature_map("scan", "full", "source_fit")
            second = make_runtime()
            with patch("pipeline.features.sha256_file", side_effect=AssertionError("must not hash the full map again")):
                second._feature_map("scan", "full", "target_eval")
            for runtime in (first, second):
                for cached in runtime._features.values():
                    self.assertIsInstance(cached, np.memmap)
                    if getattr(cached, "_mmap", None) is not None:
                        cached._mmap.close()
        self.assertEqual(extraction_count["value"], 1)

    def test_training_resume_discards_csv_tail_and_matches_continuous_run(self):
        from pipeline.training import _CSV_FIELDS, train_phase

        class BatchFactory:
            def __init__(self):
                self.last_update = 0

            def __call__(self, update):
                self.last_update = int(update)
                generator = torch.Generator().manual_seed(1000 + self.last_update)
                return {
                    "x": torch.randn(4, 25, 128, generator=generator),
                    "y": torch.tensor([0, 1, 0, 1]),
                    "coordinate_trace_fingerprint": f"trace-{self.last_update}",
                }

            def state_dict(self):
                return {"last_update": self.last_update}

            def load_state_dict(self, value):
                self.last_update = int(value["last_update"])

        identity = {"source_group_id": "fixture", "downstream_seed": 42}
        common = dict(
            phase="source_warmup", algorithm="source_only", update_count=4,
            training_identity=identity, learning_rate=1e-3, weight_decay=0.0, grad_clip=1.0,
            da_lambda=0.0, class_weights=torch.ones(2), device="cpu", checkpoint_interval=2,
            heartbeat_seconds=1e-9,
        )
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            root = Path(directory)
            seed_everything(123)
            continuous_model = make_model("direct", "source_only")
            train_phase(continuous_model, source_batch=BatchFactory(), checkpoint_dir=root / "continuous", **common)

            seed_everything(123)
            resumed_model = make_model("direct", "source_only")
            factory = BatchFactory()
            def stop_after_checkpoint(event):
                if event.get("update") == 2:
                    raise RuntimeError("fixture interruption")
            with self.assertRaisesRegex(RuntimeError, "fixture interruption"):
                train_phase(resumed_model, source_batch=factory, checkpoint_dir=root / "resumed",
                            progress_callback=stop_after_checkpoint, **common)
            csv_path = root / "resumed" / "metrics_update.csv"
            with csv_path.open("a", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=_CSV_FIELDS)
                for update in (3, 4):
                    writer.writerow({"update": update, "phase": "source_warmup"})
            latest_path = root / "resumed" / "latest.pt"
            previous_path = root / "resumed" / "previous.pt"
            shutil.copyfile(latest_path, previous_path)
            latest_path.write_bytes(b"truncated-checkpoint")
            resume_output = io.StringIO()
            with contextlib.redirect_stdout(resume_output):
                train_phase(resumed_model, source_batch=BatchFactory(), checkpoint_dir=root / "resumed",
                            resume=True, **common)
            self.assertIn("latest checkpoint unreadable; restoring previous.pt", resume_output.getvalue())
            with csv_path.open(encoding="utf-8", newline="") as stream:
                updates = [int(row["update"]) for row in csv.DictReader(stream)]
            self.assertEqual(updates, [1, 2, 3, 4])
            for key, value in continuous_model.state_dict().items():
                self.assertTrue(torch.equal(value, resumed_model.state_dict()[key]), key)

    def test_source_validation_selects_best_epoch_and_early_stops(self):
        from pipeline.training import train_phase

        class EpochBatchFactory:
            def __call__(self, update):
                generator = torch.Generator().manual_seed(2000 + int(update))
                return {
                    "x": torch.randn(4, 25, 128, generator=generator),
                    "y": torch.tensor([0, 1, 0, 1]),
                    "coordinate_trace_fingerprint": f"epoch-trace-{update}",
                    "sampler_epoch": (int(update) + 1) // 2,
                    "sampler_batch": (int(update) - 1) % 2 + 1,
                    "sampler_batch_count": 2,
                }

        seed_everything(321)
        model = make_model("direct", "source_only")
        selected_state = {}
        scores = iter((0.8, 0.7))
        def validate(candidate, epoch, update):
            self.assertEqual((epoch, update), ((update + 1) // 2, update))
            if not selected_state:
                selected_state.update({key: value.detach().cpu().clone()
                                       for key, value in candidate.state_dict().items()})
            return next(scores)
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            checkpoint_root = Path(directory) / "phase"
            summary = train_phase(
                model, source_batch=EpochBatchFactory(), phase="source_warmup", algorithm="source_only",
                update_count=8, training_identity={"source_group_id": "validation", "downstream_seed": 42},
                learning_rate=1e-3, weight_decay=0.0, grad_clip=1.0, da_lambda=0.0,
                class_weights=torch.ones(2), device="cpu", checkpoint_interval=8,
                checkpoint_dir=checkpoint_root, validation_callback=validate,
                early_stopping_patience=1, early_stopping_min_delta=0.0,
            )
            with (checkpoint_root / "metrics_update.csv").open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual(summary["updates"], 4)
        self.assertEqual(summary["selected_update"], 2)
        self.assertTrue(summary["early_stopped"])
        self.assertEqual([int(row["update"]) for row in rows], [1, 2, 3, 4])
        self.assertEqual([int(row["update"]) for row in rows if row["checkpoint_selected"] == "True"], [2])
        self.assertEqual([float(row["validation_pr_auc"]) for row in rows if row["validation_pr_auc"]], [0.8, 0.7])
        for key, value in selected_state.items():
            self.assertTrue(torch.equal(value, model.state_dict()[key]), key)

    def test_epoch_budget_is_not_truncated_by_validation_patience(self):
        from pipeline.training import train_phase
        def batch(update):
            return {"x": torch.ones(4, 128) * update, "y": torch.tensor([0, 1, 0, 1]),
                    "coordinate_trace_fingerprint": str(update), "sampler_epoch": update,
                    "sampler_batch": 1, "sampler_batch_count": 1}
        model = make_model("jepa_full", "source_only")
        seen = []
        def validate(model, epoch, update):
            seen.append(epoch)
            return 1.0 / epoch
        result = train_phase(model, source_batch=batch, phase="source_warmup", algorithm="source_only",
                             update_count=5, epoch_count=5, training_identity={"downstream_seed": 42},
                             learning_rate=1e-3, weight_decay=0., grad_clip=1., da_lambda=0.,
                             class_weights=torch.ones(2), device="cpu", validation_callback=validate,
                             early_stopping_patience=1)
        self.assertEqual(seen, [1, 2, 3, 4, 5])
        self.assertEqual(result["updates"], 5)
        self.assertFalse(result["early_stopped"])
        self.assertEqual(result["source_samples_seen"], 20)

    @staticmethod
    def _early_stop_batch(update):
        return {"x": torch.randn(4, 128, generator=torch.Generator().manual_seed(100 + update)),
                "y": torch.tensor([0, 1, 0, 1]), "coordinate_trace_fingerprint": f"early-{update}",
                "sampler_epoch": (update + 1) // 2, "sampler_batch": (update - 1) % 2 + 1,
                "sampler_batch_count": 2}

    def _early_stop_options(self):
        return dict(source_batch=self._early_stop_batch, phase="source_only_continuation", algorithm="source_only",
                    update_count=200, epoch_count=100, training_identity={"source_group_id": "early", "downstream_seed": 42},
                    learning_rate=1e-3, weight_decay=0., grad_clip=1., da_lambda=0.,
                    class_weights=torch.ones(2), device="cpu", early_stopping_patience=2,
                    early_stopping_enabled=True, early_stopping_min_epochs=4, early_stopping_min_delta=0.0001)

    def test_early_stop_respects_minimum_epochs_restores_best_and_records_actual_budget(self):
        from pipeline.training import train_phase
        selected_state, seen = {}, []
        def validate(model, epoch, update):
            seen.append(epoch)
            if epoch == 1:
                selected_state.update({k: v.clone() for k, v in model.state_dict().items()})
            return 0.8 if epoch == 1 else 0.80001  # Below min_delta, not an improvement.
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            base = Path(directory)
            model = make_model("jepa_full")
            summary = train_phase(model, **self._early_stop_options(), validation_callback=validate,
                                  checkpoint_dir=base / "checkpoints", final_state_path=base / "model.pt")
            payload = torch.load(base / "model.pt", weights_only=False)
            with (base / "checkpoints" / "metrics_update.csv").open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual(seen, [1, 2, 3, 4])
        self.assertEqual((summary["epochs_completed"], summary["configured_epochs"], summary["updates"]), (4, 100, 8))
        self.assertTrue(summary["early_stopped"])
        self.assertEqual((summary["best_epoch"], summary["selected_update"]), (1, 2))
        self.assertEqual(summary["stopping_reason"], "SOURCE_VALIDATION_PLATEAU")
        self.assertFalse(payload["selection"]["full_epoch_budget_required"])
        self.assertEqual(len(rows), 8)
        self.assertTrue(all(torch.equal(v, model.state_dict()[k]) for k, v in selected_state.items()))

    def test_loss_monitor_keeps_learning_with_flat_low_ap_and_restores_minimum_loss(self):
        from pipeline.training import train_phase
        selected = {}
        losses = [1.0, 0.8, 0.6, 0.4, 0.4, 0.4]
        def validate(model, epoch, update):
            if epoch == 4:
                selected.update({key: value.clone() for key, value in model.state_dict().items()})
            return {"loss": losses[epoch - 1], "ap": 0.01, "roc_auc": 0.51}
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            base = Path(directory)
            model = make_model("jepa_full")
            summary = train_phase(model, **self._early_stop_options(), early_stopping_monitor="source_validation_loss",
                                  validation_callback=validate, checkpoint_dir=base / "checkpoints", final_state_path=base / "model.pt")
            with (base / "checkpoints" / "metrics_update.csv").open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            payload = torch.load(base / "model.pt", weights_only=False)
        self.assertEqual((summary["epochs_completed"], summary["best_epoch"]), (6, 4))
        self.assertEqual((summary["best_validation_loss"], summary["best_validation_pr_auc"]), (0.4, 0.01))
        self.assertEqual((summary["selection_mode"], payload["selection"]["metric"]), ("min", "source_selection_weighted_cross_entropy"))
        self.assertTrue(all(torch.equal(value, model.state_dict()[key]) for key, value in selected.items()))
        self.assertEqual(len(rows), 12)
        self.assertEqual((rows[-1]["validation_loss"], rows[-1]["validation_roc_auc"]), ("0.4", "0.51"))
        self.assertEqual(rows[-1]["validation_monitor"], "source_validation_loss")

    def test_loss_monitor_rejects_ap_scalar_and_accepts_unavailable_auc_ap(self):
        from pipeline.training import train_phase
        options = {**self._early_stop_options(), "early_stopping_monitor": "source_validation_loss"}
        with self.assertRaisesRegex(TypeError, "not an AP scalar"):
            train_phase(make_model("jepa_full"), **options, validation_callback=lambda *args: 0.01)
        summary = train_phase(make_model("jepa_full"), **options,
                              validation_callback=lambda *args: {"loss": 0.6, "ap": None, "roc_auc": None})
        self.assertTrue(summary["early_stopped"])
        self.assertEqual(summary["best_validation_loss"], 0.6)
        self.assertIsNone(summary["best_validation_pr_auc"])
        self.assertIsNone(summary["best_validation_roc_auc"])

    def test_early_stop_resume_mid_minimum_epoch_finishes_epoch_before_stopping(self):
        from pipeline.training import train_phase
        options = self._early_stop_options()
        options["early_stopping_monitor"] = "source_validation_loss"
        def interrupted(update):
            if update == 8:
                raise RuntimeError("interrupt before last batch of minimum epoch")
            return self._early_stop_batch(update)
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            base = Path(directory)
            common = {**options, "checkpoint_dir": base / "checkpoints", "checkpoint_interval": 1,
                      "validation_callback": lambda *args: {"loss": 0.5, "ap": 0.01, "roc_auc": 0.6}, "final_state_path": base / "model.pt"}
            with self.assertRaisesRegex(RuntimeError, "minimum epoch"):
                train_phase(make_model("jepa_full"), **{**common, "source_batch": interrupted})
            csv_path = base / "checkpoints" / "metrics_update.csv"
            with csv_path.open(encoding="utf-8") as stream:
                reader = csv.DictReader(stream)
                fields, rows = reader.fieldnames, list(reader)
            with csv_path.open("a", encoding="utf-8", newline="") as stream:
                csv.DictWriter(stream, fieldnames=fields).writerow({**rows[-1], "update": 8})
            calls = []
            def resumed(update):
                calls.append(update)
                return self._early_stop_batch(update)
            summary = train_phase(make_model("jepa_full"), **{**common, "source_batch": resumed, "resume": True})
            with csv_path.open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual(calls, [8])
        self.assertEqual((summary["resumed_from_update"], summary["updates"], summary["epochs_completed"]), (7, 8, 4))
        self.assertTrue(summary["early_stopped"])
        self.assertEqual(summary["best_validation_loss"], 0.5)
        self.assertEqual(len(rows), 8)
        self.assertEqual(float(rows[-1]["validation_loss"]), 0.5)

    def test_early_stop_resume_after_decision_does_not_train_extra_batches(self):
        import pipeline.training as training_module
        original_save = training_module._atomic_torch_save
        def fail_final(payload, path):
            if Path(path).name == "model.pt":
                raise RuntimeError("interrupt committing final state")
            return original_save(payload, path)
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            base = Path(directory)
            common = {**self._early_stop_options(), "checkpoint_dir": base / "checkpoints", "early_stopping_monitor": "source_validation_loss",
                      "validation_callback": lambda *args: {"loss": 0.5, "ap": 0.01, "roc_auc": 0.6}, "final_state_path": base / "model.pt"}
            with patch("pipeline.training._atomic_torch_save", side_effect=fail_final):
                with self.assertRaisesRegex(RuntimeError, "final state"):
                    training_module.train_phase(make_model("jepa_full"), **common)
            summary = training_module.train_phase(make_model("jepa_full"), **{
                **common, "resume": True, "source_batch": lambda update: self.fail("Must preserve the saved stop decision")})
            payload = torch.load(base / "model.pt", weights_only=False)
        self.assertEqual((summary["resumed_from_update"], summary["updates"]), (8, 8))
        self.assertTrue(summary["early_stopped"])
        self.assertTrue(summary["final_metrics"])
        self.assertEqual(summary["best_validation_score"], 0.5)
        self.assertEqual(summary["best_validation_pr_auc"], 0.01)
        self.assertEqual(payload["completed_updates"], 8)

    def test_runner_warmup_is_fixed_and_early_stopped_uda_receipt_is_reusable(self):
        from pipeline.runner import _run_phase
        data = self.config.to_dict()
        data.pop("model_architecture", None)
        data["training"].update(continuation_epochs=30, early_stopping_min_epochs=3, early_stopping_patience=2)
        config = PipelineConfig.from_dict(data)
        def batch(update):
            return {"x": torch.full((4, 25, 128), 0.1), "y": torch.tensor([0, 1, 0, 1]),
                    "coordinate_trace_fingerprint": str(update), "sampler_epoch": update,
                    "sampler_batch": 1, "sampler_batch_count": 1}
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            model = make_model("direct")
            common = dict(root=Path(directory), source_batch=batch,
                          training_identity={"source_group_id": "early", "downstream_seed": 42},
                          runtime=SimpleNamespace(class_weights=torch.ones(2), frozen_models={}),
                          frozen_model=None, config=config, device="cpu", resume=False, scope="MAIN",
                          context={"family_id": "direct"}, validation_callback=lambda *args: {"loss": 1.0, "ap": 0.2, "roc_auc": 0.5})
            _, warmup = _run_phase(job_key="warmup", model=model, phase="source_warmup", algorithm="source_only",
                                   update_count=10, target_batch=None, **common)
            self.assertEqual(warmup["epochs_completed"], 10)
            self.assertFalse(warmup["early_stopped"])
            da = branch_from_shared_warmup(model, "direct", "dann", branch_seed=42)
            args = dict(job_key="dann", phase="da_continuation", algorithm="dann", update_count=30,
                        target_batch=lambda update: {k: v for k, v in batch(update).items() if k != "y"}, **common)
            path, summary = _run_phase(model=da, **args)
            self.assertEqual((summary["updates"], summary["epochs_completed"]), (3, 3))
            self.assertTrue(summary["early_stopped"])
            _, reused = _run_phase(model=make_model("direct", "dann"), **args)
            self.assertEqual(reused["model_state_sha256"], summary["model_state_sha256"])
            self.assertTrue(path.is_file())

    def test_early_stop_config_validates_new_settings_and_keeps_old_configs_unchanged(self):
        for changes in ({"early_stopping_enabled": 1}, {"early_stopping_min_epochs": -1},
                        {"early_stopping_min_epochs": 101}, {"early_stopping_monitor": "target_loss"}):
            data = self.config.to_dict()
            data["training"].update(changes)
            with self.assertRaises(PipelineConfigError):
                PipelineConfig.from_dict(data)
        data = self.config.to_dict()
        data["training"].pop("early_stopping_enabled")
        data["training"].pop("early_stopping_min_epochs")
        data["training"].pop("early_stopping_monitor")
        restored = PipelineConfig.from_dict(data).to_dict()
        self.assertEqual(data, restored)

    def test_keyboard_interrupt_preserves_committed_model_and_sampler(self):
        from pipeline.training import train_phase
        class Factory:
            def __init__(self): self.cursor = 0
            def __call__(self, update):
                self.cursor = update
                return {"x": torch.ones(4, 128) * update, "y": torch.tensor([0, 1, 0, 1]),
                        "coordinate_trace_fingerprint": str(update)}
            def state_dict(self): return {"cursor": self.cursor}
            def load_state_dict(self, state): self.cursor = state["cursor"]
        args = dict(phase="source_warmup", algorithm="source_only", update_count=4,
                    training_identity={"source_group_id": "interrupt", "downstream_seed": 42},
                    learning_rate=1e-3, weight_decay=0., grad_clip=1., da_lambda=0.,
                    class_weights=torch.ones(2), device="cpu", checkpoint_interval=2,
                    heartbeat_seconds=1e-9)
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            root = Path(directory)
            seed_everything(7)
            continuous = make_model("jepa_full", "source_only")
            train_phase(continuous, source_batch=Factory(), **args)
            seed_everything(7)
            resumed = make_model("jepa_full", "source_only")
            def interrupt(event):
                if event["update"] == 2: raise KeyboardInterrupt()
            with self.assertRaises(KeyboardInterrupt):
                train_phase(resumed, source_batch=Factory(), checkpoint_dir=root,
                            progress_callback=interrupt, **args)
            saved = torch.load(root / "latest.pt", map_location="cpu", weights_only=False)
            self.assertEqual(saved["completed_update"], 2)
            self.assertEqual(saved["source_sampler_state"]["cursor"], 2)
            # Missing latest must recover previous, not restart with an old CSV.
            (root / "latest.pt").unlink()
            train_phase(resumed, source_batch=Factory(), checkpoint_dir=root, resume=True, **args)
            for key, value in continuous.state_dict().items():
                self.assertTrue(torch.equal(value, resumed.state_dict()[key]), key)

    def test_label_access_uses_roles_even_when_specimen_mask_is_shared(self):
        metadata = {name: {"specimen": "Corrosion"} for name in ("fit", "cal", "target")}
        resolver = SourceAnnotationResolver(["fit"], source_calibration_ids=["cal"],
                                            scan_metadata=metadata,
                                            masks_by_specimen={"Corrosion": np.zeros((270, 270))})
        self.assertEqual(resolver.resolve("fit", role="source_fit", purpose="task_training").shape, (270, 270))
        for name, role in (("target", "target_adapt"), ("cal", "source_calibration")):
            with self.assertRaises(DataAccessError):
                resolver.resolve(name, role=role, purpose="task_training")
        with self.assertRaises(DataAccessError):
            validate_stage_access("target_query", "source_warmup")
        validate_stage_access("target_query", "locked_prediction", model_locked=True)

    def test_source_selection_labels_are_available_only_for_diagnostics_and_validation(self):
        mask = np.zeros((270, 270), dtype=np.uint8)
        mask[0, 0] = 1
        resolver = SourceAnnotationResolver([], source_selection_ids=["selection"],
            scan_metadata={"selection": {"specimen": "Corrosion"}}, masks_by_specimen={"Corrosion": mask})
        provider = CoordinateBatchProvider(role="source_selection", stage="source_validation",
            scan_ids=["selection"], scan_metadata={"selection": {"specimen": "Corrosion"}},
            arrays_by_id={}, representation="latent_128", annotation_resolver=resolver,
            coordinate_feature_loader=lambda trace: np.zeros((len(trace.scan_ids), 128), dtype=np.float32))
        trace = CoordinateTrace("g", 42, "source_validation", 1, ("selection",), (0,), (0,))
        batch = provider.batch(trace, labels=True, label_purpose="checkpoint_selection")
        self.assertEqual(batch["y"].tolist(), [1])
        with self.assertRaises(DataAccessError):
            provider.batch(trace, labels=True, label_purpose="task_training")
        with self.assertRaises(DataAccessError):
            resolver.resolve("selection", role="source_selection", purpose="task_training")

    def test_source_sample_validation_accepts_direct_raw_patch_batches(self):
        labels = np.asarray([0, 1, 0], dtype=np.int8)
        self.assertTrue(_valid_source_sample_batch(np.zeros((3, 25, 128), dtype=np.float32), labels))
        self.assertTrue(_valid_source_sample_batch(np.zeros((3, 5, 5, 128), dtype=np.float32), labels))
        self.assertTrue(_valid_source_sample_batch(np.zeros((3, 128), dtype=np.float32), labels))
        self.assertFalse(_valid_source_sample_batch(np.zeros((2, 25, 128), dtype=np.float32), labels))
        invalid = np.zeros((3, 25, 128), dtype=np.float32)
        invalid[0, 0, 0] = np.inf
        self.assertFalse(_valid_source_sample_batch(invalid, labels))

    def test_latent_models_are_deterministic_and_branches_share_task_weights(self):
        seed_everything(42)
        first = make_model("jepa_restricted", "source_only")
        seed_everything(42)
        second = make_model("jepa_restricted", "source_only")
        for key, value in first.state_dict().items():
            self.assertTrue(torch.equal(value, second.state_dict()[key]), key)
        branch = branch_from_shared_warmup(first, "jepa_restricted", "dann", branch_seed=17)
        for key, value in first.state_dict().items():
            self.assertTrue(torch.equal(value, branch.state_dict()[key]), key)
        first.eval()
        features = torch.arange(256, dtype=torch.float32).reshape(2, 128)
        self.assertTrue(torch.equal(first.adapter(features), features))
        self.assertFalse(any("jepa" in name for name, _ in branch.named_parameters()))

    def test_runtime_provides_source_selection_metadata_to_diagnostics(self):
        from pipeline.runtime import ContextRuntime
        mask = np.zeros((270, 270), dtype=np.int8)
        mask[100:110, 100:110] = 1
        inv = {"transform_csv_sha256": "a" * 64, "transform_csv": "fixture.csv",
               "scans": [{"scan_id": name, "metadata": {"specimen": "Corrosion"}}
                         for name in ("fit", "selection", "calibration")]}
        group = {"source_group_id": "fixture", "source_fit_files": ["fit"],
                 "source_selection_files": ["selection"], "source_calibration_files": ["calibration"]}
        with patch("pipeline.runtime.validate_run_root"), \
                patch("pipeline.runtime.CanonicalCoordinateTransformer", return_value=SimpleNamespace(csv_sha256="a" * 64)), \
                patch.object(ContextRuntime, "_load_or_fit_source_reference", return_value={"bg_energy": 1.0}), \
                patch("pipeline.runtime.np.load", return_value=mask):
            runtime = ContextRuntime(self.config, inv, group, None, project_root=ROOT,
                                     campaign_root=ROOT / "fixture", device="cpu", frozen_models={})
        resolved = runtime.annotation_resolver.resolve("selection", role="source_selection", purpose="source_diagnostic")
        self.assertTrue(np.array_equal(resolved, mask))
        selected = runtime.annotation_resolver.resolve(
            "selection", role="source_selection", purpose="checkpoint_selection")
        self.assertTrue(np.array_equal(selected, mask))
        with self.assertRaises(DataAccessError):
            runtime.annotation_resolver.resolve("calibration", role="source_calibration", purpose="source_diagnostic")

    def test_bundle_reloads_without_original_training_directory(self):
        from pipeline.deployment.bundle import export_bundle, load_bundle
        seed_everything(42)
        model = make_model("direct", "source_only").eval()
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            bundle = Path(directory) / "bundle"
            export_bundle(bundle, model_state=model.state_dict(), family_id="direct", algorithm="source_only",
                          model_state_sha256=compute_module_state_sha256(model), feature_contract={},
                          source_reference={}, calibration={}, provenance={},
                          sizing_feature_encoder_state=model.encoder.state_dict(),
                          sizing_feature_encoder_contract={"kind": "direct_encoder",
                              "state_sha256": compute_module_state_sha256(model.encoder)})
            restored, manifest = load_bundle(bundle)
            self.assertFalse(manifest["contains_ground_truth"])
            self.assertEqual(compute_module_state_sha256(model), compute_module_state_sha256(restored))

    def test_direct_independent_cnn_backbone_receives_gradients(self):
        model = make_model("direct", "dann").train()
        x = torch.randn(6, 25, 128)
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 0, 1, 0, 1]))
        loss.backward()
        gradients = [parameter.grad for parameter in model.encoder.parameters()]
        self.assertTrue(all(gradient is not None for gradient in gradients))
        self.assertTrue(any(torch.isfinite(gradient).all() and gradient.abs().sum() > 0 for gradient in gradients))
        self.assertIsInstance(model.encoder.backbone[0], torch.nn.Conv1d)

    def test_saved_prediction_scores_without_loading_a_model(self):
        from pipeline.pilot import _commit_prediction
        from evaluation.score import score_prediction
        runtime = SimpleNamespace(arm={"study_id": "AXIS"}, arm_id="fixture", source_group_id="group",
                                  scan_by_id={"scan": {"metadata": {"specimen": "Corrosion"}, "sha256": "a" * 64}})
        mask = np.zeros((270, 270), dtype=np.int8)
        mask[100:110, 100:110] = 1
        values = np.where(mask == 1, 0.9, 0.1).astype(np.float32)
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            base = Path(directory)
            np.save(base / "gt.npy", mask)
            _commit_prediction(runtime=runtime, scan_id="scan", family="direct", algorithm="source_only",
                               scope="MAIN", map_path=base / "probabilities.npy", probability_map=values,
                               model_state_sha256="b" * 64, threshold=0.5, target_role="target_eval")
            with patch("torch.load", side_effect=AssertionError("scorer loaded a model")):
                result = score_prediction(base / "prediction_manifest.json", base / "gt.npy", expected_role="target_eval")
            self.assertGreater(result["metrics"]["iou"], 0.99)

    def test_readout_commits_target_prediction_before_scoring(self):
        events = []
        runtime = SimpleNamespace()
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            base = Path(directory)
            def commit(**kwargs):
                events.append(("commit", kwargs["extra_manifest"].get("target_labels_opened")))
                return {"prediction_committed": True}
            def score(path, gt_path, **kwargs):
                events.append(("score", path.name))
                return {"score_id": "fixture", "metrics": {"ap": 0.5}}
            with patch("pipeline.evaluation._commit_prediction", side_effect=commit), \
                 patch("pipeline.evaluation.score_prediction", side_effect=score):
                result = _commit_and_score_readout(runtime=runtime, scan_id="target", family="jepa_full",
                    readout_kind="normal_only_mahalanobis", map_path=base / "probabilities.npy",
                    score_map=np.zeros((270, 270), dtype=np.float32), model_state_sha256="a" * 64,
                    threshold=0.4, seed=42, provenance={"fit_role": "source_fit"}, gt_path=base / "gt.npy")
            self.assertEqual(events[0], ("commit", False))
            self.assertEqual(events[1][0], "score")
            self.assertEqual(result["scored"]["score_id"], "fixture")

    def test_normal_only_one_nearest_neighbor_readout_uses_source_reference(self):
        reference = np.asarray([[0.0, 0.0], [2.0, 0.0]], dtype=np.float32)
        query = np.asarray([[0.5, 0.0], [2.0, 3.0], [0.0, 1.0]], dtype=np.float32)
        distances = _nearest_source_normal_distance(query, reference, chunk_size=2)
        np.testing.assert_allclose(distances, [0.5, 3.0, 1.0], rtol=0, atol=1e-12)

    def test_tta_config_enables_source_validation_grid_and_both_modes(self):
        data = self.config.to_dict()
        data["tta"]["enabled"] = True
        parsed = PipelineConfig.from_dict(data).data["tta"]
        self.assertEqual(set(parsed["modes"]), {"offline", "online"})
        self.assertTrue(parsed["candidate_learning_rates"])
        self.assertTrue(parsed["candidate_updates_per_scan"])
        self.assertTrue(parsed["candidate_batch_sizes"])

    def test_source_selection_scores_only_after_committed_prediction(self):
        from pipeline.pilot import _commit_prediction
        from evaluation.score import score_prediction
        runtime = SimpleNamespace(arm={}, arm_id="source:group", source_group_id="group",
            scan_by_id={"scan": {"metadata": {"specimen": "Rivet_v1"}, "sha256": "c" * 64}})
        mask = np.zeros((270, 270), dtype=np.int8)
        mask[100:110, 100:110] = 1
        values = np.where(mask == 1, 0.9, 0.1).astype(np.float32)
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            base = Path(directory)
            np.save(base / "gt.npy", mask)
            _commit_prediction(runtime=runtime, scan_id="scan", family="direct",
                algorithm="source_only_tta_source_selection", scope="MAIN",
                map_path=base / "probabilities.npy", probability_map=values,
                model_state_sha256="d" * 64, threshold=0.5, target_role="source_selection")
            result = score_prediction(base / "prediction_manifest.json", base / "gt.npy",
                                      expected_role="source_selection")
            self.assertGreater(result["metrics"]["pr_auc"], 0.99)
            self.assertTrue(result["source_labels_opened_by_scorer"])
            self.assertFalse(result["target_labels_opened_by_scorer"])

    def test_tta_hyperparameters_are_selected_and_receipted_on_source_selection(self):
        data = self.config.to_dict()
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            temp_root = Path(directory)
            gt_root = temp_root / "gt"
            (gt_root / "rivet_v1").mkdir(parents=True)
            data["data_paths"]["gt_dir"] = str(gt_root)
            data["tta"].update({"candidate_learning_rates": [1e-4],
                                "candidate_updates_per_scan": [2],
                                "candidate_batch_sizes": [256]})
            config = PipelineConfig.from_dict(data)
            mask = np.zeros((270, 270), dtype=np.int8)
            mask[120:128, 120:128] = 1
            np.save(gt_root / "rivet_v1" / "rivet_v1_gt_mask.npy", mask)
            values = np.where(mask == 1, 0.9, 0.1).astype(np.float32)
            model = make_model("jepa_restricted", "source_only").eval()
            source_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            model_hash = compute_module_state_sha256(model)
            payload = {"model_state_dict": source_state, "model_state_sha256": model_hash}
            runtime = SimpleNamespace(
                source_group_id="group", source_group={"source_selection_files": ["heldout.tdms"]},
                arm={}, arm_id="source:group",
                scan_by_id={"heldout.tdms": {"metadata": {"specimen": "Rivet_v1"}, "sha256": "e" * 64}},
            )
            with patch("pipeline.evaluation._predict_complete_scan", return_value=(values, 1.25)):
                selected = _select_tta_hyperparameters(
                    config=config, output_root=temp_root / "main", runtime=runtime, family="jepa_restricted",
                    seed=42, model=model, payload=payload,
                    calibration={"identity_sha256": "f" * 64, "pixel_threshold": 0.5}, resume=False,
                )
            self.assertEqual({key: selected[key] for key in ("learning_rate", "updates_per_scan", "batch_size")},
                             {"learning_rate": 1e-4, "updates_per_scan": 2, "batch_size": 256})
            self.assertGreater(selected["selection_score"], 0.99)
            self.assertEqual(model_hash, compute_module_state_sha256(model))
            receipt = json.loads(Path(selected["selection_receipt"]).read_text(encoding="utf-8"))
            self.assertTrue(receipt["source_selection_labels_scored_after_prediction"])
            self.assertFalse(receipt["target_labels_used_for_fit_or_selection"])

    def test_tta_updates_only_head_norm_and_reset_restores_source_state(self):
        for family, input_shape in (("direct", (8, 25, 128)),
                                    ("jepa_restricted", (8, 128))):
            with self.subTest(family=family):
                model = make_model(family, "source_only").eval()
                source = {key: value.detach().clone() for key, value in model.state_dict().items()}
                optimizer = reset_entropy_tta(model, source, 1e-3)
                expected = {id(model.detection_head.norm.weight), id(model.detection_head.norm.bias)}
                actual = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
                self.assertEqual(actual, expected)
                entropy_update(model, optimizer, [torch.randn(*input_shape)])
                self.assertTrue(any(not torch.equal(value, model.state_dict()[key])
                                    for key, value in source.items()
                                    if key in {"detection_head.norm.weight", "detection_head.norm.bias"}))
                reset_entropy_tta(model, source, 1e-3)
                for key, value in source.items():
                    self.assertTrue(torch.equal(value, model.state_dict()[key]), key)

    def test_online_tta_prediction_is_fsynced_and_journaled_before_update(self):
        import pipeline.pilot as pilot_module

        features = np.zeros((270, 270, 128), dtype=np.float32)
        runtime = SimpleNamespace(
            source_group_id="online-fixture",
            scan_by_id={"scan": {"metadata": {"specimen": "Rivet_v1"}, "sha256": "a" * 64}},
            arrays_for=lambda family, role: {"scan": features},
        )
        model = make_model("jepa_full", "source_only").eval()
        source_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        events = []
        original_update = pilot_module.entropy_update
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            trace_root = Path(directory) / "online_trace"
            journal_path = trace_root / "online_prediction_journal.jsonl"

            def check_commit_before_update(candidate, optimizer, batches):
                records = [json.loads(line) for line in journal_path.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(records[-1]["batch"], 0)
                self.assertTrue(records[-1]["prediction_persisted_before_update"])
                events.append(("prediction_commit", records[-1]["batch"]))
                value = next(iter(batches))
                result = original_update(candidate, optimizer, [value[:4]])
                events.append(("entropy_update", 0))
                return result

            with patch.object(pilot_module, "entropy_update", side_effect=check_commit_before_update):
                probability_map, _ = pilot_module._predict_complete_scan(
                    runtime=runtime, family="jepa_full", role="target_eval", scan_id="scan",
                    model=model, downstream_seed=42, batch_size=50000, tta_mode="online",
                    tta_learning_rate=1e-3, tta_updates=1, episodic_reset=True,
                    tta_initial_state=source_state, online_prediction_dir=trace_root,
                    tta_state_path=trace_root / "downstream_tta_state.pt",
                )
            self.assertEqual(events, [("prediction_commit", 0), ("entropy_update", 0)])
            records = [json.loads(line) for line in journal_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(records), 2)
            staged = np.load(trace_root / "online_predictions_stage.npy", mmap_mode="r", allow_pickle=False)
            first = np.ascontiguousarray(staged.reshape(-1)[:50000], dtype=np.float32)
            self.assertEqual(hashlib.sha256(first.tobytes()).hexdigest(), records[0]["prediction_sha256"])
            staged._mmap.close()
            saved = torch.load(trace_root / "downstream_tta_state.pt", map_location="cpu", weights_only=False)
            self.assertEqual(saved["adapted_updates"], 1)
            self.assertEqual(saved["tta_mode"], "online")
            restored = make_model("jepa_full", "source_only")
            restored.load_state_dict(saved["model_state_dict"], strict=True)
            self.assertEqual(compute_module_state_sha256(model), compute_module_state_sha256(restored))

    def test_sizing_asymmetric_na_keeps_scan_and_stratifies_liftoff(self):
        base = {"study_id": "AXIS", "arm_id": "sensor:a->b", "source_group_id": "g",
                "family_id": "direct", "downstream_seed": 42, "scan_id": "s", "panel": "target_query",
                "sensor": "TMR", "waveform": "Square", "liftoff": "z2", "specimen": "Corrosion"}
        rows = [{**base, "algorithm": "source_only", "metrics": {"iou": 0.2, "sizing": {"raw": {"mae_mm": None}}}},
                {**base, "algorithm": "dann", "metrics": {"iou": 0.4, "sizing": {"raw": {"mae_mm": 1.2}}}}]
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            root = Path(directory)
            _write_score_tables(root, rows)
            with (root / "reports" / "paired_scan_deltas.csv").open(encoding="utf-8", newline="") as stream:
                deltas = {row["metric"]: row for row in csv.DictReader(stream)}
            self.assertEqual(deltas["sizing.raw.mae_mm"]["reason"], "BASELINE_NA")
            self.assertEqual(deltas["sizing.raw.mae_mm"]["signed_gain_positive_is_better"], "")
            self.assertAlmostEqual(float(deltas["iou"]["signed_gain_positive_is_better"]), 0.2)
            with (root / "reports" / "liftoff_metrics.csv").open(encoding="utf-8", newline="") as stream:
                conditions = list(csv.DictReader(stream))
            self.assertEqual({row["condition_value"] for row in conditions}, {"z2"})
            self.assertTrue(any(row["aggregation"] == "condition_seed_macro" for row in conditions))
            with (root / "reports" / "aggregate_metrics.csv").open(encoding="utf-8", newline="") as stream:
                unavailable = [row for row in csv.DictReader(stream) if row["aggregation"] == "arm_scan_macro"
                               and row["algorithm"] == "source_only" and row["metric"] == "sizing.raw.mae_mm"]
            self.assertEqual(len(unavailable), 1)
            self.assertEqual((unavailable[0]["mean"], unavailable[0]["valid_scan_count"]), ("", "0"))

    def test_projection_uses_epoch_updates_instead_of_legacy_placeholders(self):
        from pipeline.pilot import _pilot_resource_worksheet
        phases = ("source_warmup", "source_only_continuation", "da_continuation")
        totals = dict(zip(phases, (100, 200, 400)))
        result = _pilot_resource_worksheet(
            runs=[{"phase": phase, "updates": 10, "wall_seconds": 20., "family_id": "direct",
                   "source_samples_seen": 9, "target_samples_seen": 7} for phase in phases],
            matrix_budget={"source_warmup_jobs": 1, "source_only_continuation_jobs": 1, "da_continuation_jobs": 2},
            source_batch_size=64, target_batch_size=64, main_warmup_updates=1, main_continuation_updates=1,
            cache_bytes=0, pilot_output_bytes=0, peak_gpu_memory_bytes=None, peak_cpu_memory_bytes=None,
            prediction=None, phase_update_totals=totals)
        self.assertEqual(result["walltime_projection"]["projected_main_train_seconds"], 1400.)
        self.assertEqual(result["phase_measurements"]["source_warmup"]["source_coordinate_samples"], 9)

    def test_runner_phase_receipts_round_trip_full_epoch_budgets(self):
        from pipeline.runner import _run_phase
        def batch(update):
            return {"x": torch.ones(4, 25, 128) * 0.1, "y": torch.tensor([0, 1, 0, 1]),
                    "coordinate_trace_fingerprint": str(update), "sampler_epoch": update,
                    "sampler_batch": 1, "sampler_batch_count": 1}
        runtime = SimpleNamespace(class_weights=torch.ones(2), frozen_models={})
        model = make_model("direct", "source_only")
        legacy_data = self.config.to_dict()
        legacy_data.pop("model_architecture", None)
        legacy_data["training"].update(warmup_epochs=5, continuation_epochs=30)
        legacy_data["training"].pop("early_stopping_enabled", None)
        legacy_data["training"].pop("early_stopping_min_epochs", None)
        legacy_data["training"].pop("early_stopping_monitor", None)
        legacy_config = PipelineConfig.from_dict(legacy_data)
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            common = dict(root=Path(directory), source_batch=batch, target_batch=None, algorithm="source_only",
                          training_identity={"source_group_id": "fixture", "downstream_seed": 42},
                          runtime=runtime, frozen_model=None, config=legacy_config, device="cpu", resume=False,
                          scope="MAIN", context={"family_id": "direct"}, validation_callback=lambda *args: 0.5)
            for phase, epochs in (("source_warmup", 5), ("source_only_continuation", 30)):
                path, summary = _run_phase(job_key=phase, model=model, phase=phase, update_count=epochs, **common)
                self.assertEqual(summary["epochs_completed"], epochs)
                self.assertEqual(summary["updates"], epochs)
                self.assertFalse(summary["early_stopped"])
                _, reused = _run_phase(job_key=phase, model=make_model("direct", "source_only"),
                                       phase=phase, update_count=epochs, **common)
                self.assertEqual(summary["model_state_sha256"], reused["model_state_sha256"])

    def test_planned_samples_include_short_source_and_cycled_target_batches(self):
        from pipeline.providers import grid_schedule_sample_count
        # Each stride-270 grid contains one center per scan: source batches 2+1,
        # target batches 1 then 1 from its next epoch.
        self.assertEqual(grid_schedule_sample_count(3, 270, 2, 2), 3)
        self.assertEqual(grid_schedule_sample_count(1, 270, 2, 2), 2)
        updates = grid_epoch_update_count(21, 4, 64, 30)
        exact = sum(21 * len(range((epoch % 16) // 4, 270, 4)) * len(range(epoch % 4, 270, 4))
                    for epoch in range(30))
        self.assertEqual(grid_schedule_sample_count(21, 4, 64, updates), exact)

    def test_score_tables_keep_frozen_offline_online_variants_separate(self):
        rows = []
        base = {"study_id": "AXIS", "arm_id": "sensor:a->b", "source_group_id": "g",
                "family_id": "jepa_full", "algorithm": "source_only", "downstream_seed": 42,
                "scan_id": "scan", "panel": "target_query", "score_id": "score",
                "checkpoint_candidate_id": "pin", "pretraining_scope": "full",
                "downstream_head_policy": "new", "source_fit_files": "[]", "target_eval_files": "[]"}
        for variant, value in (("frozen", 0.2), ("affine_offline", 0.3), ("affine_online", 0.1)):
            rows.append({**base, "evaluation_variant": variant, "prediction_seconds": value * 10,
                         "metrics": {"pixel": {"iou": value}}})
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            counts = _write_score_tables(Path(directory), rows)
            self.assertEqual(counts["scan_metric_rows"], 3)
            self.assertEqual(counts["paired_delta_rows"], 2)
            with (Path(directory) / "reports" / "paired_scan_deltas.csv").open(encoding="utf-8") as stream:
                variants = {row["evaluation_variant"] for row in csv.DictReader(stream)}
            self.assertEqual(variants, {"affine_offline", "affine_online"})
            with (Path(directory) / "reports" / "prediction_costs.csv").open(encoding="utf-8") as stream:
                costs = {row["evaluation_variant"]: float(row["mean_prediction_seconds_per_scan"])
                         for row in csv.DictReader(stream)}
            self.assertEqual(costs, {"frozen": 2.0, "affine_offline": 3.0, "affine_online": 1.0})

    def test_score_tables_partition_target_groups_and_preserve_sizing_na(self):
        rows = []
        shared = {"study_id": "AXIS", "arm_id": "sensor:a->b", "source_group_id": "g",
                  "family_id": "jepa_full", "downstream_seed": 7, "score_id": "score",
                  "checkpoint_candidate_id": "exp71a", "pretraining_scope": "full",
                  "downstream_head_policy": "new_source_fit", "source_fit_files": "[\"s1\"]",
                  "target_eval_files": "[\"t1\",\"t2\"]"}
        for scan_id, panel in (("t1", "target_adapt"), ("t2", "target_query")):
            for algorithm, iou in (("source_only", 0.4), ("dann", 0.5)):
                rows.append({**shared, "algorithm": algorithm, "scan_id": scan_id, "panel": panel,
                    "metrics": {"iou": iou, "max_f1": 0.7, "threshold": 0.3, "detection_count": 2,
                                "sizing": {"mae_mm": None, "status": "NA", "reason": "NO_VALID_OBJECTS"}}})
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            root = Path(directory)
            counts = _write_score_tables(root, rows)
            self.assertEqual(counts["scan_metric_rows"], 4)
            self.assertEqual(counts["paired_delta_rows"], 6)
            with (root / "reports" / "target_adapt_metrics.csv").open(encoding="utf-8", newline="") as stream:
                adapt = list(csv.DictReader(stream))
            with (root / "reports" / "target_query_metrics.csv").open(encoding="utf-8", newline="") as stream:
                query = list(csv.DictReader(stream))
            self.assertEqual({row["scan_id"] for row in adapt}, {"t1"})
            self.assertEqual({row["scan_id"] for row in query}, {"t2"})
            self.assertTrue(all(row["sizing.status"] == "NA" and
                                row["sizing.reason"] == "NO_VALID_OBJECTS" for row in adapt + query))
            with (root / "reports" / "paired_scan_deltas.csv").open(encoding="utf-8", newline="") as stream:
                deltas = list(csv.DictReader(stream))
            self.assertEqual({row["metric"] for row in deltas}, {"iou", "max_f1", "sizing.mae_mm"})
            self.assertTrue(all(row["pair_status"] == "NA" and row["signed_gain_positive_is_better"] == ""
                                for row in deltas if row["metric"] == "sizing.mae_mm"))
            self.assertTrue(all(row["oracle_target_metric"] == "True" for row in deltas
                                if row["metric"] == "max_f1"))

    def test_tta_plan_and_budget_add_separate_mode_cells(self):
        data = self.config.to_dict()
        data["studies"] = ["axis_all_ordered_pairs"]
        data["families"] = ["direct"]
        data["algorithms"] = ["source_only"]
        data["downstream_seeds"] = [42]
        data["tta"].update({"enabled": True, "candidate_learning_rates": [1e-4],
                            "candidate_updates_per_scan": [2], "candidate_batch_sizes": [512]})
        config = PipelineConfig.from_dict(data)
        roles = build_roles(inventory(), config.data["studies"])
        budget = build_matrix_budget(config, roles)
        self.assertEqual(budget["prediction_cells"], 18 + 18 * 2)
        self.assertEqual(budget["scan_predictions"], 486 + 486 * 2)
        self.assertEqual(budget["tta_hyperparameter_selection_scan_predictions"], 27)
        dag = expand_dag(config, roles)
        self.assertEqual(dag["stage_counts"]["tta_prediction"], 18 * 2)
        self.assertEqual(dag["stage_counts"]["tta_hyperparameter_selection"], len(roles["source_groups"]))
        tta_jobs = [job for job in dag["jobs"] if job["stage"] == "tta_prediction"]
        self.assertEqual({job["mode"] for job in tta_jobs}, {"offline", "online"})

    def test_grid_training_plan_records_source_selection_checkpoint_access(self):
        data = self.config.to_dict()
        data["studies"] = ["axis_all_ordered_pairs"]
        data["families"] = ["direct"]
        data["algorithms"] = ["source_only"]
        data["downstream_seeds"] = [42]
        data["training"].update({"grid_stride": 3, "warmup_epochs": 5, "continuation_epochs": 30})
        config = PipelineConfig.from_dict(data)
        roles = build_roles(inventory(), config.data["studies"])
        dag = expand_dag(config, roles)
        warmup = next(job for job in dag["jobs"] if job["stage"] == "source_warmup")
        self.assertIn("source_selection_files", warmup["role_ids"])
        self.assertEqual(warmup["access_contract"]["checkpoint_selection"],
                         "mean_source_selection_pixel_pr_auc")
        self.assertEqual(warmup["access_contract"]["validation_frequency"], "every_source_epoch")

    def test_restricted_checkpoint_is_optional_for_direct_full_campaign(self):
        data = self.config.to_dict()
        self.assertEqual(data["families"], ["direct", "jepa_full"])
        self.assertEqual(set(data["pretrained_models"]), {"full"})
        config = PipelineConfig.from_dict(data)
        roles = build_roles(inventory(), config.data["studies"])
        dag = expand_dag(config, roles)
        feature_jobs = [job for job in dag["jobs"]
                        if job["stage"] in {"source_latent_features", "target_adapt_features"}]
        self.assertTrue(feature_jobs)
        self.assertEqual({job["cohort"] for job in feature_jobs}, {"full"})
        invalid = config.to_dict()
        invalid["families"].append("jepa_restricted")
        with self.assertRaises(PipelineConfigError):
            PipelineConfig.from_dict(invalid)

    def test_bounded_pilot_selects_only_representative_arms_for_configured_studies(self):
        from pipeline.pilot import _select_pilot_arms
        arms = [
            {"arm_id": "sensor:Hall_Pot_Core->TMR", "study_id": "AXIS"},
            {"arm_id": "sensor:TMR->Hall_Pot_Core", "study_id": "AXIS"},
        ]
        self.assertEqual([arm["arm_id"] for arm in _select_pilot_arms({"arms": arms})],
                         ["sensor:Hall_Pot_Core->TMR"])
        arms.append({"arm_id": "compound:SWL", "study_id": "COMPOUND"})
        self.assertEqual({arm["study_id"] for arm in _select_pilot_arms({"arms": arms})},
                         {"AXIS", "COMPOUND"})

    def test_pilot_phase_budgets_follow_configured_grid_epochs(self):
        arms = [{"arm_id": "a", "source_group_id": "g"}]
        groups = {"g": {"source_fit_files": ["s1", "s2"]}}
        training = {"source_batch_size": 128, "target_batch_size": 64,
                    "warmup_epochs": 2, "continuation_epochs": 3}
        counts = _pilot_phase_update_counts(arms, groups, training, grid_stride=3, fallback_updates=64)
        self.assertEqual(counts["a"], {"source_warmup": 254,
            "source_only_continuation": 381, "da_continuation": 381})
        short = _pilot_phase_update_counts(arms, groups, training, grid_stride=0, fallback_updates=4)
        self.assertEqual(set(short["a"].values()), {4})

    def test_smoke_cleanup_keeps_evidence_and_protects_production_cache(self):
        from pipeline.cli import _cleanup_smoke_cache
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            base = Path(directory)
            (base / "cache").mkdir()
            (base / "cache" / "temporary.npy").write_bytes(b"cache")
            (base / "smoke_evidence").mkdir()
            (base / "smoke_evidence" / "report.json").write_text("{}", encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                _cleanup_smoke_cache(base)
            self.assertFalse((base / "cache").exists())
            self.assertTrue((base / "smoke_evidence" / "report.json").is_file())
            (base / "cache").mkdir()
            (base / "main").mkdir()
            with contextlib.redirect_stdout(io.StringIO()):
                _cleanup_smoke_cache(base)
            self.assertTrue((base / "cache").is_dir())

    def test_failed_receipt_is_not_reported_as_completed_campaign(self):
        from pipeline.cli import handle_report
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            base = Path(directory)
            (base / "final_receipt.json").write_text(json.dumps({
                "status": "FAILED", "main_campaign_executed": True}), encoding="utf-8")
            args = SimpleNamespace(root=str(base), output=str(base / "reports"))
            with patch("pipeline.cli._resolve_root", return_value=base), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(handle_report(args), 0)
            report = json.loads((base / "reports" / "report.json").read_text(encoding="utf-8"))
            self.assertFalse(report["main_campaign_complete"])
            self.assertEqual(report["technical_status"], "FAILED")


    def test_matched_models_share_backbone_heads_initialization_and_tta_budget(self):
        from models.adaptation.models import MatchedResidualBackbone
        for algorithm in ("source_only", "deep_coral", "dann", "cdan_multilinear"):
            seed_everything(42)
            direct = make_model("direct", algorithm, architecture="matched_mlp").eval()
            seed_everything(42)
            latent = make_model("jepa_full", algorithm, architecture="matched_mlp").eval()
            self.assertIsInstance(direct.encoder.backbone, MatchedResidualBackbone)
            self.assertIsInstance(latent.adapter, MatchedResidualBackbone)
            for left, right in ((direct.encoder.backbone, latent.adapter),
                                (direct.detection_head, latent.task_head),
                                (direct.domain_head, latent.domain_head),
                                (direct.cdan_head, latent.cdan_head)):
                if left is None:
                    self.assertIsNone(right)
                    continue
                a, b = left.state_dict(), right.state_dict()
                self.assertEqual(set(a), set(b))
                self.assertTrue(all(torch.equal(a[key], b[key]) for key in a))
            self.assertEqual(direct.encoder.input_projection.in_features, 3200)
            self.assertEqual(latent.input_projection.in_features, 128)
            for model in (direct, latent):
                optimizer = prepare_entropy_tta(model, 1e-3)
                self.assertEqual(sum(p.numel() for g in optimizer.param_groups for p in g["params"]), 2048)

    def test_matched_models_keep_all_raw_values_and_latent_identity(self):
        seed_everything(7)
        model = make_model("direct", architecture="matched_mlp").eval()
        x = torch.randn(2, 25, 128)
        captured = []
        hook = model.encoder.input_projection.register_forward_pre_hook(lambda module, args: captured.append(args[0].clone()))
        actual = model(x)
        hook.remove()
        self.assertTrue(torch.equal(captured[0], x.flatten(1)))
        self.assertTrue(torch.equal(actual, model(x.reshape(2, 5, 5, 128))))
        self.assertFalse(torch.allclose(actual, model(x.flip(-1))))
        latent = make_model("jepa_full", architecture="matched_mlp").eval()
        z = torch.randn(4, 128)
        self.assertTrue(torch.equal(latent.forward_features(z), z))
        wrong = self.config.to_dict()
        wrong["model_architecture"] = "invalid"
        with self.assertRaises(PipelineConfigError):
            PipelineConfig.from_dict(wrong)

    def test_residual_models_preserve_time_order_and_latent_identity(self):
        seed_everything(7)
        model = make_model("direct", "source_only", architecture="pect_resnet").eval()
        x = torch.randn(2, 25, 128)
        with torch.inference_mode():
            actual = model.forward_features(x)
            self.assertEqual(actual.shape, (2, 128))
            self.assertFalse(torch.allclose(actual, model.forward_features(x.flip(-1))))
            swapped = x.clone()
            swapped[:, 0], swapped[:, 1] = x[:, 1], x[:, 0]
            self.assertFalse(torch.allclose(actual, model.forward_features(swapped)))
        latent = make_model("jepa_full", "source_only", architecture="pect_resnet").eval()
        z = torch.randn(4, 128)
        self.assertTrue(torch.equal(latent.forward_features(z), z))
        self.assertGreater(sum(p.numel() for p in model.parameters()), 10 * 58178)
        self.assertGreater(sum(p.numel() for p in latent.parameters()), 10 * 25218)

    def test_residual_uda_algorithms_have_finite_gradients_and_shared_warmup(self):
        from models.adaptation.methods import compute_erm_step, compute_coral_step, compute_dann_step, compute_cdan_step
        methods = {"source_only": compute_erm_step, "deep_coral": compute_coral_step,
                   "dann": compute_dann_step, "cdan_multilinear": compute_cdan_step}
        for family, architecture in itertools.product(("direct", "jepa_full"), ("pect_resnet", "matched_mlp")):
            seed_everything(42)
            warmup = make_model(family, "source_only", architecture=architecture).eval()
            source = torch.randn(3, 25, 128) if family == "direct" else torch.randn(3, 128)
            target = source + 0.2
            labels = torch.tensor([0, 1, 0])
            for algorithm, step in methods.items():
                branch = branch_from_shared_warmup(warmup, family, algorithm, branch_seed=43).eval()
                self.assertTrue(torch.equal(warmup(source), branch(source)))
                branch.train()
                loss, _ = (step(branch, source, labels) if algorithm == "source_only" else
                           step(branch, source, labels, target, da_coeff=0.01))
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                grads = [p.grad for p in branch.parameters() if p.grad is not None]
                self.assertTrue(grads and all(torch.isfinite(grad).all() for grad in grads))
                self.assertTrue(any(grad.abs().sum() > 0 for grad in grads))

    def test_residual_tta_updates_normalization_and_resets_exactly(self):
        for family, architecture in itertools.product(("direct", "jepa_full"), ("pect_resnet", "matched_mlp")):
            seed_everything(91)
            model = make_model(family, "source_only", architecture=architecture).eval()
            source = {name: value.detach().clone() for name, value in model.state_dict().items()}
            optimizer = prepare_entropy_tta(model, 1e-3)
            selected = {id(p) for group in optimizer.param_groups for p in group["params"]}
            allowed = {id(p) for module in model.modules() if isinstance(module, (torch.nn.GroupNorm, torch.nn.LayerNorm))
                       for p in module.parameters(recurse=False)}
            self.assertEqual(selected, allowed)
            self.assertGreater(sum(p.numel() for group in optimizer.param_groups for p in group["params"]), 256)
            x = torch.randn(3, 25, 128) if family == "direct" else torch.randn(3, 128)
            entropy_update(model, optimizer, [x])
            for name, p in model.named_parameters():
                if id(p) not in selected:
                    self.assertTrue(torch.equal(p, source[name]), name)
            reset = reset_entropy_tta(model, source, 1e-3)
            self.assertFalse(reset.state)
            self.assertTrue(all(torch.equal(value, model.state_dict()[name]) for name, value in source.items()))

    def test_residual_bundle_and_payload_load_strict_with_legacy_fallback(self):
        from pipeline.training import model_from_payload
        from pipeline.deployment.bundle import export_bundle, load_bundle, load_sizing_feature_encoder
        for family, architecture in itertools.product(("direct", "jepa_full"), ("pect_resnet", "matched_mlp")):
            model = make_model(family, "source_only", architecture=architecture).eval()
            payload = {"model_state_dict": model.state_dict(), "model_architecture": architecture,
                       "adapter_config": model.adapter_config.to_dict() if hasattr(model, "adapter_config") else None}
            restored = model_from_payload(family, "source_only", payload).eval()
            self.assertEqual(compute_module_state_sha256(model), compute_module_state_sha256(restored))
        architecture = self.config.data["model_architecture"]
        model = make_model("direct", "source_only", architecture=architecture).eval()
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            export_bundle(directory, model_state=model.state_dict(), family_id="direct", algorithm="source_only",
                          model_state_sha256=compute_module_state_sha256(model), feature_contract={},
                          source_reference={}, calibration={}, provenance={}, model_architecture=architecture,
                          sizing_feature_encoder_state=model.encoder.state_dict(), sizing_feature_encoder_contract={
                              "kind": "direct_encoder", "model_architecture": architecture,
                              "state_sha256": compute_module_state_sha256(model.encoder)})
            restored, manifest = load_bundle(directory)
            encoder = load_sizing_feature_encoder(directory)
            self.assertEqual(restored.architecture, architecture)
            self.assertEqual(compute_module_state_sha256(model.encoder), compute_module_state_sha256(encoder))
        legacy = make_model("direct", "source_only")
        restored = model_from_payload("direct", "source_only", {"model_state_dict": legacy.state_dict()})
        self.assertEqual(restored.architecture, "legacy")
        data = self.config.to_dict()
        data.pop("model_architecture")
        self.assertNotIn("model_architecture", PipelineConfig.from_dict(data).data)

    def test_rich_display_shares_live_region_and_orders_campaign_above_tasks(self):
        from rich.console import Console
        from pipeline.progress import ProgressDisplay, progress, set_context
        output, log = io.StringIO(), io.StringIO()
        display = ProgressDisplay(console=Console(file=output, width=120, force_terminal=True),
                                  stages=("metadata_preflight", "main_training", "evaluation"),
                                  log_stream=log, auto_refresh=False).start()
        try:
            display.set_stage("main_training")
            set_context(Model="Direct | DANN | seed 42", File="TMR | Corrosion | Chirp | z1")
            display.set_work(3, 20, "Training jobs")
            with progress(desc="UDA training", total=100, unit="batch") as train:
                train.set_epoch(7, 30, 25, 100)
                train.set_postfix({"loss": "0.45", "lr": "0.0004"}, refresh=False)
                with progress(range(2), desc="Source validation", unit="batch") as validation:
                    self.assertIs(train.display, validation.display)
                    self.assertIs(train.display.live, display.live)
                    for _ in validation:
                        pass
                frame = io.StringIO()
                Console(file=frame, width=120, force_terminal=False).print(display)
                text = frame.getvalue()
                self.assertLess(text.index("Campaign (stages)"), text.index("Model:"))
                self.assertIn("epoch 7/30", text)
                self.assertIn("loss=0.45", text)
                self.assertIn("TMR | Corrosion | Chirp | z1", text)
                self.assertNotIn("Source validation", text)
            self.assertFalse(display.handles)
            self.assertEqual(len(display.bars.tasks), 2)  # campaign + training jobs
        finally:
            display.close()
        self.assertNotIn("\x1b", log.getvalue())
        self.assertNotIn("HEARTBEAT", log.getvalue())

    def test_rich_failure_preserves_task_error_and_does_not_complete_campaign(self):
        from rich.console import Console
        import pipeline.progress as view
        output = io.StringIO()
        display = view.ProgressDisplay(console=Console(file=output, force_terminal=False),
                                       stages=("metadata_preflight", "main_training", "evaluation")).start()
        try:
            display.set_stage("main_training")
            with self.assertRaisesRegex(ValueError, "broken input"):
                with view.activity("Load TDMS", File="TMR | Corrosion | Chirp | z1"):
                    raise ValueError("broken input")
            display.close("FAILED")
            root_task = next(t for t in display.bars.tasks if t.id == display.campaign_id)
            self.assertEqual(root_task.completed, 1)
            self.assertIn("Load TDMS", display.error)
            self.assertIn("broken input", display.error)
            self.assertIsNone(view._display)
        finally:
            display.close("FAILED")
        self.assertNotIn("\x1b", output.getvalue())

    def test_rich_epoch_counter_resets_without_changing_training_update_cursor(self):
        from rich.console import Console
        from pipeline.progress import ProgressDisplay, progress
        display = ProgressDisplay(console=Console(file=io.StringIO(), force_terminal=False)).start()
        try:
            with progress(desc="Training", total=12, initial=5, unit="batch") as task:
                task.set_epoch(2, 4, 2, 3)
                task.update(1)
                row = next(t for t in display.bars.tasks if t.id == task.task_id)
                self.assertEqual((task.n, row.completed, row.total), (6, 2, 3))
                task.set_epoch(3, 4, 0, 3)
                row = next(t for t in display.bars.tasks if t.id == task.task_id)
                self.assertEqual((task.n, row.completed, row.total), (6, 0, 3))
            with progress(range(1, 5), desc="Early stop", total=4) as task:
                for update in task:
                    task.n = update
                    task.update(0)
                    if update == 2:
                        break
            self.assertEqual(task.n, 2)
        finally:
            display.close()

    def test_rich_collect_keeps_logs_plain_and_restores_streams(self):
        from pipeline.cli import handle_collect
        from pipeline.progress import progress, result_summary
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            root = Path(directory)
            args = SimpleNamespace(root="fixture", dry_run=False, selection_only=True, pilot_only=False, smoke=False)
            def collect(_):
                args._v4_heartbeat.set_stage("metadata_preflight", "")
                with progress(range(2), desc="Inventory", unit="file") as bar:
                    for _ in bar:
                        pass
                result_summary("CHECK | inventory complete")
                print("[literal] ordinary output")
                return 0
            stdout, stderr = io.StringIO(), io.StringIO()
            with patch("pipeline.cli._resolve_root", return_value=root), patch("pipeline.cli._handle_collect_logged", side_effect=collect):
                with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                    self.assertEqual(handle_collect(args), 0)
                    self.assertIs(sys.stdout, stdout)
                    self.assertIs(sys.stderr, stderr)
            self.assertEqual((root / "stdout.log").read_text(encoding="utf-8"), "[literal] ordinary output\n")
            plain_log = (root / "stderr.log").read_text(encoding="utf-8")
            self.assertIn("CHECK | inventory complete", plain_log)
            self.assertIn("CAMPAIGN | COMPLETE", plain_log)
            self.assertNotIn("\x1b", plain_log)
            self.assertNotIn("HEARTBEAT", plain_log)

    def test_rich_names_are_short_and_scores_preserve_na(self):
        from rich.console import Console
        from pipeline.progress import ProgressDisplay, file_label, model_label, show_scores, transfer_label
        name = "Hall_Air_Core/Rivet_v2/Gauss/hall_aircore_mixed_frontside_gaussian_300x300_z2_20260123_111111.tdms"
        self.assertEqual(file_label(name), "Hall Air | Rivet v2 | Gauss | z2")
        self.assertEqual(transfer_label("sensor:Hall_Air_Core->TMR"), "sensor: Hall Air -> TMR")
        self.assertEqual(model_label("direct", "cdan_multilinear", 42), "Direct | CDAN | seed 42")
        self.assertEqual(file_label("fake.tdms", {"specimen": "Corrosion"}), "fake.tdms")
        display = ProgressDisplay(console=Console(file=io.StringIO(), force_terminal=False)).start()
        try:
            show_scores(name, {"pr_auc": 0.5, "iou": None, "dice": 0.2, "sizing": {"status": "NA"}})
            self.assertIn("PR-AUC=0.5000", display.last_result)
            self.assertIn("IoU=NA", display.last_result)
            self.assertIn("sizing=NA", display.last_result)
        finally:
            display.close()


if __name__ == "__main__":
    unittest.main()
