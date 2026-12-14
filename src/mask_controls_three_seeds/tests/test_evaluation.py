"""Native NumPy trajectory tests; no trained model, optimizer or GPU execution.

The policy-action helper is replaced with explicit fixture actions, while the
actual frozen FOURWAY/physical cores perform all transitions and accounting.
These tests verify evaluation bookkeeping, not SB3 inference or learning.
All generated maps and cache artifacts live in temporary directories.
"""
import ast
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


PACKAGE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PACKAGE), str(PACKAGE / "runtime" / "none")]

import controls_evaluation as E
import cost11_fourway_core as fourway
import core_ch4_bounded_b6 as native
import core_ch4 as original_initial
import full_v2_utils as utils


def fixture_policy(action):
    def choose(_model, _obs, mask):
        if not bool(mask[action]):
            raise AssertionError("Fixture selected a masked action")
        probability = np.zeros(4)
        probability[action] = 1.0
        return action, probability
    return choose


class NativeEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.trainer = SimpleNamespace(
            ExperimentEnvConfig=native.ExperimentEnvConfig,
            make_core=fourway.wrap_factory(native.make_core),
        )
        self.rt = SimpleNamespace(trainer=self.trainer, initial=original_initial,
                                  core=fourway, utils=utils)
        self.job = json.loads((PACKAGE / "templates" / "none.json").read_text())
        self.job.update(seed=42, eval_threads=1)
        # Deliberately labelled fixture metadata; this never passes the actual
        # evaluate_job checkpoint gate or represents a production checkpoint.
        self.cp = dict(sha256="testfixture_only", num_timesteps=E.FINAL_STEPS)
        self.array = np.zeros((50, 50), np.uint8)
        self.array[2, 2] = 1
        self.array[2, 12] = 5
        self.rec = dict(map_id="integration-fixture",
                        sha256=utils.array_hash(self.array), source="synthetic",
                        split="test", pattern="fixture", tier="fixture")
        self.cfg = self.trainer.ExperimentEnvConfig(**self.job["spec"]["environment"])
        self.ic = E.initial_condition(self.rt, self.rec, self.array, self.cfg)

    def failed_trajectory(self):
        # Both mandatory cells share one row, so action 0 is always outside
        # their bounding box and must remain a timed invalid control attempt.
        with patch.object(E, "_policy_action", fixture_policy(0)):
            row, trace = E.evaluate_one(self.rt, self.job, None, self.rec,
                                        self.array, self.cp)
        E._check_cached(row, trace, self.job, self.rec, self.cp, self.ic, self.rt)
        return row, trace

    def complete_trajectory(self):
        job = json.loads((PACKAGE / "templates" / "boundary.json").read_text())
        job.update(seed=42)
        action = 3 if self.ic["start"][1] == 12 else 1
        with patch.object(E, "_policy_action", fixture_policy(action)):
            row, trace = E.evaluate_one(self.rt, job, None, self.rec,
                                        self.array, self.cp)
        E._check_cached(row, trace, job, self.rec, self.cp, self.ic, self.rt)
        return row, trace

    def test_invalid_stays_keep_heading_time_and_failures(self):
        row, trace = self.failed_trajectory()
        self.assertEqual(row["is_success"], 0)
        self.assertIsNone(row[E.LW])
        self.assertIsNone(row["completion_time_sec"])
        self.assertEqual(row["invalid_action_count"], 10)
        self.assertEqual(row["steps"], 10)
        self.assertEqual(row["valid_move_count"], 0)
        self.assertTrue(np.all(trace["positions"] == trace["positions"][0]))
        self.assertTrue(np.all(trace["headings"] == trace["headings"][0]))
        self.assertAlmostEqual(row["mission_time_sec"], 10 * 16 / 11.462)
        expected = (row["remaining_priority_mass"] / row["total_priority_mass"]
                    * (10 * 16 / 5.67))
        self.assertAlmostEqual(row[E.FIXED_LW], expected)
        self.assertGreater(row[E.FIXED_LW], row["censored_weighted_waiting_time_sec"])

    def test_boundary_completion_at_h_and_latency_identity(self):
        row, _ = self.complete_trajectory()
        self.assertEqual(row["is_success"], 1)
        self.assertEqual(row["invalid_action_count"], 0)
        self.assertEqual(row["steps"], row["max_steps"])
        self.assertEqual(row["steps"], 10)
        self.assertAlmostEqual(row[E.LW], row[E.FIXED_LW])

    def test_singleton_acknowledgment_executes_no_action(self):
        array = np.zeros((50, 50), np.uint8)
        array[2, 2] = 5
        rec = dict(self.rec, map_id="singleton-fixture", sha256=utils.array_hash(array))
        row, trace = E.evaluate_one(self.rt, self.job, None, rec, array, self.cp)
        ic = E.initial_condition(self.rt, rec, array, self.cfg)
        E._check_cached(row, trace, self.job, rec, self.cp, ic, self.rt)
        self.assertEqual(row["is_success"], 1)
        self.assertEqual(row["steps"], 0)
        self.assertEqual(row["mission_time_sec"], 0)
        self.assertEqual(row[E.FIXED_LW], 0)
        self.assertEqual(len(trace["actions"]), 0)

    def test_initial_condition_is_independent_of_training_seed(self):
        rows = []
        for seed in (8, 42, 77):
            job = dict(self.job, seed=seed)
            with patch.object(E, "_policy_action", fixture_policy(0)):
                row, _ = E.evaluate_one(self.rt, job, None, self.rec, self.array, self.cp)
            self.assertEqual(row["train_seed"], seed)
            rows.append(tuple(row[k] for k in ("start_r", "start_c", "start_heading",
                                              "initial_pair_id", "evaluation_seed", "initial_seed")))
        self.assertEqual(rows[0], rows[1])
        self.assertEqual(rows[1], rows[2])

    def cache_fixture(self, base):
        path = base / "fixture.npy"
        np.save(path, self.array)
        return dict(self.rec, path=str(path))

    def test_committed_cache_revalidates_and_skips_inference(self):
        with tempfile.TemporaryDirectory(prefix="controls-eval-qa-") as tmp:
            base = Path(tmp)
            rec = self.cache_fixture(base)
            with patch.object(E, "_policy_action", fixture_policy(0)):
                first, origin = E._map_result(self.rt, self.job, self.cp, rec, base,
                                              "fixture-identity", lambda: None)
            self.assertEqual(origin, "own_final40m_raw_inferred")

            def forbidden_model_load():
                raise AssertionError("Committed cache loaded a model")

            cached, origin = E._map_result(self.rt, self.job, self.cp, rec, base,
                                           "fixture-identity", forbidden_model_load)
            self.assertEqual(cached, first)
            self.assertEqual(origin, "committed_raw_reused")

    def test_changed_identity_and_corrupt_output_are_rejected(self):
        with tempfile.TemporaryDirectory(prefix="controls-eval-qa-") as tmp:
            base = Path(tmp)
            rec = self.cache_fixture(base)
            with patch.object(E, "_policy_action", fixture_policy(0)):
                E._map_result(self.rt, self.job, self.cp, rec, base,
                              "fixture-identity", lambda: None)
            with self.assertRaises(RuntimeError):
                E._map_result(self.rt, self.job, self.cp, rec, base,
                              "changed-identity", lambda: None)
            metrics = next((base / "maps").glob("*/raw_metrics.json"))
            metrics.write_text("{}")
            with self.assertRaises(RuntimeError):
                E._map_result(self.rt, self.job, self.cp, rec, base,
                              "fixture-identity", lambda: None)

    def test_summary_includes_failures_and_states_conditional_denominator(self):
        failed, _ = self.failed_trajectory()
        complete, _ = self.complete_trajectory()
        group = E.summarize([failed, complete], self.job, "test", self.cp)["groups"][0]
        self.assertEqual(group["n_maps"], 2)
        self.assertEqual(group["n_success"], 1)
        self.assertEqual(group["time_mean_n"], 1)
        self.assertAlmostEqual(group["mean_fixed_cap_weighted_first_visit_latency_sec"],
                               (failed[E.FIXED_LW] + complete[E.FIXED_LW]) / 2)

    def test_eight_initializations_match_exact_recovered_functions(self):
        source = (PACKAGE / "provenance" / "original_evaluation_ch4.py").read_text()
        parts = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)
                 and n.name in ("stable_seed", "initial_condition")]
        self.assertEqual(len(parts), 2)
        scope = dict(hashlib=hashlib, json=json, np=np, replace=replace,
                     ExperimentCore=original_initial.ExperimentCore)
        # Extract only these pure functions, avoiding the original module's
        # planner/trainer imports. Their AST bodies are not rewritten.
        exec(compile(ast.Module(body=parts, type_ignores=[]),
                     "exact-original-initialization", "exec"), scope)
        with tempfile.TemporaryDirectory(prefix="controls-init-qa-") as tmp:
            for index in range(8):
                with self.subTest(map=index):
                    array = np.random.default_rng(index).integers(0, 6, (50, 50), dtype=np.uint8)
                    path = Path(tmp) / f"{index}.npy"
                    np.save(path, array)
                    record = SimpleNamespace(path=path, sha256=utils.array_hash(array))
                    got = E.initial_condition(self.rt, vars(record), array, self.cfg)
                    expected = scope["initial_condition"](record, self.cfg,
                                                          "priority_mass", 0, 20260907)
                    self.assertEqual(got, expected)


if __name__ == "__main__":
    unittest.main()
