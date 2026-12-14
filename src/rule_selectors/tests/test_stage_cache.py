"""Small operational tests of the integrated v2 Raw/Refined cache boundary.

Native rollouts/refinement and historical gates are deliberately tiny fixtures;
these tests exercise real runner control flow, receipts, npz hashes, audit hashes,
stopped-state reporting and restart reuse without running benchmark maps.
"""
import contextlib
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest import mock

import numpy as np

P = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P))
SPEC = importlib.util.spec_from_file_location("selector_stage_cache_test_runner", P / "run_mask_only.py")
R = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = R
SPEC.loader.exec_module(R)


class FixtureRefinementError(RuntimeError):
    pass


class StageCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.out = self.root / R.OUT
        self.out.mkdir()
        self.rec = dict(map_id="fixture_validation_map", map_sha256="map-sha",
                        initial_pair_id="pair-sha", source="synthetic", split="validation",
                        pattern="fixture", tier="tier_1")
        self.gate_rec = dict(self.rec, map_id="fixture_gate_map", split="test")
        self.hashes = {"source.py": "frozen-test-source"}
        self.plan_id = R.digest(self.hashes)

    @staticmethod
    def trace():
        return dict(actions=np.asarray([1], np.uint8),
                    first_visit_time_sec=np.asarray([[0., 1.], [np.nan, np.nan]], np.float64))

    def row(self, rec, policy, seed, family, stage="Raw"):
        return dict(rec, policy=policy, rule_run_seed=seed, mask_family=family,
                    family=family, stage=stage, is_success=1, coverage_pct=100.,
                    T_sec=1., Lw_sec=.5, J_sec=.75, Tdagger_sec=1., Ltilde_sec=.5,
                    Jdagger_sec=.75, steps=1, turns=0)

    def runner_fixtures(self, stack, native, refine):
        gate = ModuleType("original_selector_gate")

        class GateMismatch(RuntimeError):
            pass

        gate.GateMismatch = GateMismatch
        # Keep the production 16-task gate count while avoiding real inference.
        tasks = [dict(record=self.gate_rec, policy=policy, rule_run_seed=42,
                      mask_family=family, reference_rows={"Raw": {}, "Refined": {}})
                 for _ in range(4) for family in ("strict", "relaxed")
                 for policy in ("original_random", "original_priority_greedy")]
        gate.frozen_gate_records = lambda records, historical: tasks
        gate.compare_historical = lambda row, expected: []
        stack.enter_context(mock.patch.dict(sys.modules, {"original_selector_gate": gate}))
        stack.enter_context(mock.patch.object(R, "verify_package", return_value=self.hashes))
        stack.enter_context(mock.patch.object(R, "records", return_value=[self.rec]))
        stack.enter_context(mock.patch.object(R, "independent_refs", return_value={}))
        stack.enter_context(mock.patch.object(R, "PHASES", ("relaxed_validation",)))
        stack.enter_context(mock.patch.object(R, "PHASE_COUNTS", {"relaxed_validation": 1}))
        stack.enter_context(mock.patch.object(R, "RELAXED_PLAN", (("priority_visited", (0,)),)))
        stack.enter_context(mock.patch.object(R, "csv_read", return_value=[]))
        stack.enter_context(mock.patch.object(R, "validate_map", return_value=np.ones((2, 2), np.uint8)))
        stack.enter_context(mock.patch.object(R, "make_upload"))
        stack.enter_context(mock.patch.object(R, "export_results"))
        stack.enter_context(mock.patch.object(R, "native_rollout", side_effect=native))
        stack.enter_context(mock.patch.object(R, "refine_route", side_effect=refine))
        summary = ModuleType("summarize_results")
        summary.summarize = lambda *args, **kwargs: None
        stack.enter_context(mock.patch.dict(sys.modules, {"summarize_results": summary}))

        def ready(root, observer, **kwargs):
            observer({"state": "ready", "reason": "fixture-only observation"}, 0.)

        stack.enter_context(mock.patch.object(R, "wait_until_ready", side_effect=ready))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))

    def test_refinement_failure_keeps_raw_and_restart_reuses_it(self):
        native_calls = []

        def native(array, rec, policy, seed, family):
            native_calls.append((rec["map_id"], policy, family))
            return self.row(rec, policy, seed, family), self.trace()

        def first_refinement(array, row, trace, family):
            if row["policy"] == "priority_visited":
                raise FixtureRefinementError("fixture refinement interruption")
            return dict(row, stage="Refined"), trace, {"fixture": True}, []

        with contextlib.ExitStack() as stack:
            self.runner_fixtures(stack, native, first_refinement)
            with self.assertRaisesRegex(FixtureRefinementError, "refinement interruption"):
                R.run(self.root, "before-refinement-retry")
        status = R.read_json(self.out / "status.json")
        self.assertEqual(status["state"], "stopped")
        self.assertEqual(status["current_stage"], "Refined")
        raw = R.cached_route(self.out, self.rec, "priority_visited", 0, self.plan_id, "relaxed", "Raw")
        self.assertEqual(raw["stage"], "Raw")
        self.assertIsNone(R.cached_route(self.out, self.rec, "priority_visited", 0,
                                         self.plan_id, "relaxed", "Refined"))
        raw_receipt = R.route_cache(self.out, self.rec, "priority_visited", 0,
                                    self.plan_id, "relaxed", "Raw")[1]
        raw_before = raw_receipt.read_bytes()

        def no_new_rollout(*args, **kwargs):
            raise AssertionError("A committed Raw rollout must not be repeated")

        refine_calls = []

        def retry_refinement(array, row, trace, family):
            refine_calls.append(row["policy"])
            np.testing.assert_array_equal(trace["actions"], np.asarray([1], np.uint8))
            return dict(row, stage="Refined"), trace, {"fixture": True}, []

        with contextlib.ExitStack() as stack:
            self.runner_fixtures(stack, no_new_rollout, retry_refinement)
            R.run(self.root, "after-refinement-retry")
        self.assertEqual(refine_calls, ["priority_visited"])
        self.assertEqual(raw_receipt.read_bytes(), raw_before)
        self.assertEqual(sum(policy == "priority_visited" for _, policy, _ in native_calls), 1)
        status = R.read_json(self.out / "status.json")
        self.assertEqual(status["state"], "completed")
        self.assertEqual(status["launch_id"], "after-refinement-retry")
        self.assertEqual(status["expected_routes_total"], 1)
        self.assertEqual(status["completed_routes_total"], 1)
        self.assertEqual(status["expected_stage_rows"], 2)
        self.assertEqual(status["completed_stage_rows"], 2)
        self.assertEqual(status["completed_gate_routes"], 16)
        refined = R.cached_route(self.out, self.rec, "priority_visited", 0,
                                  self.plan_id, "relaxed", "Refined")
        self.assertEqual(refined["stage"], "Refined")

    def test_refined_audit_is_required_and_corruption_does_not_invalidate_raw(self):
        raw = self.row(self.rec, "priority_visited", 0, "relaxed")
        R.store_route(self.out, self.rec, "priority_visited", 0, self.plan_id,
                      raw, self.trace(), "relaxed", "Raw")
        refined = dict(raw, stage="Refined")
        R.store_route(self.out, self.rec, "priority_visited", 0, self.plan_id,
                      refined, self.trace(), "relaxed", "Refined",
                      {"order_preserved": True, "fixed_cap_scores_verified": True}, [])
        self.assertEqual(R.cached_route(self.out, self.rec, "priority_visited", 0,
                                         self.plan_id, "relaxed", "Refined"), refined)
        receipt = R.route_cache(self.out, self.rec, "priority_visited", 0,
                                self.plan_id, "relaxed", "Refined")[1]
        audit = receipt.with_suffix(".audit.json")
        good = audit.read_bytes()
        audit.write_bytes(b'{"altered": true}\n')
        with self.assertRaisesRegex(RuntimeError, "audit missing or changed"):
            R.cached_route(self.out, self.rec, "priority_visited", 0,
                           self.plan_id, "relaxed", "Refined")
        audit.unlink()
        with self.assertRaisesRegex(RuntimeError, "audit missing or changed"):
            R.cached_route(self.out, self.rec, "priority_visited", 0,
                           self.plan_id, "relaxed", "Refined")
        self.assertEqual(R.cached_route(self.out, self.rec, "priority_visited", 0,
                                         self.plan_id, "relaxed", "Raw"), raw)
        audit.write_bytes(good)
        self.assertEqual(R.cached_route(self.out, self.rec, "priority_visited", 0,
                                         self.plan_id, "relaxed", "Refined"), refined)
        # A different source freeze cannot adopt either committed stage.
        for stage in ("Raw", "Refined"):
            with self.assertRaisesRegex(RuntimeError, "identity/hash changed"):
                R.cached_route(self.out, self.rec, "priority_visited", 0,
                               "different-source-freeze", "relaxed", stage)


if __name__ == "__main__":
    unittest.main()
