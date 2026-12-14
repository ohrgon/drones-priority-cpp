"""Small native fixtures for frozen rule definitions and B6 transitions."""
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest import mock

import numpy as np

P = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P))
from relaxed_adapter import audited_step, inspect_b6_state, load_runtime
from relaxed_rules import POLICIES


class RelaxedRuleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rt = load_runtime(P/'refinement_native/relaxed', P/'refinement_original/ch5_vendor/test8_original.py')

    def core(self, weights, start, heading):
        core = self.rt.make_core(grid_size=weights.shape[0])
        core.reset(weights, start=start, heading=heading, seed=42, map_name="native_fixture")
        return core

    def test_runtime_keeps_existing_strict_module_aliases(self):
        sentinels = {"coverage_core": ModuleType("strict_coverage_sentinel"),
                     "core_ch4": ModuleType("strict_core_sentinel")}
        with mock.patch.dict(sys.modules, sentinels):
            rt = load_runtime(P/'refinement_native/relaxed', P/'refinement_original/ch5_vendor/test8_original.py')
            for name, sentinel in sentinels.items():
                self.assertIs(sys.modules[name], sentinel)
            self.assertEqual(rt.reference.priority_action.__name__, "priority_action")
            self.assertIs(rt.modules["core_ch4"].CoverageCore, rt.modules["coverage_core"].CoverageCore)

    def test_original_function_ignores_visited_weight_new_rule_does_not(self):
        weights = np.zeros((3, 3), dtype=np.uint8)
        weights[1, :] = [5, 2, 1]
        core = self.core(weights, (1, 0), 1)
        audited_step(core, 1)
        mask = core.action_masks()
        before = {key: getattr(core, key).copy() for key in ("weight_map", "visited_map", "covered_map", "first_visit_time")}
        before_budget = core.detour_budget
        self.assertEqual(self.rt.reference.priority_action(core, mask), 3)
        self.assertEqual(self.rt.choose(core, mask, "priority_original"), 3)
        self.assertEqual(self.rt.choose(core, mask, "priority_visited"), 1)
        self.assertEqual(self.rt.choose(core, mask, "unvisited_first_heading"), 1)
        for key, values in before.items():
            np.testing.assert_array_equal(getattr(core, key), values)
        self.assertEqual(core.detour_budget, before_budget)

    def test_priority_and_unvisited_heading_are_distinct_fixed_rules(self):
        weights = np.zeros((3, 3), dtype=np.uint8)
        weights[1, 1] = 1
        weights[0, 1] = 5
        weights[1, 2] = 1
        weights[2, 1] = 1
        weights[1, 0] = 1
        core = self.core(weights, (1, 1), 1)
        mask = core.action_masks()
        self.assertEqual(self.rt.choose(core, mask, "priority_visited"), 0)
        self.assertEqual(self.rt.choose(core, mask, "unvisited_first_heading"), 1)
        # Equal positive weights use heading first, then the absolute U/R/D/L order.
        tied = weights.copy()
        tied[0, 1] = tied[1, 0] = 3
        tied[1, 2] = tied[2, 1] = 0
        core = self.core(tied, (1, 1), 2)
        for policy in POLICIES:
            self.assertEqual(self.rt.choose(core, core.action_masks(), policy), 0)

    def test_no_direct_target_prefers_heading_even_through_unvisited_zero_cell(self):
        weights = np.zeros((5, 5), dtype=np.uint8)
        weights[0, 0], weights[0, 4] = 5, 1
        core = self.core(weights, (0, 0), 1)
        audited_step(core, 1)
        self.assertFalse(core.active_mask[0, 2])
        self.assertFalse(core.visited_map[0, 2])
        self.assertEqual(self.rt.choose(core, core.action_masks(), "priority_original"), 3)
        self.assertEqual(self.rt.choose(core, core.action_masks(), "priority_visited"), 1)
        self.assertEqual(self.rt.choose(core, core.action_masks(), "unvisited_first_heading"), 1)

    def test_budget_counts_only_non_strict_moves_and_resets_on_new_target(self):
        weights = np.zeros((5, 5), dtype=np.uint8)
        for pos in ((0, 0), (4, 4), (4, 3), (3, 4)):
            weights[pos] = 1
        core = self.core(weights, (0, 0), 1)
        self.assertEqual(core.max_steps, 20)
        for pair in range(6):
            old = core.detour_budget
            audited_step(core, 1)  # closer to an unvisited target, through zero
            self.assertEqual(core.detour_budget, old)
            audited_step(core, 3)  # back to an already covered target
            self.assertEqual(core.detour_budget, old - 1)
            self.assertEqual(core.first_visit_time[0, 0], 0.0)
        self.assertEqual(core.detour_budget, 0)
        audited_step(core, 1)
        state = inspect_b6_state(core)
        self.assertTrue(state["boundary_mask"][3])
        self.assertFalse(state["mask"][3])
        steps = core.steps
        with self.assertRaisesRegex(RuntimeError, "outside the native mask"):
            audited_step(core, 3)
        self.assertEqual(core.steps, steps)
        for action in [1, 1, 1, 2, 2, 2]:
            audited_step(core, action)
        self.assertEqual(core.drone_pos, (3, 4))
        self.assertEqual(core.steps, 19)
        self.assertEqual(core.detour_budget, 6)
        self.assertEqual(core.covered_cells_count, 2)
        self.assertEqual(core.first_visit_time[3, 4], core.elapsed_time_sec)
        self.assertEqual(core.budget_reset_count, 1)

    def test_original_reference_replay_matches_unwrapped_native_path_and_cap(self):
        weights = np.zeros((5, 5), dtype=np.uint8)
        weights[0, 0], weights[4, 4] = 5, 1
        core = self.core(weights, (0, 0), 1)
        base = self.rt.modules["core_ch4_bounded_b6"].ExperimentCore(core.config)
        base.reset(weights, start=(0, 0), heading=1, seed=42)
        while not core._done:
            pre = inspect_b6_state(core)
            np.testing.assert_array_equal(pre["mask"], base.action_masks())
            self.assertEqual(core.detour_budget, base.detour_budget)
            action = self.rt.choose(core, pre["mask"], "priority_original")
            self.assertEqual(action, self.rt.reference.priority_action(base, base.action_masks()))
            obs, reward, terminated, truncated, info, _ = audited_step(core, action)
            base_obs, _, _, _, _ = base.step(action)
            self.assertEqual(core.drone_pos, base.drone_pos)
            self.assertEqual(core.elapsed_time_sec, base.elapsed_time_sec)
            np.testing.assert_array_equal(core.first_visit_time, base.first_visit_time)
            np.testing.assert_array_equal(core.covered_map, base.covered_map)
            for key in obs:
                np.testing.assert_array_equal(obs[key], base_obs[key])
        self.assertEqual(core.steps, core.max_steps)
        self.assertEqual(core.steps, 10)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info["termination_reason"], "external_step_cap")
        self.assertEqual(info["c3nt_native_termination_reason"], "budget_exhausted")
        self.assertEqual(core.invalid_action_count, 0)
        self.assertEqual(core.covered_cells_count, 1)
        core.assert_consistent()

    def test_completion_exactly_at_H_is_success_not_truncation(self):
        weights = np.zeros((6, 6), dtype=np.uint8)
        weights[0, 0] = weights[5, 5] = 1
        core = self.core(weights, (0, 0), 1)
        while not core._done:
            action = self.rt.choose(core, core.action_masks(), "unvisited_first_heading")
            _, _, terminated, truncated, info, _ = audited_step(core, action)
        self.assertEqual(core.steps, core.max_steps)
        self.assertEqual(core.max_steps, 10)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info["is_success"], 1)
        self.assertEqual(core.detour_budget, 6)
        core.assert_consistent()

    def test_changed_B_H_and_supplied_mask_are_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "Frozen Relaxed setting changed"):
            self.rt.make_core(detour_budget_max=4)
        with self.assertRaisesRegex(RuntimeError, "H=ceil"):
            self.rt.make_core(step_budget_factor=6.0)
        weights = np.ones((3, 3), dtype=np.uint8)
        core = self.core(weights, (1, 1), 1)
        wrong = core.action_masks().copy()
        wrong[0] = False
        with self.assertRaisesRegex(ValueError, "current native mask"):
            self.rt.choose(core, wrong, "priority_visited")


if __name__ == "__main__":
    unittest.main()
