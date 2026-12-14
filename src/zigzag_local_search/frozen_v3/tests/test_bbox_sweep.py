from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / 'vendor'))
sys.path.insert(0, str(ROOT))

import numpy as np
from core_ch4 import ExperimentCore, ExperimentEnvConfig
from route_local_search import Problem, problem_from_native, score_walk
from bbox_sweep import sweep_candidates, choose_sweep, full_sweep_time_bound


def core_for(a, start, heading, factor=5.):
    core = ExperimentCore(ExperimentEnvConfig(
        grid_size=50, cell_size_m=16., v_straight=11.462, v_turn=5.670,
        step_budget_factor=factor, mask_mode='boundary'))
    core.reset(a, start=start, heading=heading, seed=42)
    return core


class BboxSweepTests(unittest.TestCase):
    def assert_native(self, a, start, heading, factor=5.):
        original = core_for(a, start, heading, factor)
        problem = problem_from_native(original)
        candidates = sweep_candidates(problem)
        self.assertEqual(len(candidates), 16)
        self.assertEqual(len({c.name for c in candidates}), 16)
        self.assertEqual([c.index for c in candidates], list(range(16)))
        for candidate in candidates:
            core = core_for(a, start, heading, factor)
            for action in candidate.actions:
                self.assertFalse(core.complete_at_reset or core._done)
                self.assertTrue(core.feasible_mask()[action])
                core.step(action)
            core.assert_consistent()
            self.assertEqual(candidate.complete, core.covered_cells_count == core.target_cells_count)
            self.assertAlmostEqual(candidate.T_prefix, core.elapsed_time_sec)
            tau = core.max_steps * core.time_turn_sec
            actual = core.first_visit_time[core.active_mask]
            weight = core.weight_map[core.active_mask]
            ltilde = float(np.dot(weight, np.where(np.isfinite(actual), actual, tau)) / weight.sum())
            self.assertAlmostEqual(candidate.L_tilde, ltilde)
            self.assertAlmostEqual(candidate.T_dagger, core.elapsed_time_sec if candidate.complete else tau)
            self.assertAlmostEqual(candidate.J_dagger, .5 * (candidate.T_dagger + ltilde))
            actual_order = tuple(sorted(((r, c) for r, c in problem.targets
                                         if np.isfinite(core.first_visit_time[r, c])),
                                        key=lambda cell: core.first_visit_time[cell]))
            self.assertEqual(candidate.first_visit_order, actual_order)
            for cell, value in zip(candidate.first_visit_order, candidate.first_visit_times):
                self.assertAlmostEqual(value, core.first_visit_time[cell])
        return problem, candidates

    def test_native_dense_holey_and_offset_maps_all_headings(self):
        for values in (
            [[1, 2, 3], [5, 4, 1], [1, 2, 1]],
            [[5, 0, 1, 0], [0, 0, 0, 0], [0, 1, 0, 2]],
        ):
            a = np.zeros((50, 50), np.uint8)
            a[7:7 + len(values), 11:11 + len(values[0])] = values
            for heading in range(4):
                self.assert_native(a, (7, 11), heading)

    def test_zero_cells_are_transit_not_obstacles(self):
        a = np.zeros((50, 50), np.uint8)
        a[2, 3], a[2, 7] = 1, 5
        problem, candidates = self.assert_native(a, (2, 3), 1)
        east = next(c for c in candidates if c.name == 'Sweep-full-NW-rows')
        self.assertEqual(east.actions, (1, 1, 1, 1))
        self.assertTrue(east.complete)
        self.assertEqual(east.first_visit_order, ((2, 3), (2, 7)))

    def test_trimmed_strips_skip_empty_rows_and_blank_tails(self):
        a = np.zeros((50, 50), np.uint8)
        a[0, 0], a[0, 1], a[5, 4], a[5, 5] = 1, 2, 4, 5
        problem, candidates = self.assert_native(a, (0, 0), 1)
        full = next(c for c in candidates if c.name == 'Sweep-full-NW-rows')
        trimmed = next(c for c in candidates if c.name == 'Sweep-trimmed-NW-rows')
        self.assertEqual(len(full.actions), problem.horizon)
        self.assertFalse(full.complete)
        self.assertTrue(trimmed.complete)
        self.assertLess(len(trimmed.actions), len(full.actions))
        self.assertEqual(len(trimmed.first_visit_order), 4)

    def test_failed_prefixes_keep_all_sixteen_candidates(self):
        a = np.zeros((50, 50), np.uint8)
        a[0, 0], a[49, 49] = 1, 5
        p, candidates = self.assert_native(a, (0, 0), 1)
        self.assertTrue(all(not c.complete and len(c.actions) == 10 for c in candidates))
        self.assertTrue(all(c.T is None and c.Lw is None and c.J is None for c in candidates))
        self.assertTrue(all(c.termination == 'action_horizon' for c in candidates))
        self.assertEqual(choose_sweep(candidates).J_dagger, min(c.J_dagger for c in candidates))
        self.assertFalse(full_sweep_time_bound(p)['full_rectangle_within_H'])

    def test_completion_at_reset_has_no_control_action(self):
        a = np.zeros((50, 50), np.uint8)
        a[9, 8] = 5
        _, candidates = self.assert_native(a, (9, 8), 3)
        self.assertTrue(all(c.actions == () and c.complete and c.J == 0 for c in candidates))
        self.assertTrue(all(c.first_visit_order == ((9, 8),) for c in candidates))
        self.assertEqual(choose_sweep(candidates).index, 0)

    def test_line_and_column_degenerate_geometry(self):
        for positions in (((8, 9), (8, 11), (8, 13)), ((8, 9), (10, 9), (12, 9))):
            a = np.zeros((50, 50), np.uint8)
            for i, cell in enumerate(positions):
                a[cell] = i + 1
            p, candidates = self.assert_native(a, positions[1], 0)
            bound = full_sweep_time_bound(p)
            witness = next(c for c in candidates if c.name == bound['witness_name'])
            self.assertTrue(witness.complete)
            self.assertLessEqual(witness.T, bound['T_upper_sec'] + 1e-8)

    def test_full_bound_witness_for_interior_start_and_every_heading(self):
        weights = tuple(tuple(1. for _ in range(5)) for _ in range(4))
        for start in ((0, 0), (0, 4), (3, 0), (3, 4), (2, 2)):
            for heading in range(4):
                p = Problem(weights, start, heading, 100, 1., 2.4)
                bound = full_sweep_time_bound(p)
                witness = next(c for c in sweep_candidates(p) if c.name == bound['witness_name'])
                self.assertTrue(bound['full_rectangle_within_H'])
                self.assertTrue(witness.complete)
                self.assertLessEqual(len(witness.actions), bound['full_rectangle_steps'])
                self.assertLessEqual(witness.T, bound['T_upper_sec'] + 1e-8)

    def test_31_by_26_full_column_sweep_reproduces_turn_count_formula(self):
        ts, tt = 16. / 11.462, 16. / 5.670
        p = Problem(tuple(tuple(1. for _ in range(26)) for _ in range(31)), (0, 0), 2, 5 * 806, ts, tt)
        c = next(c for c in sweep_candidates(p) if c.name == 'Sweep-full-NW-columns')
        self.assertEqual(len(c.actions), 805)
        turns = sum(a != h for a, h in zip(c.actions, (p.heading,) + c.actions[:-1]))
        self.assertEqual(turns, 50)
        self.assertAlmostEqual(c.T, 805 * ts + 50 * (tt - ts))

    def test_selector_is_completion_then_J_then_fixed_index(self):
        p = Problem(((1., 5.), (2., 1.)), (0, 0), 1, 20, 1., 2.)
        candidates = sweep_candidates(p)
        complete = candidates[0]
        artificial_failure = replace(complete, complete=False, index=100, J_dagger=0.)
        self.assertEqual(choose_sweep((artificial_failure, complete)), complete)
        tied = replace(complete, index=101)
        self.assertEqual(choose_sweep((tied, complete)), complete)
        for variant in ('full', 'trimmed'):
            subset = tuple(c for c in candidates if c.variant == variant)
            selected = choose_sweep(subset)
            self.assertEqual(selected.J, min(c.J for c in subset if c.complete))

    def test_generation_is_deterministic_except_timing(self):
        p = Problem(((1., 0., 5.), (0., 2., 0.), (4., 0., 1.)), (1, 1), 0, 30, 1., 2.)
        one, two = sweep_candidates(p), sweep_candidates(p)
        self.assertEqual([replace(c, construction_wall_sec=0) for c in one],
                         [replace(c, construction_wall_sec=0) for c in two])
        with self.assertRaises(ValueError):
            choose_sweep(())
        with self.assertRaises(ValueError):
            sweep_candidates(p, beta=float('nan'))


if __name__ == '__main__':
    unittest.main()
