from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / 'vendor'))
sys.path.insert(0, str(ROOT))

import numpy as np
from core_ch4 import ExperimentCore, ExperimentEnvConfig
from route_local_search import MOVES, Problem, score_walk, problem_from_native
from segment_graph_original import SegmentGraph
from bbox_sweep import sweep_candidates
import boundary_refinement as R


def brute_paths(box, unvisited, start, initial_heading, target, arrival_heading,
                length, straight, turn):
    """Enumerate physical walks only; no Strict-mask or budget calculation.

    Every walk has <= length actions, stays inside the box, avoids all other
    unvisited targets, and first enters the chosen target at the required
    heading. Returning a list also provides an actual feasible upper witness.
    """
    result = []
    stack = [(start, initial_heading, (), 0.)]
    while stack:
        pos, heading, actions, cost = stack.pop()
        if len(actions) == length:
            continue
        for action, (dr, dc) in enumerate(MOVES):
            nxt = pos[0] + dr, pos[1] + dc
            if not (0 <= nxt[0] < box.shape[0] and 0 <= nxt[1] < box.shape[1] and box[nxt]):
                continue
            if unvisited[nxt] and nxt != target:
                continue
            next_cost = cost + (straight if heading == action else turn)
            path = actions + (action,)
            if nxt == target:
                if action == arrival_heading:
                    result.append((next_cost, path))
                continue
            stack.append((nxt, action, path, next_cost))
    return result


def native(a, start, heading, factor=5.):
    core = ExperimentCore(ExperimentEnvConfig(
        grid_size=50, cell_size_m=16., v_straight=11.462, v_turn=5.670,
        step_budget_factor=factor, mask_mode='boundary'))
    core.reset(a, start=start, heading=heading, seed=42)
    return core


class BoundaryRefinementTests(unittest.TestCase):
    def test_budget_L_matches_exhaustive_physical_optimum(self):
        box = np.ones((3, 3), bool)
        cases = [((0, 2), ((1, 1), (2, 0))), ((1, 2), ((0, 1), (2, 1)))]
        checked = feasible = 0
        for target, forbidden in cases:
            unvisited = np.zeros_like(box)
            unvisited[target] = True
            for cell in forbidden:
                unvisited[cell] = True
            for heading in range(4):
                for arrival in range(4):
                    for length in (2, 3, 4, 5, 6):
                        paths = brute_paths(box, unvisited, (1, 0), heading,
                                            target, arrival, length, 1., 2.7)
                        graph = SegmentGraph(unvisited, box, 1., 2.7, bmax=length)
                        checked += 1
                        if not paths:
                            with self.assertRaises(RuntimeError):
                                graph.shortest((1, 0), heading, length, target, arrival,
                                               length * 2.7 + 1e-9, step_limit=length)
                            continue
                        feasible += 1
                        optimum = min(cost for cost, _ in paths)
                        observed_upper, observed_path = max(paths)
                        self.assertAlmostEqual(graph.check_path((1, 0), heading, length,
                                                               target, arrival, observed_path), observed_upper)
                        answer = graph.shortest((1, 0), heading, length, target, arrival,
                                                observed_upper + 1e-9, step_limit=length)
                        self.assertAlmostEqual(answer.seconds, optimum)
                        self.assertLessEqual(len(answer.actions), length)
                        self.assertIn((answer.seconds, answer.actions), paths)
        self.assertEqual(checked, 160)
        self.assertEqual(feasible, 36)

    def test_full_route_replay_preserves_order_heading_and_H(self):
        a = np.zeros((50, 50), np.uint8)
        a[0, 0], a[0, 2], a[2, 2] = 1, 5, 3
        core = native(a, (0, 0), 1, factor=2.)
        problem = problem_from_native(core)
        raw_actions = (2, 0, 1, 1, 2, 2)
        self.assertEqual(len(raw_actions), problem.horizon)
        refined = R.refine_boundary(problem, raw_actions)
        self.assertEqual(refined.actions, (1, 1, 2, 2))
        self.assertTrue(any(segment['changed'] for segment in refined.segments))
        raw, after = score_walk(problem, raw_actions), score_walk(problem, refined.actions)
        self.assertLess(after.T, raw.T)
        self.assertLess(after.Lw, raw.Lw)
        self.assertLessEqual(len(refined.actions), problem.horizon)
        self.assertEqual([e[1:] for e in R.positions_events(problem, raw_actions)[1]],
                         [e[1:] for e in R.positions_events(problem, refined.actions)[1]])
        for actions, expected in ((raw_actions, raw), (refined.actions, after)):
            core = native(a, (0, 0), 1, factor=2.)
            for action in actions:
                self.assertFalse(core._done)
                core.step(action)
            core.assert_consistent()
            self.assertTrue(core._done)
            self.assertEqual(core.termination_reason, 'complete')
            self.assertAlmostEqual(core.elapsed_time_sec, expected.T)
            self.assertAlmostEqual(core.info(final=True)['priority_weighted_first_visit_latency_sec'], expected.Lw)

    def test_all_sweep_routes_keep_first_visit_events_and_native_metrics(self):
        a = np.zeros((50, 50), np.uint8)
        a[4:7, 9:13] = [[1, 0, 4, 0], [0, 0, 0, 0], [2, 0, 0, 5]]
        core = native(a, (4, 9), 3)
        problem = problem_from_native(core)
        for candidate in sweep_candidates(problem):
            refined = R.refine_boundary(problem, candidate.actions, complete=candidate.complete)
            if not candidate.complete:
                self.assertEqual(candidate.actions, refined.actions)
                continue
            raw_score = score_walk(problem, candidate.actions)
            new_score = score_walk(problem, refined.actions)
            self.assertLessEqual(new_score.T, raw_score.T + 2e-6)
            self.assertLessEqual(new_score.Lw, raw_score.Lw + 2e-6)
            core = native(a, (4, 9), 3)
            for action in refined.actions:
                core.step(action)
            core.assert_consistent()
            self.assertEqual(core.termination_reason, 'complete')
            self.assertAlmostEqual(core.elapsed_time_sec, new_score.T)
            self.assertAlmostEqual(core.info(final=True)['priority_weighted_first_visit_latency_sec'], new_score.Lw)

    def test_failed_prefix_is_unchanged_without_search(self):
        p = Problem(((1., 0., 0.), (0., 0., 0.), (0., 0., 5.)), (0, 0), 1, 3, 1., 2.)
        prefix = (1, 1, 2)
        with patch.object(R, 'SegmentGraph', side_effect=AssertionError('Failed prefix must not be repaired')):
            answer = R.refine_boundary(p, prefix, complete=False)
        self.assertEqual(answer.actions, prefix)
        self.assertEqual(answer.segments, ())
        self.assertEqual(answer.status, 'incomplete_prefix_preserved_without_refinement')

    def test_singleton_no_action_or_search(self):
        p = Problem(((5.,),), (0, 0), 2, 5, 1., 2.)
        with patch.object(R, 'SegmentGraph', side_effect=AssertionError('Singleton needs no search')):
            answer = R.refine_boundary(p, ())
        self.assertEqual(answer.actions, ())
        self.assertEqual(answer.segments, ())
        self.assertEqual(score_walk(p, answer.actions).J, 0.)

    def test_single_edge_segments_remain_exactly_unchanged(self):
        p = Problem(((1., 5.), (2., 3.)), (0, 0), 1, 20, 1., 2.)
        actions = (1, 2, 3)
        with patch.object(R, 'SegmentGraph', side_effect=AssertionError('Single edge is a fixed-heading optimum')):
            answer = R.refine_boundary(p, actions)
        self.assertEqual(answer.actions, actions)
        self.assertTrue(all(s['proof'] == 'fixed_heading_single_edge' and not s['changed']
                            for s in answer.segments))


if __name__ == '__main__':
    unittest.main()
