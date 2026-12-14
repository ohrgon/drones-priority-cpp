"""Fixed-first-visit, fixed-heading, nonexpanding-step physical refinement.

Uses the unchanged uploaded multi-label SegmentGraph. Giving a connector of L
steps a detour budget L while enforcing step_limit=L removes any additional
progress restriction: at most one budget unit can be spent per action. Other
unvisited targets remain forbidden until the connector endpoint. This is a
boundary-only adaptation, not a claim that a new sweep obeys Strict/B6 masks.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import time
import numpy as np
from route_local_search import MOVES, Problem, score_walk
from segment_graph_original import SegmentGraph


@dataclass(frozen=True)
class RefinedRoute:
    actions: tuple[int, ...]
    segments: tuple[dict, ...]
    elapsed_sec: float
    status: str


def positions_events(problem, actions):
    pos = problem.start
    positions = [pos]
    seen = set()
    events = []
    if pos in problem.targets:
        seen.add(pos)
        events.append((0, *pos, problem.heading))
    for i, action in enumerate(actions, 1):
        dr, dc = MOVES[int(action)]
        pos = (pos[0]+dr, pos[1]+dc)
        positions.append(pos)
        if pos in problem.targets and pos not in seen:
            seen.add(pos)
            events.append((i, *pos, int(action)))
    return positions, events


def refine_boundary(problem: Problem, actions, *, complete=True):
    tick = time.perf_counter()
    actions = tuple(actions)
    if any(isinstance(a, (bool, np.bool_)) or int(a) != a or int(a) not in range(4) for a in actions):
        raise ValueError('Primitive actions must be integers 0..3')
    actions = tuple(map(int, actions))
    if len(actions) > problem.horizon:
        raise ValueError('Input prefix exceeds the original H')
    if not complete:
        return RefinedRoute(actions, (), time.perf_counter()-tick,
                            'incomplete_prefix_preserved_without_refinement')
    raw = score_walk(problem, actions)
    positions, events = positions_events(problem, actions)
    priority = np.asarray(problem.weights)
    box = np.zeros(priority.shape, bool)
    lo, hi, left, right = problem.bbox
    box[lo:hi+1, left:right+1] = True
    covered = np.zeros(priority.shape, bool)
    if priority[problem.start] > 0:
        covered[problem.start] = True
    result, segments, start = [], [], 0
    for end, r, c, arrival in events:
        if end == 0:
            continue
        original = actions[start:end]
        heading = problem.heading if start == 0 else actions[start-1]
        original_cost = math.fsum(problem.straight_sec if a == h else problem.turn_sec
                                 for a, h in zip(original, (heading,)+original[:-1]))
        if len(original) == 1:
            chosen, cost, expanded = original, original_cost, 0
            proof = 'fixed_heading_single_edge'
        else:
            length = len(original)
            graph = SegmentGraph((priority > 0) & ~covered, box,
                                 problem.straight_sec, problem.turn_sec, bmax=length)
            check = graph.check_path(positions[start], heading, length, (r, c), arrival, original)
            if not math.isclose(check, original_cost, abs_tol=2e-6):
                raise AssertionError('Original connector cost mismatch')
            optimum = graph.shortest(positions[start], heading, length, (r, c), arrival,
                                     original_cost+1e-9, step_limit=length)
            check = graph.check_path(positions[start], heading, length, (r, c), arrival, optimum.actions)
            if not math.isclose(check, optimum.seconds, abs_tol=2e-6):
                raise AssertionError('Refined connector cost mismatch')
            if optimum.seconds > original_cost+2e-6 or len(optimum.actions) > length:
                raise AssertionError('Refinement increased connector cost or steps')
            chosen = original if original_cost-optimum.seconds <= 1e-8 else tuple(optimum.actions)
            cost = original_cost if chosen == original else optimum.seconds
            expanded, proof = optimum.expanded, 'boundary_exact_multi_label_astar_step_limit_L'
        result.extend(chosen)
        segments.append(dict(raw_start_step=start, raw_end_step=end, raw_steps=len(original),
                             refined_steps=len(chosen), raw_T=original_cost, refined_T=cost,
                             arrival_heading=arrival, target_r=r, target_c=c, expanded=expanded,
                             proof=proof, changed=chosen != original))
        covered[r, c] = True
        start = end
    if start != len(actions):
        raise AssertionError('Unexpected tail after full coverage')
    refined = score_walk(problem, result)
    _, revents = positions_events(problem, result)
    if [x[1:] for x in events] != [x[1:] for x in revents]:
        raise AssertionError('Refinement changed first visits or arrival headings')
    if len(result) > len(actions) or refined.T > raw.T+2e-6 or refined.Lw > raw.Lw+2e-6:
        raise AssertionError('Refinement monotonicity violation')
    return RefinedRoute(tuple(result), tuple(segments), time.perf_counter()-tick,
                        'boundary_fixed_order_heading_refined')
