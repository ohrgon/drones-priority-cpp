"""Deterministic complete-bounding-box and trimmed-strip sweep candidates.

The fixed candidate family has eight full traversals and eight trimmed ones:
NW/NE/SW/SE corner order, then rows/columns. Empty cells are traversable. The
trimmed variant skips empty strips, keeps only each strip's required-cell span,
and connects consecutive spans with a deterministic Manhattan route. Every
walk ends at complete coverage or H; failed prefixes remain explicit results.

There is no fitted parameter and no trained-model input. Choosing the minimum
modeled objective is implementable because the full weighted map is an input;
the caller must account for constructing/scoring every candidate, not just the
chosen path. A J-min selector does NOT minimize T and Lw independently.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Iterable

from route_local_search import MOVES, Problem, score_walk


CORNERS = ('NW', 'NE', 'SW', 'SE')
AXES = ('rows', 'columns')
VARIANTS = ('full', 'trimmed')


@dataclass(frozen=True)
class SweepCandidate:
    name: str
    index: int
    variant: str
    corner: str
    axis: str
    actions: tuple[int, ...]
    complete: bool
    T_prefix: float
    T_dagger: float
    L_tilde: float
    J_dagger: float
    first_visit_order: tuple[tuple[int, int], ...]
    first_visit_times: tuple[float, ...]
    construction_wall_sec: float
    termination: str

    @property
    def T(self):
        return self.T_prefix if self.complete else None

    @property
    def Lw(self):
        return self.L_tilde if self.complete else None

    @property
    def J(self):
        return self.J_dagger if self.complete else None


def _corner_cell(problem: Problem, corner: str):
    lo, hi, left, right = problem.bbox
    return (lo if corner[0] == 'N' else hi, left if corner[1] == 'W' else right)


def _cost(actions, heading, problem):
    cost = 0.
    for action in actions:
        cost += problem.straight_sec if action == heading else problem.turn_sec
        heading = action
    return cost


def _manhattan(start, target, heading, problem, next_action=None):
    """Compare the two monotone L paths; row-first wins exact ties.

    The optional next sweep action is considered only to resolve the modeled
    connection cost, so the entry heading matters. No search or new parameter.
    Both routes lie inside the same rectangular physical boundary.
    """
    dr, dc = target[0] - start[0], target[1] - start[1]
    vertical = (2 if dr > 0 else 0,) * abs(dr)
    horizontal = (1 if dc > 0 else 3,) * abs(dc)
    choices = (vertical + horizontal, horizontal + vertical)
    extension = () if next_action is None else (next_action,)
    return min(enumerate(choices), key=lambda item: (_cost(item[1] + extension, heading, problem), item[0]))[1]


def _strip_endpoints(problem: Problem, corner: str, axis: str, variant: str):
    lo, hi, left, right = problem.bbox
    rows = range(lo, hi + 1) if corner[0] == 'N' else range(hi, lo - 1, -1)
    cols = range(left, right + 1) if corner[1] == 'W' else range(right, left - 1, -1)
    strips = rows if axis == 'rows' else cols
    forward = (corner[1] == 'W') if axis == 'rows' else (corner[0] == 'N')
    emitted = 0
    for line in strips:
        if axis == 'rows':
            occupied = [c for c in range(left, right + 1) if problem.weights[line][c] > 0]
            low, high = (left, right) if variant == 'full' else ((min(occupied), max(occupied)) if occupied else (None, None))
        else:
            occupied = [r for r in range(lo, hi + 1) if problem.weights[r][line] > 0]
            low, high = (lo, hi) if variant == 'full' else ((min(occupied), max(occupied)) if occupied else (None, None))
        if low is None:
            continue
        ascending = forward if emitted % 2 == 0 else not forward
        first, last = (low, high) if ascending else (high, low)
        if axis == 'rows':
            yield (line, first), (line, last)
        else:
            yield (first, line), (last, line)
        emitted += 1


def _raw_actions(problem: Problem, corner: str, axis: str, variant: str):
    pos, heading = problem.start, problem.heading
    for start, end in _strip_endpoints(problem, corner, axis, variant):
        dr, dc = end[0] - start[0], end[1] - start[1]
        sweep_action = ((2 if dr > 0 else 0) if dr else (1 if dc > 0 else 3)) if (dr or dc) else None
        for action in _manhattan(pos, start, heading, problem, sweep_action):
            yield action
            delta = MOVES[action]
            pos, heading = (pos[0] + delta[0], pos[1] + delta[1]), action
        if sweep_action is not None:
            for _ in range(abs(dr) + abs(dc)):
                yield sweep_action
                delta = MOVES[sweep_action]
                pos, heading = (pos[0] + delta[0], pos[1] + delta[1]), sweep_action


def _score_prefix(problem, raw_actions: Iterable[int], beta):
    targets = problem.targets
    visited = {problem.start: 0.} if problem.start in targets else {}
    pos, heading, elapsed, actions = problem.start, problem.heading, 0., []
    if len(visited) < len(targets):
        for action in raw_actions:
            if len(actions) >= problem.horizon:
                break
            dr, dc = MOVES[action]
            destination = (pos[0] + dr, pos[1] + dc)
            if not problem.inside(destination):
                raise AssertionError('Sweep generator left the physical bounding box')
            elapsed += problem.straight_sec if action == heading else problem.turn_sec
            actions.append(action)
            if destination in targets and destination not in visited:
                visited[destination] = elapsed
            pos, heading = destination, action
            if len(visited) == len(targets):
                break
    complete = len(visited) == len(targets)
    tau = problem.horizon * problem.turn_sec
    total_mass = sum(problem.weights[r][c] for r, c in targets)
    latency = sum(problem.weights[r][c] * visited.get((r, c), tau) for r, c in targets) / total_mass
    completion = elapsed if complete else tau
    objective = (1. - beta) * completion + beta * latency
    if complete:
        reference = score_walk(problem, actions, beta=beta)
        for actual, expected in ((elapsed, reference.T), (latency, reference.Lw), (objective, reference.J)):
            if not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-8):
                raise AssertionError('Sweep score disagrees with whole-walk scoring')
    elif len(actions) != problem.horizon:
        raise AssertionError('Full/trimmed sweep exhausted before all targets or H')
    return (tuple(actions), complete, elapsed, completion, latency, objective,
            tuple(visited), tuple(visited.values()),
            'coverage_complete' if complete else 'action_horizon')


def sweep_candidates(problem: Problem, *, beta=.5) -> tuple[SweepCandidate, ...]:
    """Return all 16 named results, including infeasible-at-H failed prefixes.

    Index order is full before trimmed; then NW, NE, SW, SE; then rows before
    columns. That order is also the fixed, exact-score tie rule.
    """
    if not math.isfinite(beta) or not 0 <= beta <= 1:
        raise ValueError('beta must lie in [0,1]')
    results = []
    for variant in VARIANTS:
        for corner in CORNERS:
            for axis in AXES:
                started = time.perf_counter()
                scored = _score_prefix(problem, _raw_actions(problem, corner, axis, variant), beta)
                actions, complete, prefix, completion, latency, objective, order, times, termination = scored
                results.append(SweepCandidate(
                    'Sweep-' + variant + '-' + corner + '-' + axis, len(results), variant, corner, axis,
                    actions, complete, prefix, completion, latency, objective, order, times,
                    time.perf_counter() - started, termination))
    return tuple(results)


def choose_sweep(candidates: Iterable[SweepCandidate]) -> SweepCandidate:
    """Prefer a complete route, then minimum modeled J, then fixed index.

    If every candidate fails at H, return minimum J-dagger prefix without
    claiming completion. Callers must keep the other candidates' failure rows.
    Filtering by `.variant` yields separate Full-J and Trim-J selectors.
    """
    candidates = tuple(candidates)
    if not candidates:
        raise ValueError('No sweep candidate was supplied')
    return min(candidates, key=lambda c: (not c.complete, c.J_dagger, c.index))


def full_sweep_time_bound(problem: Problem):
    """Geometry-only sufficient bound and an explicitly named witness.

    The nearest-corner, minimum-number-of-strips full sweep is in the fixed
    eight-candidate full family. Its approach uses at most two heading changes;
    entry into the first strip adds at most one. Each strip transition adds at
    most two. Reaching the last required cell can end before the whole box.

    A step count <= H is sufficient for this full-rectangle witness to be
    feasible; a larger count does not prove failure, because early coverage
    may finish earlier. The witness is not necessarily the J-min selector.
    """
    lo, hi, left, right = problem.bbox
    height, width = hi - lo + 1, right - left + 1
    corner = min(CORNERS, key=lambda c: (abs(_corner_cell(problem, c)[0] - problem.start[0]) +
                                       abs(_corner_cell(problem, c)[1] - problem.start[1]), CORNERS.index(c)))
    cell = _corner_cell(problem, corner)
    distance = abs(cell[0] - problem.start[0]) + abs(cell[1] - problem.start[1])
    steps = distance + height * width - 1
    turn_allowance = 2 * (min(height, width) - 1) + 3
    bound = steps * problem.straight_sec + turn_allowance * (problem.turn_sec - problem.straight_sec)
    axis = 'rows' if height <= width else 'columns'
    return dict(height=height, width=width, bbox_area=height * width,
                nearest_corner=corner, approach_steps=distance,
                full_rectangle_steps=steps, turn_change_allowance=turn_allowance,
                T_upper_sec=bound, full_rectangle_within_H=steps <= problem.horizon,
                witness_name='Sweep-full-' + corner + '-' + axis,
                note='Bound is for the named T witness, not the J-min sweep selector.')
