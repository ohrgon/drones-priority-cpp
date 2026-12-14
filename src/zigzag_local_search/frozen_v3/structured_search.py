"""Structured objective-directed search with honest nested wall-time snapshots.

The clock starts at function entry, including complete seed validation and
neighborhood setup. Seed construction/native replay are the caller's costs.
All candidate walks are rebuilt with heading-aware connections and rescored on
the entire walk, including incidental visits. Only fully evaluated candidates
may replace the global incumbent. No Test-driven parameter selection occurs here.

A pass exhausts a *specified bounded* deterministic neighborhood before any
random perturbation: nearby target moves, contiguous row/column strips, and
fixed-size blocks. It does not claim to enumerate all dense-map permutations.
For <=10 initially unvisited targets, all pair reversals, exchanges and both
single-target relocations are enumerated. Perturbations may change the search
center to a worse feasible route; the best complete seed/global route is retained.
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
import random
import time
from typing import Optional

from route_local_search import MOVES, Problem, ScoredRoute, InfeasibleRoute, score_walk

VERSION = 'structured_anytime_v2_20261129'
BETA = 0.5
STRICT_IMPROVEMENT = 1e-9
SMALL_ORDER_LIMIT = 10
LOCAL_INDEX_RADIUS = 2
SPATIAL_RADIUS = 3
SPATIAL_NEIGHBORS = 4
BLOCK_LENGTHS = (4, 8, 16)
BLOCK_INDEX_RADIUS = 2
MAX_CONNECTOR_CACHE = 100_000


class SearchDeadline(RuntimeError):
    pass


@dataclass(frozen=True)
class CandidateOrder:
    kind: str
    order: tuple


@dataclass(frozen=True)
class SearchCheckpoint:
    budget_sec: float
    observed_elapsed_sec: float
    available_at_cutoff: bool
    best: Optional[ScoredRoute]
    candidates_attempted: int
    completed_candidates: int
    accepted_changes: int
    infeasible_candidates: int
    interrupted_candidates: int
    in_progress_candidates: int
    completed_passes: int
    perturbations_attempted: int
    improvement_pct: Optional[float]
    per_kind: dict
    termination: str


@dataclass(frozen=True)
class StructuredResult:
    best: ScoredRoute
    best_input_name: str
    input_scores: tuple
    checkpoints: tuple
    candidates_attempted: int
    completed_candidates: int
    accepted_changes: int
    infeasible_candidates: int
    interrupted_candidates: int
    completed_passes: int
    descent_moves: int
    perturbations_attempted: int
    search_elapsed_sec: float
    preparation_elapsed_sec: float
    extra_search_budget_sec: float
    termination: str
    connector_cache_entries: int
    per_kind: dict
    version: str = VERSION


class _Budget:
    def __init__(self, started, seconds, clock, observer):
        self.started = started
        self.end = started + seconds
        self.clock = clock
        self.observer = observer

    def observe(self):
        now = self.clock()
        self.observer(now - self.started)
        return now

    def check(self):
        if self.observe() >= self.end:
            raise SearchDeadline()


def _check(deadline):
    if deadline is not None:
        deadline.check()


def _relocate(order, i, j):
    # j is the final index of the moved item, in the original index range.
    item = order[i]
    rest = order[:i] + order[i + 1:]
    return rest[:j] + (item,) + rest[j:]


def _swap(order, i, j):
    out = list(order)
    out[i], out[j] = out[j], out[i]
    return tuple(out)


def _pair_orders(order, i, j, prefix):
    yield CandidateOrder(prefix + '_reverse', order[:i] + tuple(reversed(order[i:j + 1])) + order[j + 1:])
    yield CandidateOrder(prefix + '_swap', _swap(order, i, j))
    yield CandidateOrder(prefix + '_relocate_forward', _relocate(order, i, j))
    yield CandidateOrder(prefix + '_relocate_backward', _relocate(order, j, i))


def nearby_pairs(order, deadline=None):
    """Deterministic sequence-local and spatial-local pairs, nearest first.

    For large orders, include every pair within two sequence indices and up to
    four nearest required cells within Manhattan radius three for each target.
    These are fixed Validation protocol constants, not adjusted from Test data.
    """
    n = len(order)
    pairs = set()
    if n <= SMALL_ORDER_LIMIT:
        for i in range(n):
            _check(deadline)
            pairs.update((i, j) for j in range(i + 1, n))
    else:
        index = {p: i for i, p in enumerate(order)}
        offsets = sorted(((dr, dc) for dr in range(-SPATIAL_RADIUS, SPATIAL_RADIUS + 1)
                          for dc in range(-SPATIAL_RADIUS, SPATIAL_RADIUS + 1)
                          if 0 < abs(dr) + abs(dc) <= SPATIAL_RADIUS),
                         key=lambda x: (abs(x[0]) + abs(x[1]), x))
        for i, (r, c) in enumerate(order):
            if i % 32 == 0:
                _check(deadline)
            for j in range(i + 1, min(n, i + LOCAL_INDEX_RADIUS + 1)):
                pairs.add((i, j))
            found = 0
            for dr, dc in offsets:
                j = index.get((r + dr, c + dc))
                if j is not None and j != i:
                    pairs.add(tuple(sorted((i, j))))
                    found += 1
                    if found == SPATIAL_NEIGHBORS:
                        break
    return tuple(sorted(pairs, key=lambda ij: (
        abs(order[ij[0]][0] - order[ij[1]][0]) + abs(order[ij[0]][1] - order[ij[1]][1]),
        ij[1] - ij[0], ij)))


def contiguous_strips(order, axis):
    """Maximal contiguous first-visit subsequences on one row (0) or column (1)."""
    if axis not in (0, 1):
        raise ValueError('Strip axis must be row=0 or column=1.')
    blocks = []
    for cell in order:
        if blocks and blocks[-1][-1][axis] == cell[axis]:
            blocks[-1].append(cell)
        else:
            blocks.append([cell])
    return tuple(tuple(x) for x in blocks)


def _flatten(blocks):
    return tuple(cell for block in blocks for cell in block)


def block_neighborhood(blocks, prefix, deadline=None):
    """All listed internal reversals and index-local block moves, lazily yielded."""
    blocks = tuple(blocks)
    n = len(blocks)
    for i, block in enumerate(blocks):
        _check(deadline)
        if len(block) > 1:
            changed = blocks[:i] + (tuple(reversed(block)),) + blocks[i + 1:]
            yield CandidateOrder(prefix + '_orient', _flatten(changed))
    for gap in range(1, min(BLOCK_INDEX_RADIUS, n - 1) + 1):
        for i in range(n - gap):
            _check(deadline)
            j = i + gap
            yield CandidateOrder(prefix + '_swap', _flatten(_swap(blocks, i, j)))
            yield CandidateOrder(prefix + '_relocate_forward', _flatten(_relocate(blocks, i, j)))
            yield CandidateOrder(prefix + '_relocate_backward', _flatten(_relocate(blocks, j, i)))
            middle = tuple(reversed(blocks[i:j + 1]))
            yield CandidateOrder(prefix + '_reverse_order', _flatten(blocks[:i] + middle + blocks[j + 1:]))
            middle = tuple(tuple(reversed(x)) for x in middle)
            yield CandidateOrder(prefix + '_reverse_walk', _flatten(blocks[:i] + middle + blocks[j + 1:]))


def deterministic_neighborhood(order, deadline=None):
    """Finite pass; strip/block proposals precede most individual-cell proposals.

    Duplicate orders are removed only in the <=10-cell exhaustive neighborhood.
    For larger maps, counters count proposal evaluations, not unique permutations.
    """
    order = tuple(order)
    if len(order) < 2:
        return
    if len(order) <= SMALL_ORDER_LIMIT:
        seen = {order}
        for i, j in nearby_pairs(order, deadline):
            for candidate in _pair_orders(order, i, j, 'small'):
                _check(deadline)
                if candidate.order not in seen:
                    seen.add(candidate.order)
                    yield candidate
        return
    strip_axes = sorted((0, 1), key=lambda axis: (len(contiguous_strips(order, axis)), axis))
    for axis in strip_axes:
        _check(deadline)
        strips = contiguous_strips(order, axis)
        # Avoid treating nearly all singleton blocks of the perpendicular axis
        # as a meaningful strip neighborhood. The dominant serpentine axis
        # covers most targets with non-singleton strips.
        if sum(len(block) for block in strips if len(block) > 1) * 2 >= len(order):
            for candidate in block_neighborhood(strips, 'row_strip' if axis == 0 else 'column_strip', deadline):
                if candidate.order != order:
                    yield candidate
    for length in BLOCK_LENGTHS:
        _check(deadline)
        blocks = tuple(order[i:i + length] for i in range(0, len(order), length))
        for candidate in block_neighborhood(blocks, 'block' + str(length), deadline):
            if candidate.order != order:
                yield candidate
    for i, j in nearby_pairs(order, deadline):
        for candidate in _pair_orders(order, i, j, 'nearby'):
            _check(deadline)
            if candidate.order != order:
                yield candidate


def perturb_order(order, rng):
    """Seeded block perturbation, used only after a complete nonimproving pass."""
    n = len(order)
    if n < 4:
        return tuple(reversed(order))
    # Four cut positions include both extremes; exchange two nonempty blocks.
    a, b, c = sorted(rng.sample(range(n + 1), 3))
    if a == b or b == c:
        raise AssertionError('Distinct cut positions required.')
    left, right = order[a:b], order[b:c]
    if rng.randrange(2):
        left = tuple(reversed(left))
    if rng.randrange(2):
        right = tuple(reversed(right))
    return order[:a] + right + left + order[c:]


def _connector(problem, start, heading, target, deadline, cache):
    key = (tuple(start), int(heading), tuple(target))
    deadline.check()
    if key in cache:
        return cache[key]
    source = (*start, heading)
    distance, previous = {source: 0.0}, {}
    heuristic = lambda p: (abs(p[0] - target[0]) + abs(p[1] - target[1])) * problem.straight_sec
    queue = [(heuristic(source), 0.0, source)]
    expanded = 0
    while queue:
        if expanded % 32 == 0:
            deadline.check()
        _, cost, state = heapq.heappop(queue)
        expanded += 1
        if cost > distance[state] + 1e-12:
            continue
        if state[:2] == target:
            path = []
            while state != source:
                if len(path) % 64 == 0:
                    deadline.check()
                state, action = previous[state]
                path.append(action)
            result = tuple(reversed(path))
            if len(cache) < MAX_CONNECTOR_CACHE:
                cache[key] = result
            return result
        r, c, h = state
        for a, (dr, dc) in enumerate(MOVES):
            cell = (r + dr, c + dc)
            if not problem.inside(cell):
                continue
            nxt = (*cell, a)
            new = cost + (problem.straight_sec if a == h else problem.turn_sec)
            if new < distance.get(nxt, math.inf) - 1e-12:
                distance[nxt] = new
                previous[nxt] = (state, a)
                heapq.heappush(queue, (new + heuristic(nxt), new, nxt))
    raise InfeasibleRoute('No physical connection.')


def score_with_deadline(problem, actions, deadline):
    """Score complete physical walk, checking time during every long operation."""
    if len(actions) > problem.horizon:
        raise InfeasibleRoute('Original action horizon exceeded.')
    visited = {problem.start: 0.0} if problem.start in problem.targets else {}
    pos, heading, elapsed = problem.start, problem.heading, 0.0
    total_mass = sum(problem.weights[r][c] for r, c in problem.targets)
    canonical = []
    for i, action in enumerate(actions):
        if i % 32 == 0:
            deadline.check()
        if len(visited) == len(problem.targets):
            raise InfeasibleRoute('Tail after full coverage.')
        if isinstance(action, bool) or type(action) is not int or action not in range(4):
            raise InfeasibleRoute('Invalid action identifier.')
        dr, dc = MOVES[action]
        pos = (pos[0] + dr, pos[1] + dc)
        if not problem.inside(pos):
            raise InfeasibleRoute('Walk leaves physical bounding box.')
        elapsed += problem.straight_sec if action == heading else problem.turn_sec
        heading = action
        if pos in problem.targets and pos not in visited:
            visited[pos] = elapsed
        canonical.append(action)
    deadline.check()
    if len(visited) != len(problem.targets):
        raise InfeasibleRoute('Incomplete candidate.')
    latency = 0.0
    for i, ((r, c), arrival) in enumerate(visited.items()):
        if i % 64 == 0:
            deadline.check()
        latency += problem.weights[r][c] * arrival
    latency /= total_mass
    deadline.check()
    return ScoredRoute(tuple(canonical), elapsed, latency, .5 * elapsed + .5 * latency,
                       tuple(visited), tuple(visited.values()))


def build_candidate(problem, order, deadline, cache):
    desired = problem.targets - {problem.start}
    deadline.check()
    if len(order) != len(desired) or set(order) != desired:
        raise InfeasibleRoute('Each initially unvisited required cell must occur once.')
    seen = {problem.start} & problem.targets
    pos, heading, actions = problem.start, problem.heading, []
    for target in order:
        deadline.check()
        if target in seen:
            continue
        for action in _connector(problem, pos, heading, target, deadline, cache):
            if len(actions) % 32 == 0:
                deadline.check()
            dr, dc = MOVES[action]
            pos = (pos[0] + dr, pos[1] + dc)
            heading = action
            actions.append(action)
            if pos in problem.targets:
                seen.add(pos)
            if len(actions) > problem.horizon:
                raise InfeasibleRoute('Candidate exceeds original H.')
    return score_with_deadline(problem, actions, deadline)


def improve_structured(problem, seed_routes, *, budgets=(1., 10., 60., 300.), seed,
                       max_candidates=100_000, clock=time.perf_counter):
    started = clock()
    budgets = tuple(float(x) for x in budgets)
    if (not budgets or any(not math.isfinite(x) or x <= 0 for x in budgets)
            or tuple(sorted(set(budgets))) != budgets):
        raise ValueError('Budgets must be positive, finite, unique and strictly increasing.')
    if not seed_routes or type(max_candidates) is not int or max_candidates < 0:
        raise ValueError('Complete seed routes and a nonnegative candidate cap required.')
    counters = dict(attempted=0, completed=0, accepted=0, infeasible=0, interrupted=0,
                    passes=0, descent=0, perturbations=0)
    kind_counts, snapshots = {}, []
    best = initial = None
    pending_index = 0
    in_progress = False

    def copy_kinds():
        return {kind: dict(value) for kind, value in sorted(kind_counts.items())}

    def snapshot(cutoff, elapsed, termination):
        available = best is not None
        return SearchCheckpoint(cutoff, elapsed, available, best,
            counters['attempted'], counters['completed'], counters['accepted'],
            counters['infeasible'], counters['interrupted'], int(in_progress),
            counters['passes'], counters['perturbations'],
            (100. * (initial.J - best.J) / initial.J if available and initial.J else 0.) if available else None,
            copy_kinds(), termination)

    def observe(elapsed):
        nonlocal pending_index
        # Called before adoption: a candidate finishing after a cutoff never
        # retroactively improves that cutoff's incumbent.
        while pending_index < len(budgets) and elapsed >= budgets[pending_index]:
            snapshots.append(snapshot(budgets[pending_index], elapsed, 'cutoff'))
            pending_index += 1

    deadline = _Budget(started, budgets[-1], clock, observe)
    seeds = []
    for name, actions in sorted(seed_routes.items()):
        seeds.append((name, score_walk(problem, actions, beta=BETA)))
        # Whole seed pool selection must finish before a result is claimed.
        deadline.observe()
    best_name, selected = min(seeds, key=lambda x: (x[1].J, x[0]))
    input_scores = tuple((name, route.J) for name, route in seeds)
    preparation_elapsed = deadline.observe() - started
    initial = best = current = selected
    cache, rng = {}, random.Random(int(seed))
    termination = 'candidate_cap'

    def evaluate(candidate_order):
        nonlocal in_progress, best
        deadline.check()
        kind = candidate_order.kind
        stat = kind_counts.setdefault(kind, dict(attempted=0, completed=0, infeasible=0,
                                                interrupted=0, improved_best=0))
        counters['attempted'] += 1
        stat['attempted'] += 1
        in_progress = True
        try:
            candidate = build_candidate(problem, candidate_order.order, deadline, cache)
            deadline.check()
        except InfeasibleRoute:
            counters['infeasible'] += 1
            stat['infeasible'] += 1
            return None
        except SearchDeadline:
            counters['interrupted'] += 1
            stat['interrupted'] += 1
            raise
        finally:
            in_progress = False
        counters['completed'] += 1
        stat['completed'] += 1
        # A real clock may cross a cutoff between the previous check and this
        # update; observe again before making the new incumbent visible.
        deadline.check()
        if candidate.J < best.J - STRICT_IMPROVEMENT:
            best = candidate
            counters['accepted'] += 1
            stat['improved_best'] += 1
        return candidate

    try:
        deadline.check()
        while counters['attempted'] < max_candidates:
            order = tuple(p for p in current.first_visit_order if p != problem.start)
            if len(order) < 2:
                termination = 'fewer_than_two_unvisited_targets'
                break
            pass_best = current
            full_pass = True
            for candidate_order in deterministic_neighborhood(order, deadline):
                if counters['attempted'] >= max_candidates:
                    full_pass = False
                    break
                candidate = evaluate(candidate_order)
                if candidate is not None and candidate.J < pass_best.J - STRICT_IMPROVEMENT:
                    pass_best = candidate
            if not full_pass:
                break
            counters['passes'] += 1
            if pass_best.J < current.J - STRICT_IMPROVEMENT:
                current = pass_best
                counters['descent'] += 1
                continue
            if len(order) < 4:
                termination = 'small_neighborhood_exhausted'
                break
            if counters['attempted'] >= max_candidates:
                break
            deadline.check()
            counters['perturbations'] += 1
            perturbed = CandidateOrder('perturb_block', perturb_order(order, rng))
            candidate = evaluate(perturbed)
            if candidate is not None:
                current = candidate
    except SearchDeadline:
        termination = 'time_budget'
    elapsed = deadline.observe() - started
    # If the algorithm terminates early, its final incumbent remains available
    # at later cutoffs without sleeping. Counters plateau accordingly.
    while pending_index < len(budgets):
        snapshots.append(snapshot(budgets[pending_index], elapsed, termination))
        pending_index += 1
    assert best.J <= min(x[1] for x in input_scores) + STRICT_IMPROVEMENT
    return StructuredResult(best, best_name, input_scores, tuple(snapshots),
        counters['attempted'], counters['completed'], counters['accepted'],
        counters['infeasible'], counters['interrupted'], counters['passes'],
        counters['descent'], counters['perturbations'], elapsed, preparation_elapsed,
        budgets[-1], termination, len(cache), copy_kinds())
