"""Prototype objective-directed open-walk local search; no training or file writes.

Physical boundary constraint only, not Strict/B6 action-mask admissibility.
Keeps each supplied feasible complete action sequence as an incumbent candidate.
Every rebuilt route is scored on the entire walk, including incidental visits.
Search budget/neighborhood effectiveness still require Validation calibration.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import cached_property
import heapq
import math
from typing import Mapping, Sequence

MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))

class InfeasibleRoute(ValueError):
    pass

@dataclass(frozen=True)
class Problem:
    weights: tuple[tuple[float, ...], ...]
    start: tuple[int, int]
    heading: int
    horizon: int
    straight_sec: float
    turn_sec: float

    def __post_init__(self):
        if not self.weights or not self.weights[0] or any(len(r) != len(self.weights[0]) for r in self.weights):
            raise ValueError('A nonempty rectangular weight grid is required')
        if any(not math.isfinite(w) or w < 0 or w > 5 or int(w) != w for row in self.weights for w in row):
            raise ValueError('Expected original integer priorities 0..5')
        if not self.targets or type(self.heading) is not int or self.heading not in range(4) or type(self.horizon) is not int or self.horizon < 0:
            raise ValueError('Invalid targets, heading or action horizon')
        if not (0 < self.straight_sec <= self.turn_sec < math.inf) or not self.inside(self.start):
            raise ValueError('Invalid motion cost or initial position')

    @cached_property
    def targets(self):
        return frozenset((r,c) for r,row in enumerate(self.weights) for c,w in enumerate(row) if w > 0)

    @cached_property
    def bbox(self):
        cells = self.targets
        return min(r for r,c in cells), max(r for r,c in cells), min(c for r,c in cells), max(c for r,c in cells)

    def inside(self, cell):
        lo,hi,left,right = self.bbox
        return lo <= cell[0] <= hi and left <= cell[1] <= right

@dataclass(frozen=True)
class ScoredRoute:
    actions: tuple[int, ...]
    T: float
    Lw: float
    J: float
    first_visit_order: tuple[tuple[int, int], ...]
    first_visit_times: tuple[float, ...]

@dataclass(frozen=True)
class SearchResult:
    best: ScoredRoute
    best_input_name: str
    input_scores: tuple[tuple[str, float], ...]
    candidates_evaluated: int
    accepted_changes: int
    infeasible_candidates: int


def problem_from_native(core) -> Problem:
    """Snapshot an already-reset native core before its first action."""
    if core.steps != 0:
        raise ValueError('Use the shared initial state, not a partially executed route')
    return Problem(tuple(tuple(float(w) for w in row) for row in core.weight_map),
                   tuple(map(int,core.drone_pos)),int(core.heading),int(core.max_steps),
                   float(core.time_straight_sec),float(core.time_turn_sec))


def score_walk(problem: Problem, actions: Sequence[int], *, beta=.5) -> ScoredRoute:
    if not 0 <= beta <= 1:
        raise ValueError('beta must lie in [0,1]')
    if len(actions) > problem.horizon:
        raise InfeasibleRoute('Action horizon exceeded')
    targets = problem.targets
    visited = {problem.start: 0.0} if problem.start in targets else {}
    pos, heading, elapsed = problem.start, problem.heading, 0.0
    canonical = []
    total_mass = sum(problem.weights[r][c] for r,c in targets)
    remaining = total_mass - sum(problem.weights[r][c] for r,c in visited)
    integral = 0.0
    for value in actions:
        if len(visited) == len(targets):
            raise InfeasibleRoute('Input has a tail after completion')
        if isinstance(value,bool) or int(value) != value or int(value) not in range(4):
            raise InfeasibleRoute('Invalid action identifier')
        action = int(value)
        dr,dc = MOVES[action]; destination = (pos[0]+dr,pos[1]+dc)
        if not problem.inside(destination):
            raise InfeasibleRoute('Movement leaves the original active bounding box')
        dt = problem.straight_sec if action == heading else problem.turn_sec
        integral += remaining / total_mass * dt
        elapsed += dt
        if destination in targets and destination not in visited:
            visited[destination] = elapsed
            remaining -= problem.weights[destination[0]][destination[1]]
        pos,heading = destination,action
        canonical.append(action)
    if len(visited) != len(targets):
        raise InfeasibleRoute('Coverage incomplete')
    latency = sum(problem.weights[r][c]*t for (r,c),t in visited.items())/total_mass
    if not math.isclose(integral,latency,rel_tol=1e-10,abs_tol=1e-8):
        raise AssertionError('First-visit/waiting-time identity failed')
    return ScoredRoute(tuple(canonical),elapsed,latency,(1-beta)*elapsed+beta*latency,
                       tuple(visited),tuple(visited.values()))


def connector(problem: Problem, start, heading, target) -> tuple[int, ...]:
    """Heading-aware shortest travel-time connection; incidental targets allowed.

    The complete candidate is separately checked against H. This helper does not
    claim a shortest connection under a step resource or a progress mask.
    """
    if not problem.inside(start) or target not in problem.targets:
        raise InfeasibleRoute('Invalid connector endpoint')
    source = (*start,heading)
    distances, previous = {source:0.0}, {}
    heuristic = lambda s: (abs(s[0]-target[0])+abs(s[1]-target[1]))*problem.straight_sec
    queue = [(heuristic(source),0.0,source)]
    while queue:
        _,cost,state = heapq.heappop(queue)
        if cost > distances[state]+1e-12:
            continue
        if state[:2] == target:
            result=[]
            while state != source:
                state,action = previous[state]; result.append(action)
            return tuple(reversed(result))
        r,c,h = state
        for a,(dr,dc) in enumerate(MOVES):
            cell=(r+dr,c+dc)
            if not problem.inside(cell):
                continue
            nxt=(*cell,a); new=cost+(problem.straight_sec if a==h else problem.turn_sec)
            if new < distances.get(nxt,math.inf)-1e-12:
                distances[nxt]=new; previous[nxt]=(state,a)
                heapq.heappush(queue,(new+heuristic(nxt),new,nxt))
    raise InfeasibleRoute('No connection exists')


def build_walk(problem: Problem, order, *, beta=.5) -> ScoredRoute:
    desired = problem.targets - {problem.start}
    if len(order) != len(desired) or set(order) != desired:
        raise InfeasibleRoute('Order must contain each initially unvisited target once')
    seen = {problem.start} & problem.targets
    pos,heading,actions = problem.start,problem.heading,[]
    for target in order:
        if target in seen:
            continue
        for action in connector(problem,pos,heading,target):
            dr,dc=MOVES[action]; pos=(pos[0]+dr,pos[1]+dc)
            heading=action; actions.append(action)
            if pos in problem.targets: seen.add(pos)
            if len(actions)>problem.horizon:
                raise InfeasibleRoute('Rebuilt candidate exceeds H')
    return score_walk(problem,actions,beta=beta)


def neighbors(order):
    """Deterministic open-path reversals and single-target relocations."""
    n=len(order)
    for length in range(2,n+1):
        for i in range(n-length+1):
            yield order[:i]+tuple(reversed(order[i:i+length]))+order[i+length:]
    for i in range(n):
        rest=order[:i]+order[i+1:]
        for j in range(n):
            if j!=i: yield rest[:j]+(order[i],)+rest[j:]


def improve(problem: Problem, seed_routes: Mapping[str, Sequence[int]], *, max_candidates: int, beta=.5) -> SearchResult:
    if not seed_routes or type(max_candidates) is not int or max_candidates<0:
        raise ValueError('Provide complete seed paths and an explicit nonnegative search budget')
    seeds=[(name,score_walk(problem,actions,beta=beta)) for name,actions in seed_routes.items()]
    name,best=min(seeds,key=lambda item:item[1].J)
    input_scores=tuple((n,s.J) for n,s in seeds)
    attempts=accepted=rejected=0
    seen_orders=set()
    while attempts<max_candidates:
        order=tuple(p for p in best.first_visit_order if p!=problem.start)
        changed=False
        for proposal in neighbors(order):
            if proposal in seen_orders: continue
            seen_orders.add(proposal)
            if attempts>=max_candidates: break
            attempts+=1
            try: candidate=build_walk(problem,proposal,beta=beta)
            except InfeasibleRoute:
                rejected+=1;continue
            if candidate.J < best.J-1e-9:
                best=candidate;accepted+=1;changed=True;break
        if not changed: break
    # Exact input actions remain available when no improvement is accepted.
    assert best.J <= min(value for _,value in input_scores)+1e-9
    return SearchResult(best,name,input_scores,attempts,accepted,rejected)
