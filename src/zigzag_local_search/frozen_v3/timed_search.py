"""Timed, seeded order search; original complete walks remain feasible incumbents.

Budgets apply to this improvement phase only. Seed construction and native replay
are timed separately by the Validation pilot and included in total planning cost.
"""
from __future__ import annotations
from dataclasses import dataclass
import heapq
import math
import random
import time
from route_local_search import MOVES, Problem, ScoredRoute, InfeasibleRoute, score_walk


class DeadlineReached(RuntimeError):
    pass


@dataclass(frozen=True)
class TimedResult:
    best: ScoredRoute
    best_input_name: str
    input_scores: tuple
    candidates_attempted: int
    accepted_changes: int
    infeasible_candidates: int
    interrupted_candidates: int
    search_elapsed_sec: float
    extra_search_budget_sec: float
    termination: str
    connector_cache_entries: int


class Deadline:
    def __init__(self, seconds, clock=time.perf_counter):
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError('A finite nonnegative extra-search budget is required.')
        self.clock=clock;self.started=clock();self.end=self.started+seconds
    def check(self):
        if self.clock() >= self.end:
            raise DeadlineReached()
    def elapsed(self):
        return self.clock()-self.started


def connector(problem,start,heading,target,deadline,cache):
    """Native-cost heading A*; check the deadline also inside the heap search."""
    key=(tuple(start),int(heading),tuple(target))
    deadline.check()
    if key in cache:
        return cache[key]
    source=(*start,heading);distance={source:0.};previous={}
    heuristic=lambda s:(abs(s[0]-target[0])+abs(s[1]-target[1]))*problem.straight_sec
    queue=[(heuristic(source),0.,source)];expanded=0
    while queue:
        if expanded%32==0:deadline.check()
        _,cost,state=heapq.heappop(queue);expanded+=1
        if cost>distance[state]+1e-12:continue
        if state[:2]==target:
            actions=[]
            while state!=source:
                state,action=previous[state];actions.append(action)
            result=tuple(reversed(actions))
            if len(cache)<100_000:cache[key]=result
            return result
        r,c,h=state
        for a,(dr,dc) in enumerate(MOVES):
            cell=(r+dr,c+dc)
            if not problem.inside(cell):continue
            nxt=(*cell,a);new=cost+(problem.straight_sec if a==h else problem.turn_sec)
            if new<distance.get(nxt,math.inf)-1e-12:
                distance[nxt]=new;previous[nxt]=(state,a)
                heapq.heappush(queue,(new+heuristic(nxt),new,nxt))
    raise InfeasibleRoute('No physical connection.')


def build_candidate(problem,order,deadline,cache):
    desired=problem.targets-{problem.start}
    if len(order)!=len(desired) or set(order)!=desired:raise InfeasibleRoute('Invalid visit order.')
    seen={problem.start}&problem.targets
    pos,heading=problem.start,problem.heading;actions=[]
    for target in order:
        deadline.check()
        if target in seen:continue
        for action in connector(problem,pos,heading,target,deadline,cache):
            dr,dc=MOVES[action];pos=(pos[0]+dr,pos[1]+dc);heading=action;actions.append(action)
            if pos in problem.targets:seen.add(pos)
            if len(actions)>problem.horizon:raise InfeasibleRoute('Candidate exceeds original H.')
    deadline.check()
    result=score_walk(problem,actions,beta=.5)
    deadline.check()
    return result


def proposal(order,rng,kind):
    """Seeded global-position reversal, relocation, or exchange; no Test adaptation."""
    n=len(order)
    if n<2:return order
    i,j=sorted(rng.sample(range(n),2))
    if kind==0:return order[:i]+tuple(reversed(order[i:j+1]))+order[j+1:]
    if kind==1:
        if rng.randrange(2):i,j=j,i
        rest=order[:i]+order[i+1:]
        return rest[:j]+(order[i],)+rest[j:]
    out=list(order);out[i],out[j]=out[j],out[i];return tuple(out)


def improve_timed(problem,seed_routes,*,seconds,seed,max_candidates=100_000,clock=time.perf_counter):
    if not seed_routes or type(max_candidates)is not int or max_candidates<0:
        raise ValueError('Complete seed routes and a nonnegative candidate cap are required.')
    seeds=[(name,score_walk(problem,actions,beta=.5)) for name,actions in sorted(seed_routes.items())]
    name,best=min(seeds,key=lambda item:(item[1].J,item[0]))
    input_scores=tuple((n,s.J) for n,s in seeds)
    rng=random.Random(int(seed));deadline=Deadline(seconds,clock);cache={}
    attempted=accepted=rejected=interrupted=completed=0;termination='candidate_cap'
    order=tuple(p for p in best.first_visit_order if p!=problem.start)
    if len(order)<2:termination='fewer_than_two_unvisited_targets'
    else:
        try:
            while attempted<max_candidates:
                deadline.check()
                candidate_order=proposal(order,rng,attempted%3)
                attempted+=1
                try:candidate=build_candidate(problem,candidate_order,deadline,cache)
                except InfeasibleRoute:
                    rejected+=1;continue
                completed+=1
                if candidate.J<best.J-1e-9:
                    best=candidate;accepted+=1
                    order=tuple(p for p in best.first_visit_order if p!=problem.start)
        except DeadlineReached:
            interrupted=int(attempted>completed+rejected)
            termination='time_budget'
    assert best.J<=min(score for _,score in input_scores)+1e-9
    return TimedResult(best,name,input_scores,attempted,accepted,rejected,interrupted,
                       deadline.elapsed(),float(seconds),termination,len(cache))
