from __future__ import annotations
import itertools
from pathlib import Path
import random
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'vendor'))

import numpy as np
import structured_search as S
from route_local_search import Problem, InfeasibleRoute, score_walk, problem_from_native
from core_ch4 import ExperimentCore, ExperimentEnvConfig
from planners_ch4 import exact_small_map, shortest_paths, target_path


class ManualClock:
    def __init__(self): self.value = 0.
    def __call__(self): return self.value
    def advance(self, seconds): self.value += seconds


def unlimited_deadline():
    return S._Budget(0., 100., lambda: 0., lambda elapsed: None)


def native_fixture():
    a = np.zeros((50,50), np.uint8)
    a[:2,:2] = [[1,5],[1,1]]
    core = ExperimentCore(ExperimentEnvConfig(mask_mode='boundary'))
    core.reset(a,start=(0,0),heading=1,seed=42)
    return core, problem_from_native(core)


class StructuredSearchTests(unittest.TestCase):
    def test_small_actual_search_matches_exact_native_optimum(self):
        core, p = native_fixture()
        result = S.improve_structured(p, {'bad':(2,1,0)}, budgets=(1.,10.),
                                      seed=8,max_candidates=200,clock=lambda:0.)
        exact = exact_small_map(core,beta=.5,time_limit_sec=5,max_states=50000)
        self.assertEqual(exact.status,'optimal')
        self.assertAlmostEqual(result.best.J,exact.objective)
        self.assertGreater(result.accepted_changes,0)
        self.assertEqual(result.perturbations_attempted,0)
        # Validate the whole selected walk through the original environment.
        for action in result.best.actions: core.step(action)
        self.assertEqual(core.covered_cells_count,core.target_cells_count)
        self.assertAlmostEqual(result.best.T,core.elapsed_time_sec)
        row=core.info(final=True)
        self.assertAlmostEqual(result.best.Lw,row['priority_weighted_first_visit_latency_sec'])

    def test_heading_connector_cost_matches_native_dijkstra(self):
        for heading in range(4):
            core,p=native_fixture()
            core.heading=heading
            p=Problem(p.weights,p.start,heading,p.horizon,p.straight_sec,p.turn_sec)
            expected,_=target_path(shortest_paths(core),(1,1))
            actions=S._connector(p,p.start,heading,(1,1),unlimited_deadline(),{})
            total=0.;h=heading
            for action in actions:
                total+=p.straight_sec if action==h else p.turn_sec;h=action
            self.assertAlmostEqual(total,expected)

    def test_incidental_visits_recomputed_from_entire_walk(self):
        p=Problem(((1,0,1,0,5),),(0,0),1,25,1.,2.)
        r=S.build_candidate(p,((0,4),(0,2)),unlimited_deadline(),{})
        self.assertEqual(r.actions,(1,1,1,1))
        self.assertEqual(r.first_visit_order,((0,0),(0,2),(0,4)))
        self.assertAlmostEqual(r.Lw,22./7.)
        self.assertEqual(r,score_walk(p,r.actions))

    def test_original_horizon_applies_to_rebuilt_route(self):
        p=Problem(((1,0,1,0,5),),(0,0),1,3,1.,2.)
        with self.assertRaises(InfeasibleRoute):
            S.build_candidate(p,((0,4),(0,2)),unlimited_deadline(),{})

    def test_invalid_complete_seed_fails_explicitly(self):
        _,p=native_fixture()
        with self.assertRaises(InfeasibleRoute):
            S.improve_structured(p,{'invalid':(3,)},budgets=(1.,),seed=8)

    def test_best_seed_preserved_exactly_when_no_candidates(self):
        _,p=native_fixture()
        result=S.improve_structured(p,{'worse':(2,1,0),'best':(1,2,3)},
                                    budgets=(1.,10.,60.,300.),seed=8,max_candidates=0,clock=lambda:0.)
        self.assertEqual(result.best.actions,(1,2,3))
        self.assertEqual(result.best_input_name,'best')
        self.assertEqual(result.candidates_attempted,0)
        self.assertTrue(all(c.best==result.best and c.available_at_cutoff for c in result.checkpoints))
        self.assertTrue(all(c.termination=='candidate_cap' for c in result.checkpoints))

    def test_crossed_cutoff_uses_previous_completed_incumbent(self):
        _,p=native_fixture()
        good=score_walk(p,(1,2,3));bad=score_walk(p,(2,1,0));clock=ManualClock()
        def slow_candidate(*args):
            clock.advance(1.5)
            return good
        with patch.object(S,'build_candidate',side_effect=slow_candidate):
            result=S.improve_structured(p,{'bad':bad.actions},budgets=(1.,10.),
                                        seed=42,max_candidates=1,clock=clock)
        self.assertEqual(result.checkpoints[0].best,bad)
        self.assertEqual(result.checkpoints[0].accepted_changes,0)
        self.assertEqual(result.checkpoints[0].in_progress_candidates,1)
        self.assertEqual(result.checkpoints[1].best,good)
        self.assertEqual(result.checkpoints[1].accepted_changes,1)

    def test_expensive_incomplete_candidate_never_replaces_seed(self):
        _,p=native_fixture();clock=ManualClock();bad=score_walk(p,(2,1,0))
        good=score_walk(p,(1,2,3))
        def slow_candidate(*args):clock.advance(12.);return good
        with patch.object(S,'build_candidate',side_effect=slow_candidate):
            result=S.improve_structured(p,{'bad':bad.actions},budgets=(1.,10.),seed=42,clock=clock)
        self.assertEqual(result.best,bad)
        self.assertEqual(result.completed_candidates,0)
        self.assertEqual(result.interrupted_candidates,1)
        self.assertTrue(all(c.best==bad for c in result.checkpoints))
        self.assertEqual(result.termination,'time_budget')

    def test_seed_preparation_time_is_not_hidden_or_backdated(self):
        _,p=native_fixture();clock=ManualClock();original=S.score_walk
        def delayed_score(*args,**kwargs):
            score=original(*args,**kwargs);clock.advance(2.);return score
        with patch.object(S,'score_walk',side_effect=delayed_score):
            result=S.improve_structured(p,{'bad':(2,1,0),'good':(1,2,3)},budgets=(1.,10.),
                                        seed=77,max_candidates=0,clock=clock)
        self.assertEqual(result.preparation_elapsed_sec,4.)
        self.assertEqual(result.search_elapsed_sec,4.)
        self.assertFalse(result.checkpoints[0].available_at_cutoff)
        self.assertIsNone(result.checkpoints[0].best)
        self.assertEqual(result.checkpoints[1].best,result.best)

    def test_deadline_checked_inside_heading_search(self):
        weights=np.zeros((50,50),dtype=int);weights[0,0]=1;weights[-1,-1]=5
        p=Problem(tuple(tuple(map(int,row)) for row in weights),(0,0),1,500,1.,2.)
        class Tick:
            def __init__(self):self.calls=0
            def __call__(self):self.calls+=1;return self.calls*.01
        clock=Tick();cache={}
        with self.assertRaises(S.SearchDeadline):
            S._connector(p,(0,0),1,(49,49),S._Budget(0.,.04,clock,lambda t:None),cache)
        self.assertGreaterEqual(clock.calls,4)
        self.assertEqual(cache,{})

    def test_perturbation_occurs_only_after_complete_nonimproving_pass(self):
        p=Problem(((1,1,1,1,1),),(0,0),1,25,1.,2.)
        route=score_walk(p,(1,1,1,1));order=route.first_visit_order[1:];trace=[]
        def neighbors(*args):
            for name in ('local_a','local_b'):
                trace.append(name)
                yield S.CandidateOrder(name,order)
        def perturb(*args):trace.append('perturb');return order
        with patch.object(S,'deterministic_neighborhood',side_effect=neighbors), \
             patch.object(S,'build_candidate',return_value=route), \
             patch.object(S,'perturb_order',side_effect=perturb):
            result=S.improve_structured(p,{'base':route.actions},budgets=(1.,),seed=8,
                                        max_candidates=3,clock=lambda:0.)
        self.assertEqual(trace,['local_a','local_b','perturb'])
        self.assertEqual(result.completed_passes,1)
        self.assertEqual(result.perturbations_attempted,1)
        self.assertEqual(result.candidates_attempted,3)

    def test_small_pass_contains_all_pair_reversals_swaps_and_relocations(self):
        order=((0,1),(1,3),(2,2),(3,0))
        actual={c.order for c in S.deterministic_neighborhood(order)}
        expected=set()
        # Reference by explicit permutation edits, not search helpers.
        for i,j in itertools.combinations(range(len(order)),2):
            x=list(order);x[i:j+1]=x[i:j+1][::-1];expected.add(tuple(x))
            x=list(order);x[i],x[j]=x[j],x[i];expected.add(tuple(x))
            for src,dst in ((i,j),(j,i)):
                x=list(order);item=x.pop(src);x.insert(dst,item);expected.add(tuple(x))
        self.assertEqual(actual,expected-{order})

    def test_large_strip_and_block_neighbors_move_whole_groups(self):
        order=tuple((r,c) for r in range(4) for c in (range(5) if r%2==0 else range(4,-1,-1)))
        candidates=list(S.deterministic_neighborhood(order))
        self.assertTrue(any(c.kind=='row_strip_swap' for c in candidates))
        self.assertTrue(any(c.kind.startswith('block8_') for c in candidates))
        self.assertTrue(any(c.kind.startswith('nearby_') for c in candidates))
        for candidate in candidates:
            self.assertEqual(set(candidate.order),set(order))
            self.assertEqual(len(candidate.order),len(order))
        swapped=next(c.order for c in candidates if c.kind=='row_strip_swap')
        self.assertGreater(sum(a!=b for a,b in zip(order,swapped)),2)

    def test_geometric_neighbors_prioritize_close_cells_far_in_sequence(self):
        order=((0,0),)+tuple((10+i,10) for i in range(10))+((0,1),)
        pairs=S.nearby_pairs(order)
        self.assertIn((0,11),pairs)
        distances=[abs(order[i][0]-order[j][0])+abs(order[i][1]-order[j][1]) for i,j in pairs]
        self.assertEqual(distances,sorted(distances))
        self.assertLess(pairs.index((0,11)),pairs.index((0,1)))

    def test_seeded_perturbations_preserve_the_complete_target_set(self):
        order=tuple((r,c) for r in range(4) for c in range(4))
        first=[S.perturb_order(order,random.Random(seed)) for seed in range(20)]
        second=[S.perturb_order(order,random.Random(seed)) for seed in range(20)]
        self.assertEqual(first,second)
        for changed in first:
            self.assertEqual(len(changed),len(order));self.assertEqual(set(changed),set(order))


if __name__=='__main__':unittest.main()
