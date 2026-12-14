from __future__ import annotations

from argparse import Namespace
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'vendor'))
import numpy as np
import run_validation as R


def fixture(*, sparse=False, split='validation'):
    a=np.zeros((50,50),np.uint8)
    if sparse:
        a[0,0]=1;a[-1,-1]=5
    else:
        a[:2,:2]=[[1,5],[1,1]]
    rec=dict(map_id='diagnostic_sparse' if sparse else 'diagnostic_small',
             sha256=R.B.array_hash(a),source='synthetic',split=split,
             pattern='uniform_random',tier='tier_5')
    ic=dict(start=[0,0],heading=1,pair_id='diagnostic_pair')
    return rec,a,ic


def table(rows):
    return {(r['method'],r['stage']):r for r in rows}


class NativeRunnerIntegrationTests(unittest.TestCase):
    def test_native_fixed_and_nested_search_rows_traces_and_warm_start(self):
        rec,a,ic=fixture()
        with tempfile.TemporaryDirectory() as td:
            rows,cached=R.evaluate_map(rec,a,ic,Path(td),'diagnostic-plan',search=True,
                                       seed_budget_sec=5.,budgets=(1.,10.))
            self.assertFalse(cached)
            self.assertEqual(len(rows),50)  # 23 fixed methods + two search checkpoints, each Raw/Refined
            indexed=table(rows)
            self.assertEqual(len(indexed),50)
            self.assertTrue(all(r['is_success'] for r in rows))
            self.assertEqual({r['stage'] for r in rows},{'raw','refined'})
            folder=next((Path(td)/'maps').iterdir())
            saved=json.loads((folder/'rows.json').read_text())
            self.assertEqual(saved,rows)
            with np.load(folder/'traces.npz',allow_pickle=False) as traces:
                self.assertTrue(np.array_equal(traces['priority_map'],a))
                for row in rows:
                    name=row['selected_candidate'];stage=row['stage']
                    actions=traces[name+'__'+stage+'_actions'].tolist()
                    core=R.B.replay(a,ic,actions)
                    native=R.B.scored_prefix(core)
                    self.assertEqual(native['is_success'],row['is_success'])
                    self.assertAlmostEqual(native['fixed_cap_objective_sec'],row['fixed_cap_objective_sec'])
                    self.assertTrue(np.allclose(core.first_visit_time,
                        traces[name+'__'+stage+'_first_visit_time_sec'],equal_nan=True))
            initial=indexed[('Portfolio-J','raw')]['fixed_cap_objective_sec']
            for name in ('Structured-extra1s','Structured-extra10s'):
                raw=indexed[(name,'raw')];ref=indexed[(name,'refined')]
                self.assertLessEqual(raw['fixed_cap_objective_sec'],initial+2e-6)
                self.assertLessEqual(ref['fixed_cap_objective_sec'],raw['fixed_cap_objective_sec']+2e-6)
                self.assertTrue(raw['profile_is_one_nested_run'])
                self.assertTrue(raw['search_checkpoint_available'])
                self.assertEqual(raw['initial_pool_J'],initial)
                self.assertIsNone(raw['total_planning_and_verification_wall_sec'])
                self.assertIsNone(ref['total_planning_and_verification_wall_sec'])
                self.assertGreaterEqual(raw['actual_full_profile_call_sec'],raw['search_preparation_elapsed_sec'])
                self.assertGreaterEqual(raw['checkpoint_budget_plus_construction_and_verification_sec'],raw['extra_search_budget_sec'])
            profile=json.loads((folder/'structured_search.json').read_text())
            self.assertEqual(len(profile['checkpoints']),2)
            self.assertEqual([x['budget_sec'] for x in profile['checkpoints']],[1.,10.])
            self.assertGreaterEqual(profile['actual_full_profile_call_sec'],profile['preparation_elapsed_sec'])

    def test_selector_chooses_raw_objective_once_and_keeps_choice_after_refinement(self):
        rec,a,ic=fixture()
        with tempfile.TemporaryDirectory() as td:
            rows,_=R.evaluate_map(rec,a,ic,Path(td),'diagnostic-plan',seed_budget_sec=5.)
        self.assertEqual(len(rows),46)
        indexed=table(rows)
        for name in ('Sweep-Full-J','Sweep-Trim-J','Sweep-All-J','Portfolio-J'):
            raw=indexed[(name,'raw')];ref=indexed[(name,'refined')]
            names=raw['candidate_names']
            best=min(names,key=lambda n:(indexed[(n,'raw')]['fixed_cap_objective_sec'],names.index(n)))
            self.assertEqual(raw['selected_candidate'],best)
            self.assertEqual(ref['selected_candidate'],best)
            self.assertEqual(raw['selection_stage'],'raw_fixed_before_refinement')
            self.assertEqual(ref['selection_stage'],'raw_fixed_before_refinement')
            self.assertEqual(ref['fixed_cap_objective_sec'],indexed[(best,'refined')]['fixed_cap_objective_sec'])
            summed=sum(indexed[(n,'raw')]['construction_wall_sec'] for n in names)
            self.assertAlmostEqual(raw['construction_wall_sec'],summed)
            checks=sum(indexed[(n,'raw')]['native_raw_replay_wall_sec'] for n in names)
            self.assertAlmostEqual(raw['candidate_pool_native_check_wall_sec'],checks)

    def test_cached_native_trace_hashes_are_checked_before_reuse(self):
        rec,a,ic=fixture()
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)
            first,_=R.evaluate_map(rec,a,ic,out,'diagnostic-plan',seed_budget_sec=5.)
            with patch.object(R.B,'classical_route',side_effect=AssertionError('must not regenerate')), \
                 patch.object(R,'sweep_candidates',side_effect=AssertionError('must not regenerate')):
                second,cached=R.evaluate_map(rec,a,ic,out,'diagnostic-plan',seed_budget_sec=5.)
                self.assertTrue(cached);self.assertEqual(second,first)
            with self.assertRaisesRegex(RuntimeError,'Cached map identity changed'):
                R.evaluate_map(rec,a,ic,out,'different-plan',seed_budget_sec=5.)
            trace=next((out/'maps').glob('*/traces.npz'))
            trace.write_bytes(trace.read_bytes()+b'corruption')
            with self.assertRaisesRegex(RuntimeError,'Cached map artifact changed'):
                R.evaluate_map(rec,a,ic,out,'diagnostic-plan',seed_budget_sec=5.)

    def test_horizon_failures_and_no_complete_search_warm_start_remain_in_rows(self):
        rec,a,ic=fixture(sparse=True)
        with tempfile.TemporaryDirectory() as td:
            rows,_=R.evaluate_map(rec,a,ic,Path(td),'sparse-plan',search=True,
                                  seed_budget_sec=5.,budgets=(1.,10.))
            self.assertEqual(len(rows),50)
            self.assertTrue(all(not r['is_success'] for r in rows))
            self.assertTrue(all(r['actual_completion_time_sec'] is None for r in rows))
            self.assertTrue(all(r['priority_weighted_first_visit_latency_sec'] is None for r in rows))
            for row in rows:
                self.assertEqual(row['fixed_cap_completion_score_sec'],row['fixed_cap_tau_sec'])
            for row in rows:
                if row['method'].startswith('Structured-'):
                    self.assertEqual(row['search_termination'],'no_complete_initial_route')
                    self.assertFalse(row['search_checkpoint_available'])
                    self.assertEqual(row['actual_full_profile_call_sec'],0.)
            folder=next((Path(td)/'maps').iterdir())
            bound=json.loads((folder/'geometric_bound.json').read_text())
            self.assertFalse(bound['full_rectangle_within_H'])
            self.assertTrue((folder/'complete.json').is_file())

    def test_independent_sweep_score_mismatch_stops_without_complete_receipt(self):
        rec,a,ic=fixture()
        original=R.sweep_candidates
        def wrong(problem):
            candidates=list(original(problem))
            candidates[0]=replace(candidates[0],T_prefix=candidates[0].T_prefix+1.)
            return tuple(candidates)
        with tempfile.TemporaryDirectory() as td,patch.object(R,'sweep_candidates',side_effect=wrong):
            with self.assertRaisesRegex(RuntimeError,'Sweep/native prefix_elapsed_time_sec differs'):
                R.evaluate_map(rec,a,ic,Path(td),'mismatch-plan',seed_budget_sec=5.)
            self.assertFalse(list(Path(td).glob('maps/*/complete.json')))

    def test_structured_search_refuses_test_even_if_caller_requests_it(self):
        rec,a,ic=fixture(split='test')
        with tempfile.TemporaryDirectory() as td, \
             patch.object(R,'improve_structured',side_effect=AssertionError('Test search must not execute')):
            with self.assertRaisesRegex(RuntimeError,'Structured search may not run on Test maps'):
                R.evaluate_map(rec,a,ic,Path(td),'test-search-forbidden',search=True,seed_budget_sec=5.)
            self.assertFalse(list(Path(td).glob('maps/*/complete.json')))


    def test_fractional_nested_budgets_have_distinct_rows(self):
        rec,a,ic=fixture()
        with tempfile.TemporaryDirectory() as td:
            rows,_=R.evaluate_map(rec,a,ic,Path(td),'fractional-plan',search=True,
                                  seed_budget_sec=5.,budgets=(.005,.01))
        self.assertEqual(len(rows),50)
        indexed=table(rows)
        self.assertIn(('Structured-extra0.005s','raw'),indexed)
        self.assertIn(('Structured-extra0.01s','raw'),indexed)

    def test_search_independent_checkpoint_score_mismatch_stops(self):
        rec,a,ic=fixture();original=R.improve_structured
        def wrong(*args,**kwargs):
            result=original(*args,**kwargs)
            checkpoints=list(result.checkpoints)
            self.assertTrue(checkpoints[0].available_at_cutoff)
            bad_route=replace(checkpoints[0].best,T=checkpoints[0].best.T+1.)
            checkpoints[0]=replace(checkpoints[0],best=bad_route)
            return replace(result,checkpoints=tuple(checkpoints))
        with tempfile.TemporaryDirectory() as td,patch.object(R,'improve_structured',side_effect=wrong):
            with self.assertRaisesRegex(RuntimeError,'Structured checkpoint/native T or Lw mismatch'):
                R.evaluate_map(rec,a,ic,Path(td),'wrong-search-score',search=True,
                               seed_budget_sec=5.,budgets=(1.,10.))
            self.assertFalse(list(Path(td).glob('maps/*/complete.json')))

    def test_cached_results_cannot_bypass_validation_only_search_gate(self):
        rec,a,ic=fixture()
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)
            R.evaluate_map(rec,a,ic,out,'same-plan',seed_budget_sec=5.)
            before={str(p.relative_to(out)):p.read_bytes() for p in out.rglob('*') if p.is_file()}
            rec=dict(rec,split='test')
            with self.assertRaisesRegex(RuntimeError,'Structured search may not run on Test maps'):
                R.evaluate_map(rec,a,ic,out,'same-plan',search=True,seed_budget_sec=5.)
            after={str(p.relative_to(out)):p.read_bytes() for p in out.rglob('*') if p.is_file()}
            self.assertEqual(before,after)


class PhaseGateTests(unittest.TestCase):
    def call_gate(self, root, *, receipt=None, plan_hashes=None):
        records=[dict(map_id='v'+str(i),sha256='sha'+str(i)) for i in range(180)]
        refs={r['map_id']:{} for r in records}
        out=root/R.OUT
        if receipt is not None:
            (out/'sweep-validation').mkdir(parents=True)
            R.B.write(out/'sweep-validation/status.json',receipt)
            R.B.write(out/'sweep-validation/plan.json',dict(package_hashes=plan_hashes))
        args=Namespace(suite_root=str(root),phase='sweep-test',seed_budget_sec=900.)
        class GatePassed(Exception):pass
        patches=[
            patch.object(R,'package_identity',return_value={'fixture.py':'sha'}),
            patch.object(R.importlib.metadata,'version',return_value='2.2.6'),
            patch.object(R.B,'locate_manifest',return_value=(root/'manifest.csv',records)),
            patch.object(R.B,'reference_rows',return_value=refs),
            patch.object(R.B,'validate_map',return_value=(None,dict(pair_id='validated-pair'))),
            patch.object(R,'make_upload'),
            patch.object(R,'read_csv',return_value=[]),
            patch.object(R,'test_references',side_effect=GatePassed),
            patch.object(R,'validate_test_map',side_effect=AssertionError('Test arrays must not load before gate')),
        ]
        from contextlib import ExitStack
        with ExitStack() as stack:
            for p in patches:stack.enter_context(p)
            return R.run(args)

    def test_sweep_test_requires_all_180_validation_receipt(self):
        cases=(None,{'state':'running','maps':180},{'state':'completed','maps':179})
        for receipt in cases:
            with self.subTest(receipt=receipt),tempfile.TemporaryDirectory() as td:
                with self.assertRaisesRegex(RuntimeError,'Complete deterministic sweep-validation180'):
                    self.call_gate(Path(td),receipt=receipt,plan_hashes={'fixture.py':'sha'})

    def test_sweep_test_rejects_different_validation_package_hashes(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(RuntimeError,'Validation source freeze differs'):
                self.call_gate(Path(td),receipt={'state':'completed','maps':180},
                               plan_hashes={'fixture.py':'different'})

    def test_matching_180_receipt_and_hashes_pass_before_any_test_arrays(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(Exception,'') as caught:
                self.call_gate(Path(td),receipt={'state':'completed','maps':180},
                               plan_hashes={'fixture.py':'sha'})
            self.assertEqual(type(caught.exception).__name__,'GatePassed')


if __name__=='__main__':unittest.main()
