from __future__ import annotations
from collections import Counter
from pathlib import Path
import math
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT/'vendor'))
sys.path.insert(0,str(ROOT))
import numpy as np
import run_validation as R


class ReportingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.refs=R.comparison_references()
        cls.identity=R.test_references()

    def new_rows(self, method='Sweep-All-J', failure=None):
        result=[]
        for stage in ('raw','refined'):
            for mid, ident in self.identity.items():
                base=self.refs[(stage,'strict',mid)]
                failed=mid==failure
                t=(100. if stage=='raw' else 50.)+(1000. if failed else 0.)
                lw=(80. if stage=='raw' else 30.)+(500. if failed else 0.)
                result.append(dict(stage=stage,source=ident['source'],method=method,map_id=mid,
                    map_sha256=ident['map_sha256'],initial_pair_id=ident['initial_pair_id'],
                    pattern=base['pattern'],tier=base['tier'],is_success=not failed,
                    fixed_cap_completion_score_sec=t,fixed_cap_weighted_first_visit_latency_sec=lw,
                    fixed_cap_objective_sec=(t+lw)/2,mission_time_sec=None if failed else t,
                    priority_weighted_first_visit_latency_sec=None if failed else lw))
        return result

    def test_real_original_reference_sets_and_identity_are_complete(self):
        self.assertEqual(len(self.refs),9760)
        self.assertEqual(set((s,m) for s,m,_ in self.refs),
            {(s,m) for s in ('raw','refined') for m in ('strict','relaxed','BCD','WLG')})
        ids=set(self.identity)
        for stage in ('raw','refined'):
            for method in ('strict','relaxed','BCD','WLG'):
                rr=[r for (s,m,_),r in self.refs.items() if (s,m)==(stage,method)]
                self.assertEqual({r['map_id'] for r in rr},ids)
                self.assertEqual(Counter(r['source'] for r in rr),{'synthetic':720,'osm':500})
                self.assertEqual({int(r['n_models']) for r in rr},{3 if method in ('strict','relaxed') else 1})
                for r in rr:
                    ident=self.identity[r['map_id']]
                    self.assertEqual(r['map_sha256'],ident['map_sha256'])
                    self.assertEqual(r['initial_pair_id'],ident['initial_pair_id'])
                    self.assertEqual(r['pattern'],ident['pattern'])
                    self.assertEqual(r['tier'],ident['tier'])

    def test_all_maps_and_672_common_intersection_preserve_failure(self):
        common=sorted(mid for mid,ident in self.identity.items() if ident['source']=='synthetic'
            and all(float(self.refs[('raw',m,mid)]['success_pp'])==100 for m in ('strict','relaxed','BCD','WLG')))
        self.assertEqual(len(common),672)
        rows=self.new_rows(failure=common[0])
        compared=R.compare_original(rows,self.refs)
        for stage in ('raw','refined'):
            for source,n,orig_common in (('synthetic',720,672),('osm',500,500)):
                selected=[r for r in compared if (r['stage'],r['source'],r['original_method'])==(stage,source,'relaxed')]
                full=next(r for r in selected if r['group']=='all_maps')
                shared=next(r for r in selected if r['group']=='common_success_original_and_candidate')
                self.assertEqual(full['n_maps'],n)
                self.assertEqual(full['original_full_domain_n'],n)
                self.assertEqual(full['original_common_success_n'],orig_common)
                self.assertEqual(shared['n_maps'],orig_common-(source=='synthetic'))
                self.assertEqual(shared['new_success_pct'],100.)
                expected_success=100*(719/720) if source=='synthetic' else 100.
                self.assertAlmostEqual(full['new_success_pct'],expected_success)
                original=[self.refs[(stage,'relaxed',r['map_id'])] for r in rows if r['stage']==stage and r['source']==source]
                self.assertAlmostEqual(full['original_Tdagger'],math.fsum(float(r['T_dagger_sec']) for r in original)/n)
                raw_candidates=[r for r in rows if r['stage']==stage and r['source']==source]
                self.assertAlmostEqual(full['new_Tdagger'],math.fsum(r['fixed_cap_completion_score_sec'] for r in raw_candidates)/n)
                self.assertEqual(full['interpretation'],'existing_Test_post_development_diagnostic_not_heldout_confirmation')

    def test_uniform_tiers_have_24_maps_and_all_tier5_has_144(self):
        rows=self.new_rows()
        summarized=R.summaries(rows)
        compared=R.compare_original(rows,self.refs)
        for stage in ('raw','refined'):
            for tier in range(1,6):
                group='uniform_alternating_tier_'+str(tier)
                record=next(r for r in summarized if (r['stage'],r['source'],r['group'])==(stage,'synthetic',group))
                self.assertEqual(record['n_maps'],24)
                original=next(r for r in compared if (r['stage'],r['source'],r['group'],r['original_method'])==(stage,'synthetic',group,'BCD'))
                self.assertEqual(original['n_maps'],24)
            dense=next(r for r in summarized if (r['stage'],r['source'],r['group'])==(stage,'synthetic','all_tier_5'))
            self.assertEqual(dense['n_maps'],144)
            full=next(r for r in summarized if (r['stage'],r['source'],r['group'])==(stage,'synthetic','all_maps'))
            self.assertEqual(full['n_maps'],720)
            self.assertIn('conditional_on_this_method_success',full['own_success_scope'])

    def test_comparison_rejects_new_map_or_initial_identity_change(self):
        for field in ('map_sha256','initial_pair_id'):
            with self.subTest(field=field):
                rows=self.new_rows();rows[0][field]='wrong'
                with self.assertRaises(RuntimeError):R.compare_original(rows,self.refs)

    def test_selector_uses_completion_then_raw_J_not_each_metric(self):
        records={'A':{'raw':dict(is_success=True,fixed_cap_objective_sec=75.,T=50.,Lw=100.)},
                 'B':{'raw':dict(is_success=True,fixed_cap_objective_sec=35.,T=60.,Lw=10.)},
                 'C':{'raw':dict(is_success=False,fixed_cap_objective_sec=1.,T=None,Lw=None)}}
        self.assertEqual(R.selected_name(['A','B','C'],records),'B')
        records['A']['raw']['fixed_cap_objective_sec']=35.
        self.assertEqual(R.selected_name(['A','B','C'],records),'A')
        for r in records.values():r['raw']['is_success']=False
        self.assertEqual(R.selected_name(['A','B','C'],records),'C')

    def test_native_small_map_selector_identity_and_all_candidate_costs(self):
        a=np.zeros((50,50),np.uint8);a[4:6,7:10]=np.array([[5,1,3],[2,4,1]],np.uint8)
        sha=R.B.array_hash(a);ic=R.B.initial_condition(a,sha)
        rec=dict(map_id='audit/small.npy',sha256=sha,source='synthetic',split='validation',pattern='uniform_random',tier='tier_5')
        with tempfile.TemporaryDirectory() as tmp:
            rows,cached=R.evaluate_map(rec,a,ic,Path(tmp),'audit-fixture',search=False,seed_budget_sec=10.)
            self.assertFalse(cached)
            self.assertEqual(len(rows),46)
            by={(r['method'],r['stage']):r for r in rows}
            for label in ('Sweep-BoundWitness','Sweep-Full-J','Sweep-Trim-J','Sweep-All-J','Portfolio-J'):
                raw=by[(label,'raw')];ref=by[(label,'refined')]
                self.assertEqual(raw['selected_candidate'],ref['selected_candidate'])
                self.assertEqual(ref['selection_stage'],'raw_fixed_before_refinement')
                self.assertEqual(raw['candidate_names'],ref['candidate_names'])
                source_raw=by[(raw['selected_candidate'],'raw')]
                source_ref=by[(raw['selected_candidate'],'refined')]
                for field in ('fixed_cap_completion_score_sec','fixed_cap_weighted_first_visit_latency_sec','fixed_cap_objective_sec'):
                    self.assertEqual(raw[field],source_raw[field])
                    self.assertEqual(ref[field],source_ref[field])
                generated=sum(by[(name,'raw')]['construction_wall_sec'] for name in raw['candidate_names'])
                checked=sum(by[(name,'raw')]['native_raw_replay_wall_sec'] for name in raw['candidate_names'])
                self.assertAlmostEqual(raw['construction_wall_sec'],generated)
                self.assertAlmostEqual(raw['candidate_pool_native_check_wall_sec'],checked)
                self.assertAlmostEqual(raw['total_planning_and_verification_wall_sec'],generated+checked)
                self.assertAlmostEqual(ref['total_planning_and_verification_wall_sec'],generated+checked+source_ref['refinement_wall_sec']+source_ref['native_refined_replay_wall_sec'])
            portfolio=by[('Portfolio-J','raw')]
            self.assertEqual(len(portfolio['candidate_names']),18)
            self.assertEqual(portfolio['fixed_cap_objective_sec'],min(by[(name,'raw')]['fixed_cap_objective_sec'] for name in portfolio['candidate_names']))

    def test_search_checkpoint_rows_do_not_claim_nominal_budget_as_observed_wall(self):
        from structured_search import SearchCheckpoint
        from route_local_search import score_walk
        a=np.zeros((50,50),np.uint8);a[4:6,7:10]=np.array([[5,1,3],[2,4,1]],np.uint8)
        sha=R.B.array_hash(a);ic=R.B.initial_condition(a,sha)
        rec=dict(map_id='audit/profile.npy',sha256=sha,source='synthetic',split='validation',pattern='uniform_random',tier='tier_5')
        def fake_profile(problem, complete, *, budgets, seed):
            scored=[(name,score_walk(problem,actions)) for name,actions in complete.items()]
            name,best=min(scored,key=lambda x:x[1].J)
            cps=tuple(SearchCheckpoint(budget_sec=seconds,observed_elapsed_sec=seconds,
                available_at_cutoff=True,best=best,candidates_attempted=i,completed_candidates=i,
                accepted_changes=0,infeasible_candidates=0,interrupted_candidates=0,in_progress_candidates=0,
                completed_passes=0,perturbations_attempted=0,improvement_pct=0.,per_kind={},termination='audit_mock')
                for i,seconds in enumerate(budgets))
            return SimpleNamespace(best=best,best_input_name=name,input_scores=tuple((n,r.J) for n,r in scored),
                checkpoints=cps,search_elapsed_sec=300.25,preparation_elapsed_sec=.25,
                candidates_attempted=3,completed_candidates=3,accepted_changes=0,infeasible_candidates=0,
                interrupted_candidates=0,completed_passes=0,perturbations_attempted=0,
                termination='audit_mock',per_kind={},version='reporting_test_only')
        with tempfile.TemporaryDirectory() as tmp,patch.object(R,'improve_structured',side_effect=fake_profile):
            rows,_=R.evaluate_map(rec,a,ic,Path(tmp),'profile-audit',search=True,seed_budget_sec=10.)
        profile=[r for r in rows if r['method'].startswith('Structured-extra')]
        self.assertEqual(len(profile),8)
        for r in profile:
            self.assertIsNone(r['total_planning_and_verification_wall_sec'])
            self.assertEqual(r['actual_full_profile_call_sec'],300.25)
            self.assertTrue(r['profile_is_one_nested_run'])
            self.assertIn('do not sum per-row times',r['profile_wall_accounting_note'])
            self.assertGreaterEqual(r['checkpoint_budget_plus_construction_and_verification_sec'],r['extra_search_budget_sec'])
            self.assertEqual(r['fixed_cap_objective_sec'],r['initial_pool_J'])


if __name__=='__main__':unittest.main()
