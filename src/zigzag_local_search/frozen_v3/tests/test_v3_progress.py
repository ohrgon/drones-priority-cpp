from __future__ import annotations

import copy
import csv
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT/'vendor'))
sys.path.insert(0, str(ROOT))
import numpy as np
import run_validation as R
from evaluation_order import prioritize_test


class EarlyGroupProgressTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.refs = R.comparison_references()
        cls.identities = R.test_references()
        cls.order = prioritize_test(cls.identities.values())

    def prefix_rows(self, count, *, failure=None, omit=None):
        rows=[]
        for identity in self.order[:count]:
            mid=identity['map_id']
            if mid==omit:
                continue
            for stage in ('raw','refined'):
                failed=mid==failure
                t=1000. if failed else 100.
                lw=500. if failed else 50.
                rows.append(dict(
                    stage=stage, source=identity['source'], method='Sweep-All-J',
                    map_id=mid, map_sha256=identity['map_sha256'],
                    initial_pair_id=identity['initial_pair_id'], pattern=identity['pattern'],
                    tier=identity['tier'], is_success=not failed,
                    fixed_cap_completion_score_sec=t,
                    fixed_cap_weighted_first_visit_latency_sec=lw,
                    fixed_cap_objective_sec=.5*(t+lw),
                    mission_time_sec=None if failed else t,
                    priority_weighted_first_visit_latency_sec=None if failed else lw))
        return rows

    def one(self, output, group, stage='refined'):
        return next(r for r in output if r['stage']==stage and r['group']==group
                    and r['original_method']=='relaxed')

    def test_first24_complete_tier5_without_claiming_domain_complete(self):
        compared=R.compare_original(self.prefix_rows(24),self.refs)
        for stage in ('raw','refined'):
            group=self.one(compared,'uniform_alternating_tier_5',stage)
            self.assertEqual(group['n_maps'],24)
            self.assertEqual(group['expected_group_n'],24)
            self.assertTrue(group['new_group_evaluation_complete'])
            self.assertFalse(group['new_domain_evaluation_complete'])
            all_maps=self.one(compared,'all_maps',stage)
            self.assertEqual(all_maps['n_maps'],24)
            self.assertEqual(all_maps['expected_group_n'],720)
            self.assertFalse(all_maps['new_group_evaluation_complete'])

    def test_first48_complete_both_tier5_and_tier4(self):
        compared=R.compare_original(self.prefix_rows(48),self.refs)
        for tier in (4,5):
            for stage in ('raw','refined'):
                group=self.one(compared,'uniform_alternating_tier_'+str(tier),stage)
                self.assertEqual(group['n_maps'],24)
                self.assertEqual(group['expected_group_n'],24)
                self.assertTrue(group['new_group_evaluation_complete'])
                self.assertFalse(group['new_domain_evaluation_complete'])

    def test_one_failure_still_completes_evaluation_and_keeps_failed_score(self):
        failure=self.order[0]['map_id']
        rows=self.prefix_rows(24,failure=failure)
        compared=R.compare_original(rows,self.refs)
        for stage in ('raw','refined'):
            group=self.one(compared,'uniform_alternating_tier_5',stage)
            self.assertEqual(group['n_maps'],24)
            self.assertTrue(group['new_group_evaluation_complete'])
            self.assertFalse(group['new_domain_evaluation_complete'])
            self.assertAlmostEqual(group['new_success_pct'],100*23/24)
            self.assertAlmostEqual(group['new_Tdagger'],(23*100+1000)/24)
            self.assertAlmostEqual(group['new_Ltilde'],(23*50+500)/24)

    def test_missing_one_map_is_not_completed_even_if_other_rows_succeed(self):
        rows=self.prefix_rows(48,omit=self.order[0]['map_id'])
        compared=R.compare_original(rows,self.refs)
        for stage in ('raw','refined'):
            incomplete=self.one(compared,'uniform_alternating_tier_5',stage)
            self.assertEqual(incomplete['n_maps'],23)
            self.assertEqual(incomplete['expected_group_n'],24)
            self.assertFalse(incomplete['new_group_evaluation_complete'])
            self.assertEqual(incomplete['new_success_pct'],100.)
            complete=self.one(compared,'uniform_alternating_tier_4',stage)
            self.assertTrue(complete['new_group_evaluation_complete'])


class NativeReferenceIntegrationTests(unittest.TestCase):
    def fixture(self):
        a=np.zeros((50,50),np.uint8)
        a[:2,:2]=[[1,5],[1,1]]
        rec=dict(map_id='diagnostic_small_refined_crosscheck',sha256=R.B.array_hash(a),
                 source='synthetic',split='test',pattern='uniform_random',tier='tier_5')
        ic=dict(start=[0,0],heading=1,pair_id='diagnostic_pair')
        return rec,a,ic

    def build_native_reference(self, rec,a,ic, *, different_refined=True):
        with tempfile.TemporaryDirectory() as td:
            original,_=R.evaluate_map(rec,a,ic,Path(td),'native-reference-fixture',seed_budget_sec=5.)
        references={}
        for row in original:
            if row['method'] not in ('BCD','WLG'):
                continue
            self.assertTrue(row['is_success'])
            ref={k:row[k] for k in ('method','stage','source','map_id','map_sha256','initial_pair_id')}
            delta_t=3. if row['stage']=='refined' and different_refined else 0.
            delta_l=4. if row['stage']=='refined' and different_refined else 0.
            ref.update(T_dagger_sec=str(row['fixed_cap_completion_score_sec']+delta_t),
                       L_tilde_sec=str(row['fixed_cap_weighted_first_visit_latency_sec']+delta_l),
                       success_pp='100.0',n_models='1')
            references[(row['stage'],row['method'],row['map_id'])]=ref
        return references

    def test_refined_differences_are_nonblocking_and_stay_off_selector_rows(self):
        rec,a,ic=self.fixture()
        refs=self.build_native_reference(rec,a,ic)
        before=copy.deepcopy(refs)
        with tempfile.TemporaryDirectory() as td:
            rows,cached=R.evaluate_map(rec,a,ic,Path(td),'native-refined-difference',seed_budget_sec=5.,reference=refs)
            self.assertFalse(cached)
            self.assertEqual(len(rows),46)
            self.assertEqual(len(list(Path(td).glob('maps/*/complete.json'))),1)
        self.assertEqual(refs,before)
        compared=[]
        for row in rows:
            actual_classical_refined=row['stage']=='refined' and row['method'] in ('BCD','WLG')
            if actual_classical_refined:
                compared.append(row)
                self.assertEqual(row['reference_refined_comparison_status'],'complete_difference')
                self.assertFalse(row['reference_refined_values_match'])
                self.assertAlmostEqual(row['delta_T_vs_reference_sec'],-3.)
                self.assertAlmostEqual(row['delta_Lw_vs_reference_sec'],-4.)
                self.assertFalse(row['reference_refined_numeric_difference_is_blocking'])
            else:
                self.assertFalse(any(k.startswith('reference_refined_') for k in row))
                self.assertNotIn('delta_T_vs_reference_sec',row)
                self.assertNotIn('delta_Lw_vs_reference_sec',row)
        self.assertEqual({r['method'] for r in compared},{'BCD','WLG'})

    def test_raw_reference_disagreement_still_blocks_and_leaves_no_complete_receipt(self):
        rec,a,ic=self.fixture()
        refs=self.build_native_reference(rec,a,ic,different_refined=False)
        refs[('raw','BCD',rec['map_id'])]['T_dagger_sec']=str(float(refs[('raw','BCD',rec['map_id'])]['T_dagger_sec'])+1.)
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(RuntimeError,'BCD/WLG Raw reproduction mismatch'):
                R.evaluate_map(rec,a,ic,Path(td),'raw-mismatch-still-blocking',seed_budget_sec=5.,reference=refs)
            self.assertFalse(list(Path(td).glob('maps/*/complete.json')))


if __name__=='__main__':
    unittest.main()
