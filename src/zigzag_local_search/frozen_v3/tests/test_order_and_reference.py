from __future__ import annotations

from collections import Counter
import copy
import csv
import math
from pathlib import Path
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
import evaluation_order as E
import reference_comparison as C


def read_csv(name):
    with (ROOT/'provenance'/name).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


class TestOrderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.identities = read_csv('original_test1220_identity.csv')

    def test_frozen_full_order_preserves_all_ids_and_expected_prefixes(self):
        before = copy.deepcopy(self.identities)
        rows = E.prioritize_test(self.identities)
        self.assertEqual(self.identities, before)
        self.assertEqual({r['map_id'] for r in rows}, {r['map_id'] for r in before})
        self.assertEqual(len(rows), 1220)
        self.assertEqual(Counter(r['source'] for r in rows), {'synthetic': 720, 'osm': 500})
        self.assertEqual(Counter(E.test_order_group(r) for r in rows), E.EXPECTED_GROUP_COUNTS)
        offset = 0
        for group in E.GROUP_ORDER:
            count = E.EXPECTED_GROUP_COUNTS[group]
            part = rows[offset:offset+count]
            self.assertTrue(all(E.test_order_group(r) == group for r in part))
            self.assertEqual([r['map_id'] for r in part], sorted(r['map_id'] for r in part))
            offset += count
        for part in (rows[:24], rows[24:48]):
            self.assertEqual(Counter(r['pattern'] for r in part), {p: 8 for p in E.UNIFORM_PATTERNS})
        osm_positions = [i+1 for i, r in enumerate(rows) if r['source'] == 'osm']
        self.assertEqual((min(osm_positions), max(osm_positions)), (577, 1076))

    def test_order_is_independent_of_observed_outcomes_and_input_order(self):
        altered = copy.deepcopy(self.identities)
        random.Random(91).shuffle(altered)
        for index, row in enumerate(altered):
            row['T_dagger_sec'] = -index
            row['L_tilde_sec'] = index*999
            row['is_success'] = index % 2 == 0
        self.assertEqual([r['map_id'] for r in E.prioritize_test(altered)],
                         [r['map_id'] for r in E.prioritize_test(self.identities)])

    def test_osm_is_never_promoted_by_pattern_or_tier_text(self):
        osm = dict(map_id='osm', source='osm', split='test', pattern='uniform_random', tier='tier_5')
        synthetic = dict(osm, map_id='syn', source='synthetic')
        self.assertEqual(E.test_order_group(osm), 'remaining')
        self.assertEqual(E.test_order_group(synthetic), 'uniform_tier5')
        self.assertEqual([r['map_id'] for r in E.prioritize_test([osm, synthetic], False)], ['syn', 'osm'])

    def test_wrong_total_domain_groups_duplicates_and_split_are_rejected(self):
        cases = [self.identities[:-1], self.identities[:-1]+[self.identities[0]]]
        wrong_domain = copy.deepcopy(self.identities)
        wrong_domain[0]['source'] = 'synthetic'
        cases.append(wrong_domain)
        wrong_group = copy.deepcopy(self.identities)
        target = next(r for r in wrong_group if E.test_order_group(r) == 'uniform_tier5')
        target['tier'] = 'tier_4'
        cases.append(wrong_group)
        wrong_split = copy.deepcopy(self.identities)
        wrong_split[0]['split'] = 'validation'
        cases.append(wrong_split)
        for rows in cases:
            with self.subTest(first=rows[0]['map_id'], count=len(rows)):
                with self.assertRaises(ValueError): E.prioritize_test(rows)
        with self.assertRaises(ValueError):
            E.prioritize_test([self.identities[0], self.identities[0]], False)

    def test_original_reported_lexicographic_positions_are_reproducible(self):
        rows = sorted(self.identities, key=lambda r:r['map_id'])
        expected = {'checkerboard_sparse': (153,160), 'uniform_lattice': (1173,1180), 'uniform_random': (1213,1220)}
        for pattern, interval in expected.items():
            positions = [i+1 for i,r in enumerate(rows) if r['pattern'] == pattern and r['tier'] == 'tier_5']
            self.assertEqual((min(positions), max(positions)), interval)


class RefinedReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.references = read_csv('main_comparison_per_map.csv')
        cls.by_key = {(r['stage'],r['method'],r['map_id']):r for r in cls.references}

    def pair(self, method='BCD'):
        old = next(r for r in self.references if r['stage']=='refined' and r['method']==method)
        row = {k:old[k] for k in ('method','stage','source','map_id','map_sha256','initial_pair_id')}
        row.update(is_success=True, fixed_cap_completion_score_sec=float(old['T_dagger_sec']),
                   fixed_cap_weighted_first_visit_latency_sec=float(old['L_tilde_sec']))
        return row,dict(old)

    def test_historical_values_match_both_methods_without_mutation(self):
        for method in ('BCD','WLG'):
            row,old = self.pair(method)
            before = copy.deepcopy((row,old))
            fields = C.refined_reference_fields(row,old)
            self.assertEqual((row,old),before)
            self.assertEqual(fields['reference_refined_comparison_status'],'complete_match')
            self.assertTrue(fields['reference_refined_values_match'])
            self.assertEqual(fields['delta_T_vs_reference_sec'],0.)
            self.assertEqual(fields['delta_Lw_vs_reference_sec'],0.)
            self.assertEqual(fields['reference_refined_delta_scope'],'complete_T_Lw')

    def test_numerical_differences_are_recorded_without_raising(self):
        row,old = self.pair()
        row['fixed_cap_completion_score_sec'] += 5.
        row['fixed_cap_weighted_first_visit_latency_sec'] -= 3.
        fields = C.refined_reference_fields(row,old)
        self.assertEqual(fields['reference_refined_comparison_status'],'complete_difference')
        self.assertFalse(fields['reference_refined_values_match'])
        self.assertAlmostEqual(fields['delta_T_vs_reference_sec'],5.)
        self.assertAlmostEqual(fields['delta_Lw_vs_reference_sec'],-3.)
        self.assertFalse(fields['reference_refined_numeric_difference_is_blocking'])

    def test_incomplete_run_is_not_mislabeled_as_complete_match(self):
        row,old = self.pair()
        row['is_success'] = False
        fields = C.refined_reference_fields(row,old)
        self.assertTrue(fields['reference_refined_T_score_match'])
        self.assertFalse(fields['reference_refined_values_match'])
        self.assertEqual(fields['reference_refined_comparison_status'],'new_incomplete')
        self.assertEqual(fields['reference_refined_delta_scope'],'failure_inclusive_Tdagger_Ltilde')
        row['fixed_cap_completion_score_sec'] += 1000.
        self.assertAlmostEqual(C.refined_reference_fields(row,old)['delta_T_vs_reference_sec'],1000.)

    def test_key_identity_and_domain_mismatches_remain_blocking(self):
        for key in ('method','stage','map_id','map_sha256','initial_pair_id','source'):
            row,old = self.pair()
            old[key] = 'wrong'
            with self.subTest(key=key), self.assertRaises(ValueError):
                C.refined_reference_fields(row,old)
        for key in ('method','stage','map_id','map_sha256','initial_pair_id'):
            row,old = self.pair()
            del old[key]
            with self.subTest(missing=key), self.assertRaises(ValueError):
                C.refined_reference_fields(row,old)

    def test_selectors_other_methods_and_raw_stage_cannot_claim_refined_match(self):
        for method in ('strict','Portfolio-J','Sweep-All-J'):
            row,old = self.pair()
            row['method'] = old['method'] = method
            with self.subTest(method=method), self.assertRaises(ValueError):
                C.refined_reference_fields(row,old)
        row,old = self.pair()
        row['stage'] = old['stage'] = 'raw'
        with self.assertRaises(ValueError): C.refined_reference_fields(row,old)

    def test_tolerance_is_explicit_and_nonfinite_values_are_rejected(self):
        row,old = self.pair()
        row['fixed_cap_completion_score_sec'] += 1e-7
        fields = C.refined_reference_fields(row,old)
        self.assertTrue(fields['reference_refined_values_match'])
        self.assertEqual(fields['reference_refined_abs_tol_sec'],2e-6)
        self.assertEqual(fields['reference_refined_rel_tol'],1e-9)
        for field in ('fixed_cap_completion_score_sec','fixed_cap_weighted_first_visit_latency_sec'):
            broken = dict(row, **{field:float('nan')})
            with self.subTest(field=field), self.assertRaises(ValueError):
                C.refined_reference_fields(broken,old)

    def test_reference_refinement_change_counts_and_whole_domain_means(self):
        expected = {
            ('BCD','synthetic'):(720,145,1.5134373931558802,.7694349717579341),
            ('BCD','osm'):(500,93,.8540037673754884,.28569507296024244),
            ('WLG','synthetic'):(720,0,0.,0.),
            ('WLG','osm'):(500,0,0.,0.),
        }
        for (method,source),(n,changed,tmean,lmean) in expected.items():
            raw = [r for r in self.references if (r['stage'],r['method'],r['source']) == ('raw',method,source)]
            dt=[];dl=[]
            for r in raw:
                refined=self.by_key[('refined',method,r['map_id'])]
                self.assertEqual(r['map_sha256'],refined['map_sha256'])
                self.assertEqual(r['initial_pair_id'],refined['initial_pair_id'])
                self.assertEqual(float(refined['success_pp']),100.)
                dt.append(float(r['T_dagger_sec'])-float(refined['T_dagger_sec']))
                dl.append(float(r['L_tilde_sec'])-float(refined['L_tilde_sec']))
            with self.subTest(method=method,source=source):
                self.assertEqual(len(raw),n)
                self.assertEqual(sum(x>2e-6 for x in dt),changed)
                self.assertEqual(sum(x>2e-6 for x in dl),changed)
                self.assertAlmostEqual(math.fsum(dt)/n,tmean,places=10)
                self.assertAlmostEqual(math.fsum(dl)/n,lmean,places=10)
                self.assertTrue(all(x >= -2e-6 for x in dt+dl))


if __name__ == '__main__':
    unittest.main()
