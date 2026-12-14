"""Tests isolate real statistical failure modes, using small transparent fixtures."""
import csv
import tempfile
import unittest
from pathlib import Path

from summarize_results import summarize


def read(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))


def fixture():
    refs, rules = [], []
    for family in ('Strict', 'Relaxed'):
        for stage in ('Raw', 'Refined'):
            for i in range(3):
                identity = dict(mask_family=family, stage=stage, split='test', source='synthetic',
                    map_id='test/m' + str(i), map_sha256='hash' + str(i), initial_pair_id='pair' + str(i),
                    pattern='pattern', tier='tier_1')
                for offset, seed in enumerate((8, 42, 77)):
                    fail = family == 'Relaxed' and i == 2 and seed == 42
                    t = (10 * (i + 1) + offset) * (1 if stage == 'Raw' else .8)
                    refs.append(dict(identity, train_seed=seed, policy='ppo', **metrics(t, fail)))
                fail = family == 'Relaxed' and i == 1
                t = (10 * (i + 1) - 1) * (1 if stage == 'Raw' else .8)
                policy = 'straight' if family == 'Strict' else 'priority_visited'
                rules.append(dict(identity, policy=policy, rule_run_seed=0, **metrics(t, fail)))
    return refs, rules


def metrics(t, fail=False):
    cap_t, cap_l = (100., 80.) if fail else (t, .5 * t)
    return dict(is_success=0 if fail else 1, coverage_pct=50. if fail else 100.,
        T_sec='' if fail else t, Lw_sec='' if fail else .5 * t,
        Tdagger_sec=cap_t, Ltilde_sec=cap_l, Jdagger_sec=.5 * (cap_t + cap_l))


class ReportingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.out = Path(self.temp.name)
        self.refs, self.rules = fixture()

    def tearDown(self):
        self.temp.cleanup()

    def run_report(self, **kwargs):
        return summarize(kwargs.pop('rows', self.rules), kwargs.pop('refs', self.refs), self.out,
            kwargs.pop('completed', []), expected_map_counts={('test', 'synthetic'): 3, ('validation', 'synthetic'): 3},
            bootstrap_reps=200, **kwargs)

    def test_failures_retained_and_common_set_is_control_specific(self):
        self.run_report()
        rows = read(self.out / 'same_mask_comparison_summary.csv')
        t = next(r for r in rows if r['mask_family'] == 'relaxed' and r['stage'] == 'raw' and r['metric'] == 'Tdagger_sec')
        self.assertAlmostEqual(float(t['rule_mean']), 46.)
        self.assertAlmostEqual(float(t['ppo_mean']), (11 + 21 + 54) / 3)
        self.assertGreater(float(t['delta_rule_minus_ppo']), 0)
        common = next(r for r in read(self.out / 'common_success_comparison.csv')
                      if r['mask_family'] == 'relaxed' and r['stage'] == 'raw')
        self.assertEqual(common['common_n'], '1')
        self.assertAlmostEqual(float(common['delta_control_minus_ppo_T_sec']), -2)
        table = read(self.out / 'table18c_relaxed_refined_common_success.csv')
        self.assertEqual(len(table), 1)
        self.assertEqual(table[0]['common_n'], '1')
        self.assertAlmostEqual(float(table[0]['ppo_T_sec_sd']), .8)

    def test_family_and_stage_are_never_pooled(self):
        self.run_report()
        self.assertEqual(len(read(self.out / 'summary.csv')), 4)
        self.assertEqual(len(read(self.out / 'rule_per_map.csv')), 12)
        a = read(self.out / 'table18a_strict_refined.csv')
        self.assertEqual(len(a), 1)
        self.assertEqual(a[0]['every_run_completes_full_domain'], 'True')

    def test_incomplete_random_repetitions_skipped_and_fixed_original_is_one(self):
        strict = [r for r in self.rules if r['mask_family'] == 'Strict']
        random = [dict(r, policy='random', rule_run_seed=s) for r in strict for s in (1, 2)]
        history = [dict(r, policy='original_random', rule_run_seed=42) for r in strict]
        self.run_report(rows=random, historical_rows=history)
        rows = read(self.out / 'rule_per_map.csv')
        self.assertTrue(all(r['policy'] == 'original_random' for r in rows))
        random += [dict(r, policy='random', rule_run_seed=3, **metrics(50.)) for r in strict]
        self.run_report(rows=random, historical_rows=history)
        rows = read(self.out / 'rule_per_map.csv')
        m = next(r for r in rows if r['policy'] == 'random' and r['stage'] == 'raw' and r['map_id'] == 'test/m0')
        self.assertAlmostEqual(float(m['Tdagger_sec']), (9 + 9 + 50) / 3)
        self.assertEqual(m['n_rule_repetitions'], '3')

    def test_bootstrap_gates_each_family_and_preserves_previous_stage(self):
        self.run_report(bootstrap=True, completed=['strict_synthetic_test'])
        path = self.out / 'paired_bootstrap_20000.csv'
        rows = read(path)
        self.assertEqual(len(rows), 10)  # five metrics, Raw and Refined
        self.assertTrue(all(r['mask_family'] == 'strict' for r in rows))
        before = path.read_bytes()
        self.run_report(bootstrap=False, completed=[])
        self.assertEqual(path.read_bytes(), before)
        self.run_report(bootstrap=True, completed=['strict_synthetic_test', 'relaxed_synthetic_test'])
        rows = read(path)
        self.assertEqual(len(rows), 20)
        self.assertEqual({r['mask_family'] for r in rows}, {'strict', 'relaxed'})

    def test_partial_domain_never_gets_a_ci(self):
        subset = [r for r in self.rules if r['map_id'] != 'test/m2']
        self.run_report(rows=subset, bootstrap=True, completed=['strict_synthetic_test', 'relaxed_synthetic_test'])
        self.assertTrue(all(r['full_domain'] == 'False' for r in read(self.out / 'summary.csv')))
        self.assertFalse((self.out / 'paired_bootstrap_20000.csv').exists())

    def test_validation_uses_two_models_despite_test_prefix(self):
        refs = [dict(r, split='validation') for r in self.refs if r['train_seed'] in (8, 77)]
        rules = [dict(r, split='validation') for r in self.rules]
        self.run_report(refs=refs, rows=rules, bootstrap=True,
                        completed=['strict_validation', 'relaxed_validation'])
        self.assertTrue(all(r['n_ppo_models'] == '2' for r in read(self.out / 'summary.csv')))
        self.assertEqual(read(self.out / 'table18a_strict_refined.csv'), [])

    def test_reference_identity_missing_seeds_duplicate_and_nonfinite_failures_rejected(self):
        bad = [dict(self.rules[0], initial_pair_id='wrong')] + self.rules[1:]
        with self.assertRaisesRegex(ValueError, 'identity differ'):
            self.run_report(rows=bad)
        with self.assertRaisesRegex(ValueError, 'seed reference mismatch'):
            self.run_report(refs=self.refs[1:])
        with self.assertRaisesRegex(ValueError, 'Duplicate selector repetition'):
            self.run_report(rows=self.rules + [self.rules[0]])
        bad = [dict(self.rules[0], Tdagger_sec=float('nan'))] + self.rules[1:]
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            self.run_report(rows=bad)

    def test_no_common_success_is_explicit(self):
        rules = [dict(r, **metrics(20., True)) for r in self.rules]
        self.run_report(rows=rules)
        common = read(self.out / 'common_success_comparison.csv')
        self.assertTrue(all(r['common_n'] == '0' for r in common))
        self.assertTrue(all('ppo_T_sec_mean' not in r or r['ppo_T_sec_mean'] == '' for r in common))


if __name__ == '__main__':
    unittest.main(verbosity=2)
