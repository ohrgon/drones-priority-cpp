"""Schema/identity failure tests; separate from native historical replay audit."""
from pathlib import Path
import csv
import copy
import unittest
import original_selector_gate as G

HERE=Path(__file__).resolve().parents[1]


def rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def actual_schema(reference,task):
    r=dict(reference)
    success=int(float(reference['is_success']))
    elapsed=float(reference['mission_time_sec'])
    z=int(reference['max_steps'])*float(reference['time_turn_sec'])
    lw=None if not success else float(reference['priority_weighted_first_visit_latency_sec'])
    lt=float(reference['censored_weighted_waiting_time_sec'])+(z-elapsed)*(1-float(reference['covered_priority_ratio']))
    td=elapsed if success else z
    r.update(stage=G.STAGES[reference['stage']],mask_family=task['mask_family'],policy=task['policy'],
             rule_run_seed=42,T_sec=elapsed if success else None,Lw_sec=lw,elapsed_prefix_sec=elapsed,
             turns=int(reference['turn_count']),Tdagger_sec=td,Ltilde_sec=lt,Jdagger_sec=.5*(td+lt),Z_sec=z)
    return r


class HistoricalGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records=rows(HERE/'provenance/original_identity1400.csv')
        cls.historical=rows(HERE/'tests/fixtures/historical_gate_original32.csv')
        cls.tasks=G.frozen_gate_records(cls.records,cls.historical)

    def test_fixed_four_maps_and_all_32_stage_rows(self):
        self.assertEqual(len(self.tasks),16)
        selected={t['record']['map_id'] for t in self.tasks}
        self.assertEqual(len(selected),4)
        for source in ('synthetic','osm'):
            intended=sorted(r['map_id'] for r in self.records if r['source']==source and r['split']=='test')[:2]
            self.assertTrue(set(intended)<=selected)
        for task in self.tasks:
            for ref in task['reference_rows'].values():
                checks=G.compare_historical(actual_schema(ref,task),ref)
                self.assertTrue(all(c['matched'] for c in checks))

    def test_actual_package_compact_schema_and_empty_union_aliases(self):
        compact=rows(HERE/'provenance/historical_selectors.csv')
        tasks=G.frozen_gate_records(self.records,compact)
        self.assertEqual(len(tasks),16)
        original={(r['map_id'],r['method'],G.STAGES[r['stage']]):r for r in self.historical
                  if r['method'] in G.REVERSE and r['stage'] in G.STAGES}
        for task in tasks:
            for stage,ref in task['reference_rows'].items():
                full=original[task['record']['map_id'],task['historical_method'],stage]
                actual=actual_schema(full,task)
                expected=dict(ref,elapsed_prefix_sec='',mission_time_sec='')
                self.assertTrue(all(c['matched'] for c in G.compare_historical(actual,expected)))

    def test_missing_expected_result_stops_before_running(self):
        task=self.tasks[0];missing=task['reference_rows']['Refined']
        historical=[r for r in self.historical if not (r['map_id']==missing['map_id'] and
                      r['method']==missing['method'] and r['stage']==missing['stage'])]
        with self.assertRaisesRegex(RuntimeError,'missing historical reference'):
            G.frozen_gate_records(self.records,historical)

    def test_initial_identity_or_first_visit_metric_is_rejected(self):
        task=self.tasks[0];ref=task['reference_rows']['Raw']
        for key,delta in (('initial_pair_id','changed'),('start_heading',1),('first_visit_count',1),('Lw_sec',.01)):
            actual=actual_schema(ref,task)
            actual[key]=delta if isinstance(delta,str) else float(actual[key])+delta
            with self.assertRaises(G.GateMismatch) as caught:G.compare_historical(actual,ref)
            self.assertIn(key,[r['metric'] for r in caught.exception.checks if not r['matched']])

    def test_failed_null_latency_and_missing_actual_value(self):
        task,ref=next((t,r) for t in self.tasks for r in t['reference_rows'].values() if int(float(r['is_success']))==0)
        actual=actual_schema(ref,task)
        self.assertTrue(all(c['matched'] for c in G.compare_historical(actual,ref)))
        for wrong in (float('inf'),'broken',0.):
            bad=dict(actual);bad['Lw_sec']=wrong
            with self.assertRaises(G.GateMismatch):G.compare_historical(bad,ref)
        bad=dict(actual);bad.pop('censored_weighted_waiting_time_sec')
        with self.assertRaises(G.GateMismatch) as caught:G.compare_historical(bad,ref)
        self.assertIn('censored_weighted_waiting_time_sec',[r['metric'] for r in caught.exception.checks if not r['matched']])


if __name__=='__main__':unittest.main()
