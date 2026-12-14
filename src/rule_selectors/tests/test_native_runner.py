import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import numpy as np

P=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(P))
import run_mask_only as R
from summarize_results import summarize

class NativeRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.records=R.read_json(P/'tests/fixtures/records.json')
        for r in self.records:r['path']=str(P/'tests/fixtures'/r['fixture_file'])

    def tearDown(self):self.temp.cleanup()

    def test_native_real_maps_reference_per_repeat_cache_and_metrics(self):
        refs=R.independent_refs();all_rows=[]
        for rec in self.records:
            a=R.validate_map(rec);rows=[]
            for policy,seeds in R.PLAN:
                for seed in seeds:
                    row,trace=R.native_rollout(a,rec,policy,seed)
                    R.store_route(self.root,rec,policy,seed,'test_source',row,trace)
                    self.assertEqual(row,R.cached_route(self.root,rec,policy,seed,'test_source'))
                    self.assertEqual(row['steps'],len(trace['actions']))
                    if policy=='straight':self.assertEqual(row['steps'],row['native_greedy_checks'])
                    rows.append(row)
            self.assertTrue(all(x['matched'] for x in R.compare_independent(rec,rows,refs)))
            all_rows.extend(rows)
        summarize(all_rows,R.csv_read(P/'provenance/ppo_reference_all.csv'),self.root,[],False)
        summary=R.csv_read(self.root/'summary.csv')
        self.assertEqual(len(summary),16)
        self.assertTrue(all(r['full_domain']=='False' for r in summary))
        self.assertEqual({r['n_ppo_models'] for r in R.csv_read(self.root/'same_mask_comparison_summary.csv')},{'2','3'})
        first=self.records[0];policy='straight'
        _,_,trace,_=R.route_cache(self.root,first,policy,0,'test_source')
        trace.write_bytes(b'corrupt')
        with self.assertRaisesRegex(RuntimeError,'trace'):R.cached_route(self.root,first,policy,0,'test_source')

    def test_progress_does_not_imply_completion_within_H(self):
        a=np.zeros((50,50),dtype=np.uint8);a[0,0]=1;a[49,49]=5
        rec={'map_id':'diagnostic_far_two_cells','map_sha256':R.array_hash(a),'source':'diagnostic','split':'diagnostic',
             'pattern':'far_two','tier':'none','initial_pair_id':'diagnostic','start_r':0,'start_c':0,'start_heading':1,'active_cells':2,'max_steps':10}
        row,_=R.native_rollout(a,rec,'straight',0)
        self.assertEqual(row['is_success'],0);self.assertEqual(row['steps'],10)
        self.assertIsNone(row['T_sec']);self.assertIsNone(row['Lw_sec'])
        self.assertEqual(row['Tdagger_sec'],row['Z_sec']);self.assertEqual(row['evaluation_stop_kind'],'external_action_cap')
        self.assertEqual(row['raw_native_termination_reason'],'budget_exhausted')
        self.assertAlmostEqual(row['Ltilde_sec'],5*row['Z_sec']/6)

    def test_resume_and_nonfatal_upload_failure_in_own_output(self):
        from original_selector_gate import frozen_gate_records
        out=self.root/R.OUT;out.mkdir()
        def ready(root,callback,**kwargs):callback({'state':'ready','reason':'local fixture, no server'},0)
        rec=next(r for r in self.records if r['split']=='test')
        refs=R.csv_read(P/'provenance/historical_selectors.csv')
        tasks=[]
        for family in ('strict','relaxed'):
            for policy in ('original_random','original_priority_greedy'):
                match={r['stage']:r for r in refs if r['map_id']==rec['map_id'] and r['mask_family'].lower()==family and r['policy']==policy}
                self.assertEqual(set(match),{'Raw','Refined'})
                tasks.append(dict(record=rec,mask_family=family,policy=policy,rule_run_seed=42,reference_rows=match))
        # Production selects four distinct maps; this orchestration regression
        # repeats the one locally available Test map to exercise all 16 tasks.
        tasks=tasks*4
        phase_names=('strict_validation','strict_synthetic_test')
        common_patches=[mock.patch.object(R,'verify_package',return_value={}),
            mock.patch.object(R,'records',return_value=self.records),
            mock.patch.object(R,'PHASES',phase_names),
            mock.patch.dict(R.PHASE_COUNTS,{'strict_validation':1,'strict_synthetic_test':1}),
            mock.patch.object(R,'wait_until_ready',side_effect=ready),
            mock.patch('original_selector_gate.frozen_gate_records',return_value=tasks)]
        import contextlib,io
        with contextlib.ExitStack() as stack:
            for patch in common_patches:stack.enter_context(patch)
            stack.enter_context(mock.patch.object(R,'make_upload',side_effect=OSError('fixture upload race')))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            R.run(self.root,'fixture1')
        self.assertEqual(R.read_json(out/'status.json')['state'],'completed')
        with contextlib.ExitStack() as stack:
            for patch in common_patches:stack.enter_context(patch)
            stack.enter_context(mock.patch.object(R,'native_rollout',side_effect=AssertionError('completed Raw must be reused')))
            stack.enter_context(mock.patch.object(R,'refine_route',side_effect=AssertionError('completed Refined must be reused')))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            R.run(self.root,'fixture2')
        status=R.read_json(out/'status.json')
        self.assertEqual(status['completed_routes_total'],24)
        self.assertEqual(status['completed_stage_rows'],48)
        self.assertEqual(status['reference_gate_state'],'passed')
        self.assertTrue((out/'NEXT_UPLOAD.zip').is_file())

if __name__=='__main__':unittest.main()
