import contextlib,fcntl,gzip,json,os,sys,tempfile,unittest,subprocess
from pathlib import Path
from unittest.mock import patch
import numpy as np
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
import cpu_gate as G
import run_ratio as R
import analyze_ratio as A
from common import write,read,csv_read,OUT,NEW_OUT,require

class GateTests(unittest.TestCase):
    def fixture(self,root):
        write(root/'exp_SELECTORS_CPU_v2/status.json',dict(state='completed'))
        write(root/'exp_B124_MATCHED_40M_seed8_77_gpu23_v1/status.json',
              dict(state='waiting_or_running',trained=[],evaluated=[],
                   active=[dict(job_id='B2_seed8',phase='train')]))
        write(root/'exp_JLS_PORTFOLIO_CPU_v2/auto_status.json',dict(state='stopped',error='old duplicate updated_at'))

    def test_B_training_and_stopped_JLS_do_not_block(self):
        with tempfile.TemporaryDirectory() as d,patch.object(G,'inspect_mask_cpu_work',return_value={'state':'ready'}):
            root=Path(d);self.fixture(root)
            self.assertEqual(G.prior_gate(root)['state'],'ready')
            with (root/'exp_JLS_PORTFOLIO_CPU_v2/.run.lock').open('w') as f:
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                self.assertEqual(G.prior_gate(root)['state'],'ready')

    def test_active_B_CPU_yields_from_status_or_inspector(self):
        with tempfile.TemporaryDirectory() as d,patch.object(G,'inspect_mask_cpu_work',return_value={'state':'ready'}):
            root=Path(d);self.fixture(root)
            path=root/'exp_B124_MATCHED_40M_seed8_77_gpu23_v1/status.json'
            for phase in ('test','check'):
                write(path,dict(state='waiting_or_running',active=[dict(phase=phase)]))
                self.assertEqual(G.prior_gate(root)['state'],'waiting')
        with tempfile.TemporaryDirectory() as d,patch.object(G,'inspect_mask_cpu_work',return_value={'state':'waiting','reason':'B CPU job lock held'}):
            root=Path(d);self.fixture(root)
            self.assertEqual(G.prior_gate(root)['state'],'waiting')

    def test_stopped_unreadable_missing_dependencies_wait_without_error(self):
        with tempfile.TemporaryDirectory() as d,patch.object(G,'inspect_mask_cpu_work',return_value={'state':'ready'}):
            root=Path(d);self.fixture(root)
            for name in ('exp_SELECTORS_CPU_v2','exp_B124_MATCHED_40M_seed8_77_gpu23_v1'):
                path=root/name/'status.json';original=path.read_bytes()
                for state in ('stopped','failed'):
                    write(path,dict(state=state));self.assertEqual(G.prior_gate(root)['state'],'waiting')
                path.write_text('{');self.assertEqual(G.prior_gate(root)['state'],'waiting')
                path.unlink();self.assertEqual(G.prior_gate(root)['state'],'waiting')
                path.write_bytes(original)
        for observed in ({'state':'failed','reason':'dependency stopped'},{'state':'unexpected'}):
            with tempfile.TemporaryDirectory() as d,patch.object(G,'inspect_mask_cpu_work',return_value=observed):
                root=Path(d);self.fixture(root)
                self.assertEqual(G.prior_gate(root)['state'],'waiting')

    def test_selector_lock_handoff_waits(self):
        with tempfile.TemporaryDirectory() as d,patch.object(G,'inspect_mask_cpu_work',return_value={'state':'ready'}):
            root=Path(d);self.fixture(root)
            with (root/'exp_SELECTORS_CPU_v2/.queue.lock').open('w') as f:
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                self.assertEqual(G.prior_gate(root)['state'],'waiting')
            self.assertEqual(G.prior_gate(root)['state'],'ready')

    def test_shared_lock_serializes_map_turns(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);folder=root/'exp_DEC01_CPU_COORDINATION_v1';folder.mkdir()
            observations=[]
            with (folder/'.cpu.lock').open('w') as held:
                fcntl.flock(held,fcntl.LOCK_EX|fcntl.LOCK_NB)
                def release(_):fcntl.flock(held,fcntl.LOCK_UN)
                with patch.object(G.time,'sleep',side_effect=release):
                    with G.cpu_turn(root,observations.append,inspector=lambda _:dict(state='ready')):
                        with (folder/'.cpu.lock').open('r') as probe:
                            with self.assertRaises(BlockingIOError):fcntl.flock(probe,fcntl.LOCK_EX|fcntl.LOCK_NB)
                self.assertTrue(any('shared map-level' in x.get('reason','') for x in observations))
                fcntl.flock(held,fcntl.LOCK_EX|fcntl.LOCK_NB)

    def test_real_readonly_guard_observes_B_worker_process_and_job_lock(self):
        native_guard=G.inspect_mask_cpu_work
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root)
            write(root/'exp_BETA_CPU_40M_seed42_v1/status.json',dict(state='completed'))
            baseline=root/'exp_BASELINE_SWEEPS_STRUCTURED_v3'
            write(baseline/'auto_status.json',dict(state='completed',completed_phases=['sweep-validation','sweep-test']))
            for phase,count in [('sweep-validation',180),('sweep-test',1220)]:
                write(baseline/phase/'status.json',dict(state='completed',maps=count))
            for name in ('.auto_queue.lock','.run.lock'):(baseline/name).touch()
            def inspect(path):return native_guard(path,dependency_inspector=lambda _:dict(state='ready'))
            with patch.object(G,'inspect_mask_cpu_work',side_effect=inspect):
                self.assertEqual(G.prior_gate(root)['state'],'ready')
                # This is an owned test sleeper, not a training process; its
                # arguments exercise the exact read-only /proc classifier.
                child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(20)',
                    str(root/'b124_same_schedule_v2/run_b124_gpu23.py'),'--worker','test','--plan',
                    str(root/'exp_B124_MATCHED_40M_seed8_77_gpu23_v1/plan.json')])
                try:self.assertEqual(G.prior_gate(root)['state'],'waiting')
                finally:child.terminate();child.wait(timeout=5)
                self.assertEqual(G.prior_gate(root)['state'],'ready')
                job=root/'exp_B124_MATCHED_40M_seed8_77_gpu23_v1/B1_seed8';job.mkdir()
                with (job/'.test.lock').open('w') as f:
                    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    self.assertEqual(G.prior_gate(root)['state'],'waiting')
                self.assertEqual(G.prior_gate(root)['state'],'ready')

    def test_new900_only_after_primary_complete(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.assertEqual(G.new900_gate(root)['state'],'waiting')
            write(root/NEW_OUT/'PRIMARY_COMPLETE.json',dict(state='stopped',maps=900))
            self.assertEqual(G.new900_gate(root)['state'],'waiting')
            write(root/NEW_OUT/'PRIMARY_COMPLETE.json',dict(state='completed',maps=899))
            self.assertEqual(G.new900_gate(root)['state'],'waiting')
            write(root/NEW_OUT/'PRIMARY_COMPLETE.json',dict(state='completed',maps=900))
            self.assertEqual(G.new900_gate(root)['state'],'ready')
    def test_duplicate_launcher_does_not_preflight(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);out=root/OUT;out.mkdir()
            with (out/'.queue.lock').open('w') as f:
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                with patch.object(R,'check',side_effect=AssertionError('must not preflight')):
                    R.launch(root)
    def test_prior_v1_preflight_only_allowed_without_writes(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);prior=root/'exp_RATIO_CONTROLS_CPU_v1'
            write(prior/'preflight.json',dict(state='passed'))
            write(prior/'plan.json',dict(version='v1'))
            before={p.name:p.read_bytes() for p in prior.iterdir()}
            R.require_no_prior_ratio_work(root)
            self.assertEqual(before,{p.name:p.read_bytes() for p in prior.iterdir()})
            self.assertFalse((prior/'.queue.lock').exists())
    def test_prior_v1_queue_and_route_work_block_new_start(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);prior=root/'exp_RATIO_CONTROLS_CPU_v1';prior.mkdir()
            with (prior/'.queue.lock').open('w') as f:
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                with self.assertRaises(RuntimeError):R.require_no_prior_ratio_work(root)
            write(prior/'existing_complete.json',dict(state='completed'))
            with patch.object(R,'check',side_effect=AssertionError('must not preflight')):
                with self.assertRaises(RuntimeError):R.launch(root)
            (prior/'existing_complete.json').unlink()
            trace=prior/'routes'/'strict'/'fixture'/'ratio_seed0_Raw.npz'
            trace.parent.mkdir(parents=True);trace.write_bytes(b'owned-test-trace')
            before=trace.read_bytes()
            with self.assertRaises(RuntimeError):R.require_no_prior_ratio_work(root)
            self.assertEqual(trace.read_bytes(),before)
    def test_prior_v1_active_pid_and_unreadable_record_are_blocked(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);prior=root/'exp_RATIO_CONTROLS_CPU_v1'
            script=root/'ratio_controls_cpu_v1'/'run_ratio.py';script.parent.mkdir()
            script.write_text('import sys\nprint("READY",flush=True)\nsys.stdin.readline()\n')
            child=subprocess.Popen([sys.executable,str(script)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
            try:
                self.assertEqual(child.stdout.readline().strip(),'READY')
                write(prior/'launch.json',dict(pid=child.pid))
                with self.assertRaises(RuntimeError):R.require_no_prior_ratio_work(root)
            finally:child.communicate('release\n',timeout=5)
            # A stopped process with no results is not a completed evaluation.
            R.require_no_prior_ratio_work(root)
            (prior/'launch.json').write_text('{invalid-json')
            with self.assertRaises(ValueError):R.require_no_prior_ratio_work(root)
    def test_export_actions_and_incomplete_null(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)
            row=dict(map_id='map',map_sha256='sha',initial_pair_id='pair',method='ratio-Strict',policy='ratio',rule_run_seed=0,
                     family='strict',stage='Raw',steps=4,is_success=0,max_steps=4,T_sec=None,Lw_sec=None,
                     Tdagger_sec=20.,Ltilde_sec=18.)
            trace=dict(actions=np.asarray([0,1,2,3],dtype=np.uint8),first_visit_time_sec=np.zeros((2,2)))
            R.N.store_route(out,row,'ratio',0,'plan',row,trace,'strict','Raw')
            R.export_routes(out,[row],'plan')
            with gzip.open(out/'ratio_routes.csv.gz','rt') as f:
                import csv
                got=list(csv.DictReader(f))
            self.assertEqual(got[0]['actions'],'0123');self.assertEqual(got[0]['n_actions'],'4')
            self.assertEqual(got[0]['T_sec'],'');self.assertEqual(got[0]['Lw_sec'],'')
            self.assertEqual(read(out/'ratio_routes_manifest.json')['rows'],1)

    def test_comparison_requires_three_seeds_and_keeps_failure_scores(self):
        rows=[];refs=[]
        for i in range(180):
            base=dict(map_id='map'+str(i),map_sha256='sha'+str(i),initial_pair_id='pair'+str(i),
                      source='synthetic',split='validation',pattern='p'+str(i%2),tier='tier_1')
            for family in ('Strict','Relaxed'):
                rows.append(dict(base,method='ratio-'+family,stage='Refined',T_sec=None,Lw_sec=None,
                    Tdagger_sec=20.,Ltilde_sec=10.,is_success=0))
            for method,seeds in [('Strict-PPO',(8,77)),('Relaxed-PPO',(8,42,77)),('straight',(0,)),('WLG',(0,))]:
                for seed in seeds:
                    refs.append(dict(base,method=method,T=22.,L=12.,J=17.,success=1.,seed=seed))
        with tempfile.TemporaryDirectory() as d,patch.object(A,'references',return_value=refs):
            out=Path(d);A.summarize(out,out,rows,out,[])
            compared=csv_read(out/'paired_comparison.csv')
            self.assertEqual(len(compared),9)
            self.assertFalse(any(x['right']=='Strict-PPO' for x in compared))
            self.assertTrue(all(abs(float(x['mean_difference'])+2.)<1e-12 for x in compared))
            cov=read(out/'reference_coverage.json')['contrasts']
            missing=next(x for x in cov if x['split']=='validation' and x['right']=='Strict-PPO')
            self.assertEqual(missing['paired_maps'],0);self.assertEqual(len(missing['missing_reference_maps']),180)

    def test_missing_selector_CSV_preserves_ratio_summary_and_reports_missing(self):
        # Use real bundled PPO references; no selector/baseline CSV is created.
        rec=csv_read(HERE/'frozen_selectors/provenance/ppo_reference_all.csv')[0]
        row={k:rec[k] for k in ('map_id','map_sha256','initial_pair_id','source','split','pattern','tier')}
        row.update(method='ratio-Strict',stage='Refined',Tdagger_sec=20.,Ltilde_sec=10.,is_success=1)
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);A.summarize(out,out,[row],out/'no_new900',[])
            self.assertEqual(len(csv_read(out/'summary.csv')),1)
            coverage=read(out/'reference_coverage.json')
            source=next(r for r in coverage['reference_sources'] if r['source']=='existing_selector_straight')
            self.assertEqual(source['state'],'missing')
            contrast=next(r for r in coverage['contrasts'] if r['source']=='osm' and r['right']=='straight')
            self.assertEqual(contrast['missing_reference_maps'],[row['map_id']])
            self.assertFalse(contrast['comparison_available'])
            self.assertEqual(csv_read(out/'paired_comparison.csv'),[])

    def test_Independent_mismatch_is_saved_and_does_not_mark_verification_passed(self):
        reference=csv_read(HERE/'provenance/independent_ratio_strict_synthetic720_raw_per_map.csv')[0]
        row=dict(map_id=reference['map_id'],pattern=reference['pattern'],tier=reference['tier'],family='strict',stage='Raw')
        for name,ref in [('is_success','ratio_ok'),('active_cells','N'),('max_steps','H'),
                         ('T_sec','ratio_T_sec'),('Lw_sec','ratio_Lw_sec'),('steps','ratio_steps'),
                         ('turns','ratio_turns'),('revisit_steps','ratio_revisit'),('choice_steps','ratio_choice_steps')]:
            row[name]=float(reference[ref])
        row['T_sec']+=1.
        checks=[]
        with tempfile.TemporaryDirectory() as d:
            quality=R.record_independent_check(Path(d),row,reference,checks)
            self.assertEqual(quality['state'],'reference_mismatch')
            self.assertFalse(quality['verified'])
            self.assertEqual(quality['mismatched_maps'],[reference['map_id']])
            self.assertEqual(len(csv_read(Path(d)/'independent_ratio_comparison.csv')),9)
        self.assertEqual(R.reference_quality([])['state'],'incomplete')
        all_checks=[dict(map_id=str(i),metric=str(j),matched=True) for i in range(720) for j in range(9)]
        self.assertTrue(R.reference_quality(all_checks)['verified'])
        all_checks[0]['matched']=False
        self.assertFalse(R.reference_quality(all_checks)['verified'])

if __name__=='__main__':unittest.main()
