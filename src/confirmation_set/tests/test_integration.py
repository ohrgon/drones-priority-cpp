from __future__ import annotations
import csv,fcntl,os,sys,tempfile,unittest
import subprocess
from unittest.mock import patch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from cpu_coordination import prior_gate,wait_ready,lock_state,cpu_turn
from selection_core import select
import numpy as np

class Integration(unittest.TestCase):
    def completed(self,root):
        write(root/'exp_SELECTORS_CPU_v2/status.json',dict(state='completed'))
        write(root/'exp_B124_MATCHED_40M_seed8_77_gpu23_v1/status.json',
              dict(state='waiting_or_running',trained=[],evaluated=[],active=[dict(phase='train',physical_gpu=2)]))
    def inspect(self,root):
        return prior_gate(root,cpu_inspector=lambda _:dict(state='ready'))
    def test_JLS_stop_and_B_training_do_not_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.completed(root)
            write(root/'exp_JLS_PORTFOLIO_CPU_v2/auto_status.json',dict(state='stopped',error='updated_at'))
            self.assertEqual(self.inspect(root)['state'],'ready')
            write(root/'exp_LOCAL_SEARCH_CPU_v2_1/auto_status.json',dict(state='running'))
            self.assertEqual(self.inspect(root)['state'],'ready')
    def test_wait_callback_then_map_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.completed(root)
            selector=root/'exp_SELECTORS_CPU_v2/status.json'
            write(selector,dict(state='running',updated_at='old'))
            def callback(payload):status(root/'out',**dict(payload,updated_at='copied'))
            def tick(seconds):write(selector,dict(state='completed',updated_at='new'))
            self.assertEqual(wait_ready(root,root/'out','fixture',callback=callback,sleeper=tick,poll=.001,inspector=self.inspect)['state'],'ready')
            with cpu_turn(root,root/'out','fixture',inspector=self.inspect):
                self.assertEqual(lock_state(root/'exp_DEC01_CPU_COORDINATION_v1/.cpu.lock'),'held')
                status(root/'out',state='running',phase='fixture')
            self.assertEqual(read(root/'out/status.json')['state'],'running')
            self.assertEqual(lock_state(root/'exp_DEC01_CPU_COORDINATION_v1/.cpu.lock'),'released')
    def test_active_B_CPU_or_missing_stopped_state_waits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.completed(root);bp=root/'exp_B124_MATCHED_40M_seed8_77_gpu23_v1/status.json'
            for value in [dict(state='waiting_or_running',active=[dict(phase='test')]),dict(state='stopped')]:
                write(bp,value);self.assertEqual(self.inspect(root)['state'],'waiting')
            bp.unlink();self.assertEqual(self.inspect(root)['state'],'waiting')
            bp.write_text('{');self.assertEqual(self.inspect(root)['state'],'waiting')
    def test_dependency_error_is_waiting_not_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.completed(root)
            for value in [dict(state='failed',reason='fixture'),None,dict(state='mystery')]:
                result=prior_gate(root,cpu_inspector=lambda _:value)
                self.assertEqual(result['state'],'waiting')
    def test_selector_live_lock_waits_despite_completed_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.completed(root);p=root/'exp_SELECTORS_CPU_v2/.queue.lock'
            with p.open('wb') as f:
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                self.assertEqual(self.inspect(root)['state'],'waiting')
            self.assertEqual(self.inspect(root)['state'],'ready')
    def test_underscore_names_are_not_truncated(self):
        from route_worker import rule_identity
        for policy in ('original_random','original_priority_greedy'):
            self.assertEqual(rule_identity(dict(method=policy,seed=42)),(policy,42))
        with self.assertRaises(RuntimeError):rule_identity(dict(method='original',seed=42))
        with self.assertRaises(RuntimeError):rule_identity(dict(method='original_random',seed=1))
    def test_fixed_selection_and_failed_abstention(self):
        candidates=[dict(name='dominated',family='x',T=10.,L=6.,success=True),dict(name='better',family='y',T=10.,L=5.,success=True)]
        self.assertEqual(select(candidates,0)['selected']['name'],'better')
        for c in candidates:c['success']=False
        self.assertFalse(select(candidates)['deployable']);self.assertIsNone(select(candidates)['selected'])
    def test_refined_choice_not_old_raw_winner(self):
        c=[dict(name='Rawwinner',family='Sweep',T=10.,L=7.,success=True),dict(name='Refinedwinner',family='Sweep',T=10.,L=6.,success=True)]
        self.assertEqual(select(c)['selected']['name'],'Refinedwinner')
    def test_fixed_failure_score(self):
        from route_worker import normalize
        rec=dict(map_id='x',map_sha256='h',initial_pair_id='p',source='synthetic',split='replication',pattern='x',tier='tier_1',start_r=0,start_c=0,start_heading=0,active_cells=2,max_steps=10)
        row=dict(is_success=False,max_steps=10,time_turn_sec=2.,mission_time_sec=12.,coverage_pct=50.,steps=10)
        trace=dict(priority_map=np.array([[1,3]]),first_visit_time_sec=np.array([[0.,np.nan]]))
        r=normalize(row,rec,'x','x','Raw',trace);self.assertEqual(r['T'],20.);self.assertEqual(r['L'],15.)
    def test_cache_corruption_stops_resume(self):
        from route_worker import commit,route_cache
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rec=dict(map_id='fixture');identity=dict(map_id='fixture',plan='fixed')
            folder,cached=route_cache(root,'x',rec,identity);self.assertIsNone(cached)
            commit(folder,identity,[dict(value=1)],dict(actions=np.array([0,1])),dict(verified=True))
            self.assertEqual(route_cache(root,'x',rec,identity)[1],[dict(value=1)])
            (folder/'traces.npz').write_bytes(b'changed')
            with self.assertRaises(RuntimeError):route_cache(root,'x',rec,identity)
    def test_orphan_worker_retains_inherited_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'.queue.lock';fd=os.open(path,os.O_CREAT|os.O_RDWR,0o600)
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            worker=subprocess.Popen([sys.executable,'-c','import time;print("ready",flush=True);time.sleep(.2)'],pass_fds=(fd,),stdout=subprocess.PIPE,text=True)
            self.assertEqual(worker.stdout.readline().strip(),'ready');os.close(fd)
            self.assertEqual(lock_state(path),'held');worker.wait(timeout=5);worker.stdout.close()
            self.assertEqual(lock_state(path),'released')
    def test_subgroup_and_bootstrap_contract(self):
        from analyze import differences
        data={}
        for r in csv_read(PACKAGE/'provenance/newmaps_seed20261201_manifest.csv'):
            metrics=dict(T=100.,L=40.,J=70.,success=True,tier='tier_'+r['tier'][-1],pattern=r['pattern'])
            methods=['straight','Strict-mean','BCD','Classical18','Relaxed-mean','Sweep-BoundWitness','C21-seed8','C21-seed42','C21-seed77']
            data[r['name']]={m:dict(metrics) for m in methods}
        table,permap=differences(data)
        self.assertEqual({r['n_maps'] for r in table if r['analysis'].startswith('H1')},{60})
        self.assertEqual({r['n_maps'] for r in table if r['analysis'].startswith('A2g')},{30})
        self.assertTrue(all(r['mean_difference']==r['ci95_low']==r['ci95_high']==0 for r in table))
        self.assertTrue(all(r['conclusion']=='not_reproduced' for r in table if r['analysis'].startswith('H1')))

if __name__=='__main__':unittest.main(verbosity=2)
