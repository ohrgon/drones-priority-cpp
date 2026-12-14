"""Targeted native replay/cache and real launcher tests; no server data used."""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

PACKAGE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PACKAGE))
import run_local_search as R
import numpy as np


class NativeCacheTests(unittest.TestCase):
    def fixture(self,root):
        a=np.zeros((50,50),np.uint8);a[:2,:2]=[[1,5],[1,1]]
        sha=R.B.array_hash(a);ic=R.B.initial_condition(a,sha)
        rec=dict(map_id='fixture_validation_2x2',sha256=sha,source='synthetic',split='validation',pattern='fixture',tier='tier_1')
        source=root/'source';source.mkdir()
        R.V.evaluate_map(rec,a,ic,source,'source-id',search=False)
        return a,ic,rec,source

    def test_real_native_routes_source_checks_outputs_and_resume(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);a,ic,rec,source=self.fixture(root);out=root/'new';out.mkdir()
            with patch.object(R,'source_plan',return_value=(source,'source-id')):
                rows,cached=R.evaluate_map(root,rec,a,ic,out,'new-id',(0.1,0.2))
                self.assertFalse(cached);self.assertEqual(len(rows),6)
                initial=next(r['fixed_cap_objective_sec'] for r in rows if r['method']=='Portfolio-J' and r['stage']=='raw')
                self.assertTrue(all(r['is_success'] for r in rows))
                self.assertTrue(all(r['fixed_cap_objective_sec']<=initial+2e-6 for r in rows))
                for row in rows:
                    self.assertGreaterEqual(row['recorded_nonsearch_component_wall_sec'],row['recorded_construction_refinement_wall_sec'])
                    self.assertNotIn('reconstructed_planning_budget_sec',row)
                    self.assertNotIn('reconstructed_recorded_components_budget_sec',row)
                    self.assertNotIn('reconstructed_construction_search_refinement_sec',row)
                    self.assertEqual(row['search_clock'],'time.process_time')
                    self.assertEqual(row['extra_search_budget_sec'],row['extra_search_budget_cpu_sec'])
                    self.assertFalse(row['per_cutoff_wall_time_measured'])
                    self.assertIsNone(row['per_cutoff_search_wall_sec'])
                again,hit=R.evaluate_map(root,rec,a,ic,out,'new-id',(0.1,0.2))
                self.assertTrue(hit);self.assertEqual(again,rows)
                self.assertTrue(R.V.summaries(rows))
                folder=R.V.map_folder(out,rec)
                with np.load(folder/'traces.npz',allow_pickle=False) as traces:
                    for row in rows:
                        key=row['method']+'__'+row['stage']
                        replay=R.B.replay(a,ic,traces[key+'_actions'],map_id=rec['map_id'])
                        self.assertAlmostEqual(replay.elapsed_time_sec,row['mission_time_sec'])
                        self.assertTrue(np.allclose(replay.first_visit_time,traces[key+'_first_visit_time_sec'],equal_nan=True))

    def test_scheduler_wait_does_not_spend_search_cpu_budget_and_wall_is_separate(self):
        # Delay each seed check to model descheduling without consuming its CPU
        # allowance. The unchanged real engine must still make a valid early
        # CPU checkpoint even though >0.3 wall seconds have already passed.
        import structured_search as S
        real_score=S.score_walk
        def delayed_score(*args,**kwargs):
            time.sleep(.02)
            return real_score(*args,**kwargs)
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);a,ic,rec,source=self.fixture(root);out=root/'cpu';out.mkdir()
            with (patch.object(R,'source_plan',return_value=(source,'source-id')),
                  patch.object(S,'score_walk',side_effect=delayed_score)):
                rows,_=R.evaluate_map(root,rec,a,ic,out,'cpu-id',(.1,.2))
            early=next(r for r in rows if r['method']=='JLS-extra0.1s' and r['stage']=='raw')
            self.assertTrue(early['search_checkpoint_available'])
            self.assertGreater(early['actual_full_search_profile_wall_sec'],.30)
            self.assertGreater(early['actual_full_search_profile_wall_sec']-
                               early['actual_full_search_call_cpu_sec'],.25)
            self.assertLess(early['actual_full_search_profile_cpu_sec'],.20)
            self.assertEqual(early['checkpoint']['elapsed_unit'],'process_cpu_seconds')
            record=R.B.read(R.V.map_folder(out,rec)/'search.json')
            self.assertEqual(record['clock'],'time.process_time')
            self.assertEqual(record['actual_search_call_wall_sec'],early['actual_full_search_profile_wall_sec'])

    def test_source_corruption_rejected_before_search(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);a,ic,rec,source=self.fixture(root)
            traces=R.V.map_folder(source,rec)/'traces.npz';traces.write_bytes(traces.read_bytes()+b'corrupt')
            with patch.object(R,'source_plan',return_value=(source,'source-id')):
                with self.assertRaisesRegex(RuntimeError,'artifact changed'):
                    R.source_routes(root,rec,a,ic)

    def test_selector_completion_and_lock_required(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);out=root/R.SELECTOR_OUT;out.mkdir()
            with patch.object(R.G,'inspect_mask_cpu_work',return_value=dict(state='ready')):
                self.assertEqual(R.cpu_inspector(root)['state'],'waiting')
                R.B.write(out/'status.json',dict(state='stopped',error='fixture'))
                self.assertEqual(R.cpu_inspector(root)['state'],'failed')
                R.B.write(out/'status.json',dict(state='completed'))
                self.assertEqual(R.cpu_inspector(root)['state'],'waiting')
                with (out/'.queue.lock').open('w') as lock:
                    fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
                    self.assertEqual(R.cpu_inspector(root)['state'],'waiting')
                self.assertEqual(R.cpu_inspector(root)['state'],'ready')

    def test_upload_is_own_output_only(self):
        import zipfile
        with tempfile.TemporaryDirectory() as td:
            out=Path(td);R.B.write(out/'status.json',dict(state='fixture'))
            (out/'resume').mkdir();(out/'resume/transient.json').write_text('{}')
            R.make_upload(out)
            with zipfile.ZipFile(out/'NEXT_UPLOAD.zip') as z:
                self.assertIn('status.json',z.namelist())
                self.assertIn('package/PROTOCOL.json',z.namelist())
                self.assertNotIn('resume/transient.json',z.namelist())


FAKE=r'''
import fcntl,json,os,time
from pathlib import Path
from datetime import datetime,timezone
VERSION='fixture_only'
OUT='fixture_result'
def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def read(p):return json.loads(Path(p).read_text())
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+'.writing.'+str(os.getpid()));t.write_text(json.dumps(v));os.replace(t,p)
class B:
    require=staticmethod(require)
    read=staticmethod(read)
    write=staticmethod(write)
def package_identity():return {'fixture':'unchanged'}
def make_upload(out):pass
def run(args):
    root=Path(args.suite_root);out=root/OUT;out.mkdir(exist_ok=True)
    with (out/'.run.lock').open('a+') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (out/'events.jsonl').open('a') as f:
            f.write(json.dumps(dict(phase=args.phase,pid=os.getpid(),gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),threads=os.environ.get('OMP_NUM_THREADS')))+'\n')
        if args.phase=='check':return
        if args.phase=='pilot':
            until=time.monotonic()+5
            while (root/'hold').exists() and time.monotonic()<until:time.sleep(.01)
        if args.phase=='search-test':require((out/'search-validation.done').is_file(),'Test before validation')
        (out/(args.phase+'.done')).write_text('done')
'''


class LauncherTest(unittest.TestCase):
    def test_real_detached_launcher_three_phases_and_duplicate_lock(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);p=root/'package';p.mkdir();(root/'hold').touch()
            shutil.copyfile(PACKAGE/'launch_local_search.py',p/'launch_local_search.py')
            (p/'run_local_search.py').write_text(FAKE)
            cmd=[sys.executable,str(p/'launch_local_search.py'),'--suite-root',str(root)]
            first=subprocess.run(cmd,capture_output=True,text=True,timeout=5)
            self.assertEqual(first.returncode,0,first.stdout+first.stderr)
            second=subprocess.run(cmd,capture_output=True,text=True,timeout=5)
            self.assertEqual(second.returncode,0,second.stdout+second.stderr)
            self.assertIn('ALREADY RUNNING',second.stdout)
            (root/'hold').unlink();out=root/'fixture_result'
            deadline=time.monotonic()+5;status={}
            while time.monotonic()<deadline:
                status=json.loads((out/'auto_status.json').read_text())
                if status.get('state') in ('completed','stopped'):break
                time.sleep(.02)
            self.assertEqual(status.get('state'),'completed',status)
            events=[json.loads(x) for x in (out/'events.jsonl').read_text().splitlines()]
            self.assertEqual([e['phase'] for e in events],['check','pilot','search-validation','search-test'])
            self.assertTrue(all(e['gpu']=='' and e['threads']=='1' for e in events))


if __name__=='__main__':unittest.main()
