"""Real detached-process/lock test with a tiny fake scientific runner."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

FAKE_RUNNER = '''
from pathlib import Path
import hashlib,json,os,time
VERSION='fixture_v1'
OUT='exp_SELECTORS_CPU_v2'
def require(ok,message):
    if not ok: raise RuntimeError(message)
def read_json(path): return json.loads(Path(path).read_text())
def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.writing.'+str(os.getpid()))
    tmp.write_text(json.dumps(value));os.replace(tmp,path)
def verify_package():
    p=Path(__file__).parent
    return {n:hashlib.sha256((p/n).read_bytes()).hexdigest() for n in ('run_mask_only.py','launch_mask_only.py')}
def preflight(root):
    require(not (root/'FAIL_PREFLIGHT').exists(),'fixture preflight failed')
    path=root/OUT/'preflight.json'
    n=read_json(path).get('runs',0) if path.exists() else 0
    r={'state':'passed','runs':n+1};write_json(path,r);return r
def run(root,launch_id):
    data={'state':'waiting_cpu','launch_id':launch_id,'pid':os.getpid(),
          'cuda':os.environ.get('CUDA_VISIBLE_DEVICES'),'threads':os.environ.get('OMP_NUM_THREADS'),
          'nice':os.getpriority(os.PRIO_PROCESS,0)}
    write_json(root/OUT/'status.json',data)
    end=time.monotonic()+5
    while not (root/'RELEASE_FIXTURE').exists() and time.monotonic()<end:
        time.sleep(.03)
    data['state']='completed';write_json(root/OUT/'status.json',data)
'''


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        self.package=self.root/'selector_controls_cpu_v2'
        self.package.mkdir()
        self.out=self.root/'exp_SELECTORS_CPU_v2'
        shutil.copy2(Path(__file__).resolve().parents[1]/'launch_mask_only.py',self.package/'launch_mask_only.py')
        (self.package/'run_mask_only.py').write_text(FAKE_RUNNER)

    def tearDown(self):
        (self.root/'RELEASE_FIXTURE').touch()
        deadline=time.monotonic()+6
        while time.monotonic()<deadline:
            p=self.out/'status.json'
            if not p.exists() or json.loads(p.read_text()).get('state')=='completed':
                break
            time.sleep(.03)
        self.temp.cleanup()

    def start(self):
        return subprocess.run([sys.executable,'-B',str(self.package/'launch_mask_only.py'),
            '--suite-root',str(self.root)],capture_output=True,text=True,timeout=10)

    def test_detached_inherited_lock_duplicate_block_and_cpu_settings(self):
        a=self.start()
        self.assertEqual(a.returncode,0,a.stdout+a.stderr)
        self.assertEqual(len(a.stdout.strip().splitlines()),2)
        self.assertIn('[SELECTORS STARTED]',a.stdout)
        state=json.loads((self.out/'status.json').read_text())
        self.assertEqual(state['state'],'waiting_cpu')
        self.assertEqual(state['cuda'],'')
        self.assertEqual(state['threads'],'1')
        self.assertGreaterEqual(state['nice'],10)
        plan=json.loads((self.out/'launch_plan.json').read_text())
        self.assertEqual(plan['pid'],state['pid'])
        b=self.start()
        self.assertEqual(b.returncode,0,b.stdout+b.stderr)
        self.assertIn('[ALREADY RUNNING]',b.stdout)
        self.assertEqual(len(b.stdout.strip().splitlines()),2)
        self.assertEqual(json.loads((self.out/'preflight.json').read_text())['runs'],1)
        self.assertEqual(json.loads((self.out/'launch_plan.json').read_text())['pid'],state['pid'])

    def test_preflight_failure_starts_no_child(self):
        (self.root/'FAIL_PREFLIGHT').touch()
        a=self.start()
        self.assertNotEqual(a.returncode,0)
        self.assertIn('fixture preflight failed',a.stdout)
        self.assertFalse((self.out/'launch_plan.json').exists())
        self.assertFalse((self.out/'status.json').exists())


if __name__=='__main__': unittest.main()
