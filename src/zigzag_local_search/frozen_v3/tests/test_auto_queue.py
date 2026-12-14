"""Actual subprocess/flock tests using a tiny, explicitly fake routing module.

These tests do not run server maps or touch existing experiments. They validate
the production run_auto.py unchanged in an isolated temporary package.
"""
from __future__ import annotations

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

PACKAGE = Path(__file__).resolve().parents[1]

FAKE_RUNNER = r'''
import fcntl, json, os, time
from pathlib import Path
from datetime import datetime, timezone
VERSION='test_only_protocol'
OUT='fixture_output'
PACKAGE=Path(__file__).resolve().parent
def require(ok,message):
    if not ok:raise RuntimeError(message)
def read(path):return json.loads(Path(path).read_text())
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.writing.'+str(os.getpid()))
    tmp.write_text(json.dumps(value));os.replace(tmp,path)
class B:
    require=staticmethod(require)
    read=staticmethod(read)
    write=staticmethod(write)
def package_identity():
    return {'stub_protocol':'changed' if (PACKAGE/'mutated').exists() else 'original'}
def event(root,args,**extra):
    with (root/'events.jsonl').open('a') as f:
        f.write(json.dumps(dict(phase=args.phase,pid=os.getpid(),sid=os.getsid(0),
            pgid=os.getpgid(0),ppid=os.getppid(),gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
            wait_cpu=args.wait_cpu,poll=args.cpu_poll_seconds,**extra))+'\n')
def run(args):
    root=Path(args.suite_root);out=root/OUT;out.mkdir(exist_ok=True)
    with (out/'.run.lock').open('a+') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        event(root,args)
        scenario=os.environ.get('AUTO_QUEUE_TEST_SCENARIO','normal')
        if args.phase=='check':
            if scenario=='fail_preflight':raise RuntimeError('fixture preflight failed')
            return
        assert args.wait_cpu is True
        if args.phase=='sweep-validation':
            end=time.monotonic()+10
            while (root/'hold_validation').exists() and time.monotonic()<end:time.sleep(.01)
            if (root/'hold_validation').exists():raise RuntimeError('fixture hold timed out')
            if scenario=='fail_validation':raise RuntimeError('fixture validation failed')
            if scenario=='change_after_validation':(PACKAGE/'mutated').write_text('changed')
        if args.phase=='sweep-test':
            assert (out/'sweep-validation.complete').is_file()
            if scenario=='fail_test_once' and not (root/'failed_test_once').exists():
                (root/'failed_test_once').write_text('done')
                raise RuntimeError('fixture test failed once')
        receipt=out/(args.phase+'.complete')
        if receipt.is_file():
            with (root/'cache_reused.txt').open('a') as f:f.write(args.phase+'\n')
        else:
            with (root/'new_routes.txt').open('a') as f:f.write(args.phase+'\n')
            receipt.write_text('complete')
def make_upload(out):
    with (Path(out)/'upload_calls.txt').open('a') as f:f.write('upload\n')
'''


class AutoQueueTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.package = self.root/'package'
        self.package.mkdir()
        shutil.copyfile(PACKAGE/'run_auto.py', self.package/'run_auto.py')
        (self.package/'run_validation.py').write_text(FAKE_RUNNER)
        self.out = self.root/'fixture_output'

    def tearDown(self):
        # Releasing only our test marker lets our detached fixture finish.
        (self.root/'hold_validation').unlink(missing_ok=True)
        status = self.out/'auto_status.json'
        deadline = time.monotonic()+3
        while time.monotonic()<deadline:
            if not status.is_file():break
            try:
                if json.loads(status.read_text()).get('state') in ('completed','stopped'):break
            except (OSError,ValueError):pass
            time.sleep(.01)
        self.temp.cleanup()

    def launch(self, scenario='normal'):
        env = os.environ.copy()
        env['AUTO_QUEUE_TEST_SCENARIO'] = scenario
        return subprocess.run([sys.executable,str(self.package/'run_auto.py'),
            '--suite-root',str(self.root)], env=env,capture_output=True,text=True,timeout=6)

    def wait_status(self, terminal=True):
        deadline = time.monotonic()+5
        last = None
        while time.monotonic()<deadline:
            try:
                last = json.loads((self.out/'auto_status.json').read_text())
                if not terminal or last['state'] in ('completed','stopped'):return last
            except (OSError,ValueError):pass
            time.sleep(.01)
        self.fail('No expected fixture status: '+repr(last))

    def events(self):
        return [json.loads(x) for x in (self.root/'events.jsonl').read_text().splitlines()]

    def assert_queue_released(self):
        with (self.out/'.auto_queue.lock').open('r+') as f:
            deadline=time.monotonic()+2
            while True:
                try:
                    fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
                    return
                except BlockingIOError:
                    if time.monotonic()>=deadline:raise
                    time.sleep(.01)

    def test_real_detached_process_holds_lock_and_runs_two_phases_once(self):
        (self.root/'hold_validation').write_text('hold')
        first = self.launch()
        self.assertEqual(first.returncode,0,first.stdout+first.stderr)
        self.assertIn('[AUTO STARTED]',first.stdout)
        running = self.wait_status(terminal=False)
        with (self.out/'.auto_queue.lock').open('r+') as lock:
            with self.assertRaises(BlockingIOError):
                fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        again = self.launch()
        self.assertEqual(again.returncode,0,again.stdout+again.stderr)
        self.assertIn('[ALREADY RUNNING]',again.stdout)
        before = self.events()
        self.assertEqual([r['phase'] for r in before],['check','sweep-validation'])
        child = before[-1]
        self.assertEqual(child['pid'],running['queue_pid'])
        self.assertEqual(child['pid'],child['sid'])
        self.assertEqual(child['pid'],child['pgid'])
        self.assertNotEqual(child['sid'],os.getsid(0))
        self.assertEqual(child['gpu'],'')
        self.assertTrue(child['wait_cpu'])
        self.assertEqual(child['poll'],30.)
        (self.root/'hold_validation').unlink()
        completed = self.wait_status()
        self.assertEqual(completed['state'],'completed')
        self.assertEqual(completed['completed_phases'],['sweep-validation','sweep-test'])
        calls = self.events()
        self.assertEqual([r['phase'] for r in calls],['check','sweep-validation','sweep-test'])
        self.assertEqual(calls[1]['pid'],calls[2]['pid'])
        self.assert_queue_released()

    def test_validation_error_is_retained_without_retry_or_test_start(self):
        self.launch('fail_validation')
        status = self.wait_status()
        self.assertEqual(status['state'],'stopped')
        self.assertEqual(status['phase'],'sweep-validation')
        self.assertEqual(status['completed_phases'],[])
        self.assertIn('fixture validation failed',status['error'])
        self.assertEqual([r['phase'] for r in self.events()],['check','sweep-validation'])
        time.sleep(.05)
        self.assertEqual(len(self.events()),2)
        self.assert_queue_released()

    def test_package_change_after_validation_blocks_test(self):
        self.launch('change_after_validation')
        status = self.wait_status()
        self.assertEqual(status['state'],'stopped')
        self.assertIn('Package changed after automatic phase',status['error'])
        self.assertEqual([r['phase'] for r in self.events()],['check','sweep-validation'])
        self.assertEqual(status['completed_phases'],[])
        self.assert_queue_released()

    def test_preflight_failure_does_not_create_detached_worker(self):
        result = self.launch('fail_preflight')
        self.assertNotEqual(result.returncode,0)
        self.assertIn('fixture preflight failed',result.stdout+result.stderr)
        self.assertFalse((self.out/'auto_launch.json').exists())
        self.assertFalse((self.out/'auto_status.json').exists())
        self.assertEqual([r['phase'] for r in self.events()],['check'])
        self.assert_queue_released()

    def test_existing_manual_run_lock_is_not_bypassed_or_signalled(self):
        self.out.mkdir()
        with (self.out/'.run.lock').open('a+') as manual:
            fcntl.flock(manual.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            result = self.launch()
            self.assertNotEqual(result.returncode,0)
            self.assertFalse((self.out/'auto_launch.json').exists())
            self.assertFalse((self.root/'events.jsonl').exists())
        self.assert_queue_released()

    def test_explicit_restart_reuses_validation_receipt_after_test_error(self):
        self.launch('fail_test_once')
        failed = self.wait_status()
        self.assertEqual(failed['state'],'stopped')
        self.assertEqual(failed['phase'],'sweep-test')
        self.assertEqual(failed['completed_phases'],['sweep-validation'])
        self.assertEqual([r['phase'] for r in self.events()],['check','sweep-validation','sweep-test'])
        self.assert_queue_released()
        restarted = self.launch('fail_test_once')
        self.assertEqual(restarted.returncode,0,restarted.stdout+restarted.stderr)
        finished = self.wait_status()
        self.assertEqual(finished['state'],'completed')
        self.assertEqual((self.root/'new_routes.txt').read_text().splitlines(),['sweep-validation','sweep-test'])
        self.assertEqual((self.root/'cache_reused.txt').read_text().splitlines(),['sweep-validation'])
        self.assert_queue_released()


if __name__ == '__main__':
    unittest.main()
