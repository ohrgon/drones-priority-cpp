"""Independent Linux process/lock integration checks for supervisor-only repair.

Every process, plan, lock and receipt in this file is a disposable local fixture.
No training engine, torch, CUDA, NVIDIA command, or real experiment is used.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch


PACKAGE = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("independent_b124_handoff", PACKAGE / "b124_handoff.py")
H = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(H)
LAUNCHER_SPEC = importlib.util.spec_from_file_location("independent_b124_launcher", PACKAGE / "run_b124_gpu23.py")
L = importlib.util.module_from_spec(LAUNCHER_SPEC)
assert LAUNCHER_SPEC.loader is not None
LAUNCHER_SPEC.loader.exec_module(L)

FIXTURE = r'''
import argparse, fcntl, json, os, pathlib, subprocess, sys, time
p = argparse.ArgumentParser()
p.add_argument('--supervise', action='store_true')
p.add_argument('--worker')
p.add_argument('--job')
p.add_argument('--plan', required=True)
a = p.parse_args()
plan = json.loads(pathlib.Path(a.plan).read_text())
out = pathlib.Path(plan['request']['output_root'])
if a.supervise:
    lock = (out / '.run.lock').open('a+')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    if plan.get('fixture_spawn_worker') and pathlib.Path(__file__).parent.name == 'b124_same_schedule_v1':
        child = subprocess.Popen([sys.executable, __file__, '--worker', 'train',
            '--job', plan['fixture_spawn_worker'], '--plan', a.plan],
            start_new_session=True, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        (out / 'fixture_detached_pid').write_text(str(child.pid))
    (out / 'fixture_supervisor_ready').write_text(str(os.getpid()))
    while True:
        time.sleep(.01)
else:
    job = next(j for j in plan['jobs'] if j['job_id'] == a.job)
    folder = pathlib.Path(job['job_dir'])
    while (folder / 'fixture_delay_lock').exists():
        time.sleep(.01)
    lock = (folder / ('.' + a.worker + '.lock')).open('a+')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    (folder / ('fixture_' + a.worker + '_ready')).write_text(str(os.getpid()))
    while True:
        if (folder / 'fixture_early_receipt').exists() or (folder / 'fixture_finish').exists():
            receipt = dict(completed=True, job_id=a.job, phase=a.worker)
            (folder / (a.worker + '_fixture_receipt.json')).write_text(json.dumps(receipt))
        if (folder / 'fixture_finish').exists():
            sys.exit(0)
        if (folder / 'fixture_crash').exists():
            sys.exit(23)
        time.sleep(.01)
'''


def eventually(predicate, timeout=5):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        result = predicate()
        if result:
            return result
        time.sleep(.01)
    raise AssertionError("Fixture did not reach the expected state before timeout")


@unittest.skipUnless(sys.platform.startswith("linux") and hasattr(os, "pidfd_open")
                     and hasattr(signal, "pidfd_send_signal"), "Linux pidfds required")
class HandoffIntegration(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="b124_handoff_fixture_")
        self.root = Path(self.temp.name)
        self.out = self.root / "original_output"
        self.out.mkdir()
        self.script = self.root / "b124_same_schedule_v1" / "run_b124_gpu23.py"
        self.script.parent.mkdir()
        self.script.write_text(FIXTURE)
        self.new_script = self.root / "b124_same_schedule_v2" / "run_b124_gpu23.py"
        self.new_script.parent.mkdir()
        self.new_script.write_text(FIXTURE)
        self.jobs = []
        for b in (1, 2, 4):
            for seed, gpu in ((8, 2), (77, 3)):
                jid = f"B{b}_seed{seed}"
                folder = self.out / jid
                folder.mkdir()
                self.jobs.append(dict(job_id=jid, B=b, seed=seed, physical_gpu=gpu,
                    gpu_uuid=f"GPU-fixture-{gpu}", job_dir=str(folder)))
        self.plan = dict(request=dict(output_root=str(self.out), suite_root=str(self.root)),
                         jobs=self.jobs)
        self.plan_path = self.out / "plan.json"
        self.save_plan()
        self.children = []
        self.detached = []

    def tearDown(self):
        # Only PIDs created by this test, rechecked through their captured identity.
        for identity in self.detached:
            current = H.process_identity(identity['pid'])
            if current and current['start_ticks'] == identity['start_ticks'] and current['state'] != 'Z':
                fd = os.pidfd_open(identity['pid'])
                try:
                    signal.pidfd_send_signal(fd, signal.SIGTERM, None, 0)
                finally:
                    os.close(fd)
        for child in self.children:
            if child.poll() is None:
                child.terminate()
            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=3)
        self.temp.cleanup()

    def save_plan(self):
        self.plan_path.write_text(json.dumps(self.plan))

    def job(self, jid="B1_seed8"):
        return next(j for j in self.jobs if j['job_id'] == jid)

    def spawn(self, *tail, script=None):
        child = subprocess.Popen([sys.executable, str(script or self.script), *tail,
            '--plan', str(self.plan_path)], start_new_session=True,
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.children.append(child)
        return child

    def worker(self, jid="B1_seed8", phase="train", script=None):
        child = self.spawn('--worker', phase, '--job', jid, script=script)
        marker = Path(self.job(jid)['job_dir']) / ('fixture_' + phase + '_ready')
        eventually(marker.exists)
        return child

    def supervisor(self, detached_worker=False):
        if detached_worker:
            self.plan['fixture_spawn_worker'] = "B1_seed8"
            self.save_plan()
        child = self.spawn('--supervise')
        eventually((self.out / 'fixture_supervisor_ready').exists)
        if detached_worker:
            marker = Path(self.job()['job_dir']) / 'fixture_train_ready'
            eventually(marker.exists)
            identity = H.process_identity(int((self.out / 'fixture_detached_pid').read_text()))
            self.detached.append(identity)
        return child

    @staticmethod
    def receipt(job, phase):
        path = Path(job['job_dir']) / (phase + '_fixture_receipt.json')
        if not path.is_file():
            return False
        return json.loads(path.read_text()) == dict(completed=True, job_id=job['job_id'], phase=phase)

    def adopt(self, timeout=.5):
        return H.adopt_workers(self.plan, [self.script, self.new_script], self.receipt, timeout=timeout)

    def test_supervisor_only_stop_preserves_detached_worker_and_unrelated_process(self):
        supervisor = self.supervisor(detached_worker=True)
        sentinel = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
        self.children.append(sentinel)
        worker_identity = self.detached[0]
        before = self.plan_path.read_bytes()
        report = H.stop_exact_supervisor(H.process_identity(supervisor.pid), self.script, self.plan_path, timeout=3)
        supervisor.wait(timeout=3)
        self.assertEqual(report['workers_signalled'], 0)
        self.assertIsNone(sentinel.poll())
        self.assertEqual(H.process_identity(worker_identity['pid'])['start_ticks'], worker_identity['start_ticks'])
        self.assertEqual(H.lock_owner_pids(Path(self.job()['job_dir']) / '.train.lock'), {worker_identity['pid']})
        adopted = self.adopt()
        self.assertEqual(len(adopted), 1)
        handle = next(iter(adopted))
        self.assertEqual(handle.pid, worker_identity['pid'])
        self.assertIsNone(handle.poll())
        self.assertEqual(self.plan_path.read_bytes(), before)

    def test_full_launch_handoff_preserves_inputs_worker_and_repeat_launch_is_idempotent(self):
        old = self.supervisor(detached_worker=True)
        original_worker = self.detached[0]
        (self.new_script.parent / 'PACKAGE_SHA256.json').write_text('{"fixture":true}\n')
        frozen_definition = Path(self.job()['job_dir']) / 'job_definition.json'
        frozen_definition.write_text('{"fixture":"unchanged job"}\n')
        frozen_source = Path(self.job()['job_dir']) / 'source_snapshot' / 'trainer.py'
        frozen_source.parent.mkdir()
        frozen_source.write_text('# immutable scientific source fixture\n')
        frozen = {p: p.read_bytes() for p in
                  (self.script, self.plan_path, frozen_definition, frozen_source)}
        real_popen = subprocess.Popen
        started_commands = []

        def track_popen(command, *args, **kwargs):
            started_commands.append(list(command))
            child = real_popen(command, *args, **kwargs)
            self.children.append(child)
            return child

        with patch.object(L, 'PACKAGE', self.new_script.parent), \
             patch.object(L, 'DEFAULT_OUT', self.out.name), \
             patch.object(L, 'verify_package'), \
             patch.object(L, 'prepare', return_value=self.plan), \
             patch.object(L, 'valid_own_receipt', side_effect=self.receipt), \
             patch.dict(sys.modules, {'b124_handoff': H}), \
             patch.object(L.subprocess, 'Popen', side_effect=track_popen), \
             patch.object(H, 'stop_exact_supervisor', wraps=H.stop_exact_supervisor) as stop:
            L.launch(self.root, upgrade_v1=True)
            old.wait(timeout=3)
            record = json.loads((self.out / 'launch_v2.json').read_text())
            eventually(lambda: H.lock_owner_pids(self.out / '.run.lock') == {record['pid']})
            self.assertEqual(len(started_commands), 1)
            self.assertEqual(started_commands[0][1:3], [str(self.new_script), '--supervise'])
            self.assertEqual(stop.call_count, 1)
            adopted = self.adopt()
            self.assertEqual({h.pid for h in adopted}, {original_worker['pid']})
            self.assertIsNone(next(iter(adopted)).poll())
            L.launch(self.root, upgrade_v1=True)
            self.assertEqual(stop.call_count, 1)
            self.assertEqual(len(started_commands), 1)
        for path, content in frozen.items():
            self.assertEqual(path.read_bytes(), content)
        handoff = json.loads((self.out / 'manager_handoff_v2.json').read_text())
        self.assertEqual(handoff['workers_signalled'], 0)
        self.assertFalse(handoff['original_plan_modified'])

    def test_changed_pid_start_identity_never_signals_supervisor(self):
        supervisor = self.supervisor()
        identity = H.process_identity(supervisor.pid)
        identity['start_ticks'] += 1
        with self.assertRaises(RuntimeError):
            H.stop_exact_supervisor(identity, self.script, self.plan_path, timeout=.1)
        self.assertIsNone(supervisor.poll())

    def test_allowed_script_as_other_program_argument_is_not_signal_authorization(self):
        # The script string is an argument to -c, not the Python program being run.
        decoy = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)',
            str(self.script), '--supervise', '--plan', str(self.plan_path)],
            start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.children.append(decoy)
        identity = eventually(lambda: H.process_identity(decoy.pid))
        with self.assertRaises(RuntimeError):
            H.stop_exact_supervisor(identity, self.script, self.plan_path, timeout=.1)
        self.assertIsNone(decoy.poll())

    def test_early_receipt_does_not_finish_live_adopted_worker(self):
        child = self.worker()
        handle = next(iter(self.adopt()))
        folder = Path(self.job()['job_dir'])
        (folder / 'fixture_early_receipt').touch()
        eventually(lambda: self.receipt(self.job(), 'train'))
        self.assertIsNone(handle.poll())
        self.assertIsNone(child.poll())
        (folder / 'fixture_finish').touch()
        child.wait(timeout=3)
        self.assertEqual(handle.poll(), 0)

    def test_dead_worker_without_receipt_is_failure(self):
        child = self.worker()
        handle = next(iter(self.adopt()))
        (Path(self.job()['job_dir']) / 'fixture_crash').touch()
        self.assertEqual(child.wait(timeout=3), 23)
        self.assertEqual(handle.poll(), 1)

    def test_phase_lock_inspection_is_read_only(self):
        child = self.worker()
        path = Path(self.job()['job_dir']) / '.train.lock'
        before = (path.read_bytes(), path.stat().st_mtime_ns, path.stat().st_ino)
        for _ in range(10):
            self.assertEqual(H.lock_owner_pids(path), {child.pid})
        self.assertEqual((path.read_bytes(), path.stat().st_mtime_ns, path.stat().st_ino), before)
        self.assertIsNone(child.poll())

    def test_worker_visible_before_lock_acquisition_is_reconciled(self):
        folder = Path(self.job()['job_dir'])
        delay = folder / 'fixture_delay_lock'
        delay.touch()
        child = self.spawn('--worker', 'train', '--job', 'B1_seed8')
        eventually(lambda: H.process_identity(child.pid))
        timer = threading.Timer(.2, delay.unlink)
        timer.start()
        try:
            adopted = self.adopt(timeout=2)
        finally:
            timer.join(timeout=2)
        self.assertEqual({h.pid for h in adopted}, {child.pid})
        self.assertEqual(H.lock_owner_pids(folder / '.train.lock'), {child.pid})
        self.assertIsNone(child.poll())

    def test_unrecognized_phase_lock_owner_blocks_without_signaling_it(self):
        path = Path(self.job()['job_dir']) / '.train.lock'
        child = subprocess.Popen([sys.executable, '-c',
            "import fcntl,sys,time; f=open(sys.argv[1],'a+'); "
            "fcntl.flock(f.fileno(), fcntl.LOCK_EX); time.sleep(60)", str(path)],
            start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.children.append(child)
        eventually(lambda: H.lock_owner_pids(path) == {child.pid})
        with self.assertRaises(RuntimeError):
            self.adopt(timeout=.15)
        self.assertIsNone(child.poll())

    def test_two_live_training_jobs_on_one_gpu_are_rejected_without_stopping_them(self):
        a, b = self.worker('B1_seed8'), self.worker('B2_seed8')
        with self.assertRaises(RuntimeError):
            self.adopt()
        self.assertIsNone(a.poll())
        self.assertIsNone(b.poll())

    def test_two_live_cpu_evaluators_are_rejected(self):
        a, b = self.worker('B1_seed8', 'test'), self.worker('B1_seed77', 'test')
        with self.assertRaises(RuntimeError):
            self.adopt()
        self.assertIsNone(a.poll())
        self.assertIsNone(b.poll())

    def test_original_and_new_workers_can_be_adopted_together(self):
        old = self.worker('B1_seed8')
        new = self.worker('B1_seed77', script=self.new_script)
        adopted = self.adopt()
        self.assertEqual({h.pid for h in adopted}, {old.pid, new.pid})
        self.assertEqual({phase for _, phase in adopted.values()}, {'train'})

    def test_unrecognized_same_plan_launcher_blocks_adoption(self):
        other = self.root / 'unexpected' / 'run_b124_gpu23.py'
        other.parent.mkdir()
        other.write_text(FIXTURE)
        child = self.worker(script=other)
        with self.assertRaises(RuntimeError):
            self.adopt(timeout=.1)
        self.assertIsNone(child.poll())

    def test_stale_started_marker_without_worker_or_receipt_cannot_restart_silently(self):
        folder = Path(self.job()['job_dir'])
        (folder / 'train_process.json').write_text(json.dumps(dict(pid=99999999)))
        failures = H.orphaned_phase_failures(self.plan, {}, self.receipt)
        self.assertEqual([(f['job_id'], f['phase']) for f in failures], [('B1_seed8', 'train')])

    def test_completed_receipt_resolves_stale_started_marker(self):
        folder = Path(self.job()['job_dir'])
        (folder / 'train_process.json').write_text(json.dumps(dict(pid=99999999)))
        (folder / 'train_fixture_receipt.json').write_text(json.dumps(
            dict(completed=True, job_id='B1_seed8', phase='train')))
        self.assertEqual(H.orphaned_phase_failures(self.plan, {}, self.receipt), [])

    def test_observed_dead_attempt_without_any_marker_is_retained_with_phase_scope(self):
        train = dict(pid=99999998, job_id='B1_seed8', phase='train')
        evaluation = dict(pid=99999999, job_id='B1_seed77', phase='test')
        (self.out / 'manager_handoff_v2.json').write_text(json.dumps(dict(
            observed_workers=[train, evaluation], adopted_workers=[train, evaluation])))
        self.assertEqual(list(Path(self.job('B1_seed8')['job_dir']).iterdir()), [])
        self.assertEqual(list(Path(self.job('B1_seed77')['job_dir']).iterdir()), [])
        with patch.object(L, 'valid_own_receipt', side_effect=self.receipt), \
             patch.dict(sys.modules, {'b124_handoff': H}):
            failures = L.existing_phase_failures(self.plan, {})
        self.assertEqual(len(failures), 2)
        self.assertEqual({(f['job_id'], f['phase'], L._failure_scope(f)) for f in failures},
                         {('B1_seed8', 'train', 'training'), ('B1_seed77', 'test', 'evaluation')})
        self.assertTrue(all(f['source'] == 'observed_handoff_attempt' for f in failures))

    def test_observed_live_or_receipted_attempt_is_not_an_orphan(self):
        child = self.worker('B1_seed8')
        active = self.adopt()
        completed = self.job('B1_seed77')
        (Path(completed['job_dir']) / 'test_fixture_receipt.json').write_text(json.dumps(
            dict(completed=True, job_id=completed['job_id'], phase='test')))
        (self.out / 'manager_handoff_v2.json').write_text(json.dumps(dict(
            observed_workers=[dict(pid=child.pid, job_id='B1_seed8', phase='train'),
                              dict(pid=99999999, job_id='B1_seed77', phase='test')],
            adopted_workers=[])))
        with patch.object(L, 'valid_own_receipt', side_effect=self.receipt), \
             patch.dict(sys.modules, {'b124_handoff': H}):
            self.assertEqual(L.existing_phase_failures(self.plan, active), [])
        self.assertIsNone(child.poll())


if __name__ == '__main__':
    unittest.main()
