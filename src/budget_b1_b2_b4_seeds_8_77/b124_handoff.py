"""Linux-only, identity-checked supervisor handoff. No worker is signalled.

The caller holds the experiment's launch lock. Phase locks are inspected through
/proc/locks, never acquired here: a probe must not race a worker's nonblocking lock.
"""
from __future__ import annotations

import fcntl
import os
from pathlib import Path
import select
import signal
import time


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def process_identity(pid):
    pid = int(pid)
    try:
        folder = Path('/proc') / str(pid)
        stat = (folder / 'stat').read_text()
        fields = stat[stat.rfind(')') + 2:].split()
        args = (folder / 'cmdline').read_bytes().decode(errors='replace').split('\0')
        return dict(pid=pid, start_ticks=int(fields[19]), state=fields[0],
                    args=[a for a in args if a], uid=folder.stat().st_uid)
    except (FileNotFoundError, ProcessLookupError):
        return None


def _one_value(args, flag):
    if args.count(flag) != 1:
        return None
    i = args.index(flag)
    return args[i + 1] if i + 1 < len(args) else None


def parse_owned_process(info, plan_path, allowed_scripts, jobs):
    if not info or info['state'] == 'Z' or info['uid'] != os.getuid():
        return None
    args = info['args']
    scripts = {str(Path(p).absolute()) for p in allowed_scripts}
    selected = [a for a in args if a in scripts]
    if len(args) < 2 or len(selected) != 1 or args[1] != selected[0] or _one_value(args, '--plan') != str(Path(plan_path).absolute()):
        return None
    script = selected[0]
    if args[2:] == ['--supervise', '--plan', str(Path(plan_path).absolute())]:
        return dict(role='supervise', script=script, **info)
    phase, job_id = _one_value(args, '--worker'), _one_value(args, '--job')
    if phase in ('check', 'train', 'test') and job_id in jobs and args[2:] == [
            '--worker', phase, '--job', job_id, '--plan', str(Path(plan_path).absolute())]:
        return dict(role='worker', phase=phase, job_id=job_id, script=script, **info)
    return None


def discover_owned(plan, allowed_scripts):
    out = Path(plan['request']['output_root'])
    plan_path = out / 'plan.json'
    jobs = {j['job_id']: j for j in plan['jobs']}
    result = []
    for folder in Path('/proc').iterdir():
        if not folder.name.isdigit() or int(folder.name) == os.getpid():
            continue
        try:
            info = process_identity(folder.name)
            if not info or info['state'] == 'Z' or info['uid'] != os.getuid():
                continue
            parsed = parse_owned_process(info, plan_path, allowed_scripts, jobs)
            if parsed:
                result.append(parsed)
            elif any(Path(a).name == 'run_b124_gpu23.py' for a in info['args']) and str(plan_path) in info['args']:
                raise RuntimeError('Unrecognized B manager/worker for this frozen plan; no handoff: PID ' + folder.name)
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    return result


def lock_owner_pids(path):
    """Read FLOCK ownership without taking a worker lock or touching its file."""
    path = Path(path)
    try:
        st = path.stat()
    except FileNotFoundError:
        return set()
    key = (os.major(st.st_dev), os.minor(st.st_dev), st.st_ino)
    result = set()
    for line in Path('/proc/locks').read_text().splitlines():
        fields = line.split()
        if len(fields) < 8 or fields[1] == '->' or fields[1] != 'FLOCK':
            continue
        pieces = fields[5].split(':')
        if len(pieces) != 3:
            continue
        try:
            current = (int(pieces[0], 16), int(pieces[1], 16), int(pieces[2]))
            if current == key:
                result.add(int(fields[4]))
        except ValueError:
            continue
    return result


def stop_exact_supervisor(identity, script, plan_path, timeout=10):
    """SIGTERM exactly one authenticated supervisor through a stable Linux pidfd."""
    need(hasattr(os, 'pidfd_open') and hasattr(signal, 'pidfd_send_signal'),
         'Linux pidfd support is required for a safe supervisor-only handoff; nothing was signalled.')
    pid = int(identity['pid'])
    current = process_identity(pid)
    if current is None or current['state'] == 'Z':
        return dict(pid=pid, state='already_exited', workers_signalled=0)
    need(current['start_ticks'] == identity['start_ticks'], 'Supervisor PID identity changed; nothing was signalled.')
    need(parse_owned_process(current, plan_path, [script], {}) is not None
         and '--supervise' in current['args'] and '--worker' not in current['args'],
         'Supervisor command does not match the exact original plan; nothing was signalled.')
    try:
        fd = os.pidfd_open(pid, 0)
    except ProcessLookupError:
        return dict(pid=pid, state='already_exited', workers_signalled=0)
    try:
        current = process_identity(pid)
        if current is None or current['state'] == 'Z':
            return dict(pid=pid, state='already_exited', workers_signalled=0)
        need(current['start_ticks'] == identity['start_ticks']
             and parse_owned_process(current, plan_path, [script], {}) is not None,
             'Supervisor identity changed after pidfd capture; nothing was signalled.')
        try:
            signal.pidfd_send_signal(fd, signal.SIGTERM, None, 0)
        except ProcessLookupError:
            return dict(pid=pid, state='already_exited', workers_signalled=0)
        ready, _, _ = select.select([fd], [], [], timeout)
        need(bool(ready), 'Original supervisor did not exit after SIGTERM; no forced kill and no replacement started.')
    finally:
        os.close(fd)
    return dict(pid=pid, start_ticks=identity['start_ticks'], state='supervisor_stopped',
                signal='SIGTERM_via_pidfd', workers_signalled=0)


def require_run_lock_released(out):
    """Called only after the original manager has exited, while launch lock is held."""
    path = Path(out) / '.run.lock'
    with path.open('a+') as f:
        try:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('An experiment manager still owns .run.lock; no replacement started.') from exc
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


class ExternalWorker:
    """Monitor a non-child worker; its frozen completion receipt determines success."""
    def __init__(self, identity, job, phase, receipt_checker):
        self.pid = int(identity['pid'])
        self.start_ticks = identity['start_ticks']
        self.job, self.phase = job, phase
        self.returncode = None
        self.receipt_checker = receipt_checker
        self.error = None
        self.adopted = True

    def poll(self):
        if self.returncode is not None:
            return self.returncode
        current = process_identity(self.pid)
        if current and current['start_ticks'] == self.start_ticks and current['state'] != 'Z':
            return None
        if lock_owner_pids(Path(self.job['job_dir']) / ('.' + self.phase + '.lock')):
            self.error = 'Original worker exited but its phase lock remains owned; investigate before resuming.'
            self.returncode = 1
            return self.returncode
        try:
            self.returncode = 0 if self.receipt_checker(self.job, self.phase) else 1
        except Exception as exc:
            self.error = str(exc)
            self.returncode = 1
        return self.returncode


def adopt_workers(plan, allowed_scripts, receipt_checker, timeout=3):
    """Discover by live process identity, reconcile startup locks, reject ambiguity."""
    jobs = {j['job_id']: j for j in plan['jobs']}
    deadline = time.monotonic() + timeout
    while True:
        records = [p for p in discover_owned(plan, allowed_scripts) if p['role'] == 'worker']
        pairs, train_gpus, test_count = set(), set(), 0
        pending = []
        for r in records:
            key = (r['job_id'], r['phase'])
            need(key not in pairs, 'Duplicate live B worker for ' + str(key))
            pairs.add(key)
            job = jobs[r['job_id']]
            if r['phase'] == 'train':
                need(job['physical_gpu'] not in train_gpus, 'Two live B training workers use the same physical GPU.')
                train_gpus.add(job['physical_gpu'])
            if r['phase'] == 'test':
                test_count += 1
                need(test_count <= 1, 'Multiple B CPU evaluators are active.')
            owners = lock_owner_pids(Path(job['job_dir']) / ('.' + r['phase'] + '.lock'))
            if owners != {r['pid']}:
                pending.append(key)
        # A lock held without an authenticated process is never permission to start a duplicate.
        for job in jobs.values():
            for phase in ('check', 'train', 'test'):
                owners = lock_owner_pids(Path(job['job_dir']) / ('.' + phase + '.lock'))
                expected = {r['pid'] for r in records if r['job_id'] == job['job_id'] and r['phase'] == phase}
                if owners - expected:
                    pending.append((job['job_id'], phase, 'unrecognized_lock_owner'))
            internal = lock_owner_pids(Path(job['job_dir']) / '.training.lock')
            expected_train = {r['pid'] for r in records if r['job_id'] == job['job_id'] and r['phase'] == 'train'}
            if internal - expected_train:
                pending.append((job['job_id'], 'train', 'unrecognized_native_training_lock'))
        if not pending:
            return {ExternalWorker(r, jobs[r['job_id']], r['phase'], receipt_checker):
                    (jobs[r['job_id']], r['phase']) for r in records}
        need(time.monotonic() < deadline,
             'Worker/lock identity is still ambiguous; no new work started: ' + str(pending))
        time.sleep(0.1)


def orphaned_phase_failures(plan, active, receipt_checker):
    """Keep a dead previous attempt from being silently restarted as a fresh job."""
    running = {(j['job_id'], phase) for j, phase in active.values()}
    failures = []
    for job in plan['jobs']:
        folder = Path(job['job_dir'])
        for phase in ('check', 'train', 'test'):
            if (job['job_id'], phase) in running:
                continue
            markers = [folder / (phase + '_process.json'), folder / (phase + '_error.json')]
            if phase == 'train':
                markers.extend([folder / 'training_plan.json', folder / 'stages'])
            if phase == 'test':
                markers.append(folder / 'evaluation' / 'test')
            if not any(p.exists() for p in markers):
                continue
            try:
                if receipt_checker(job, phase):
                    continue
                reason = 'Previous attempt is no longer running and has no valid completion receipt.'
            except Exception as exc:
                reason = 'Previous completion receipt could not be verified: ' + str(exc)
            failures.append(dict(job_id=job['job_id'], phase=phase, source='handoff_orphan_check', error=reason))
    return failures
