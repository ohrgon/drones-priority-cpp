#!/usr/bin/env python3
"""Detached, single-process Validation -> Test queue for the frozen v3 package.

Only this package's output directory is written. No existing process is signalled.
Resource waiting and route/cache validation belong to run_validation.run().
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import secrets
import stat
import subprocess
import sys
import time
import traceback

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['PYTHONUNBUFFERED'] = '1'
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
sys.dont_write_bytecode = True

import run_local_search as R

PHASES = ('pilot', 'search-validation', 'search-test')
PACKAGE = Path(__file__).resolve().parent


def now():
    return datetime.now(timezone.utc).isoformat()


def open_lock(path):
    """Open our regular lock file without following a final-component symlink."""
    flags = os.O_CREAT | os.O_RDWR | getattr(os, 'O_NOFOLLOW', 0)
    fd = os.open(str(path), flags, 0o600)
    try:
        R.B.require(stat.S_ISREG(os.fstat(fd).st_mode), 'Queue lock is not a regular file.')
        return os.fdopen(fd, 'r+')
    except BaseException:
        os.close(fd)
        raise


def save_status(out, status, **updates):
    status.update(updates, updated_at=now())
    R.B.write(out/'auto_status.json', status)


def upload_safely(out):
    try:
        R.make_upload(out)
    except Exception as exc:
        print('[UPLOAD SKIPPED]', type(exc).__name__, str(exc), flush=True)


def phase_args(root, phase, seed_budget_sec, cpu_poll_seconds):
    return argparse.Namespace(suite_root=str(root), phase=phase,
        seed_budget_sec=seed_budget_sec, wait_cpu=True, cpu_poll_seconds=cpu_poll_seconds)


def supervise(root, queue_fd, launch_id):
    """The inherited locked FD prevents another queue during both phases."""
    root = Path(root).resolve()
    out = root/R.OUT
    R.B.require(out.is_dir() and not out.is_symlink(), 'Invalid queue output directory.')
    expected_lock = out/'.auto_queue.lock'
    fd_stat = os.fstat(queue_fd)
    path_stat = os.stat(expected_lock, follow_symlinks=False)
    R.B.require(stat.S_ISREG(fd_stat.st_mode) and
                (fd_stat.st_dev, fd_stat.st_ino) == (path_stat.st_dev, path_stat.st_ino),
                'Inherited queue FD does not belong to this output.')
    # Acquiring again on the inherited open file description is harmless. A
    # manually supplied, differently opened FD cannot bypass an existing owner.
    fcntl.flock(queue_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with os.fdopen(queue_fd, 'r+') as queue_lock:
        plan = R.B.read(out/'auto_launch_plan.json')
        R.B.require(plan['launch_id'] == launch_id and plan['suite_root'] == str(root) and
                    plan['version'] == R.VERSION and tuple(plan['phases']) == PHASES,
                    'Auto queue launch identity changed.')
        status = dict(version=R.VERSION, launch_id=launch_id, queue_pid=os.getpid(),
            suite_root=str(root), phases=list(PHASES), completed_phases=[], phase=None,
            state='starting', started_at=now(), console=plan['console'],
            exclusive_cpu_reservation=False)
        save_status(out, status)
        try:
            for phase in PHASES:
                R.B.require(R.package_identity() == plan['package_hashes'],
                            'Package changed before automatic phase: '+phase)
                save_status(out, status, state='running', phase=phase)
                print('[AUTO PHASE START]', phase, flush=True)
                R.run(phase_args(root, phase, plan['seed_budget_sec'], plan['cpu_poll_seconds']))
                R.B.require(R.package_identity() == plan['package_hashes'],
                            'Package changed after automatic phase: '+phase)
                status['completed_phases'].append(phase)
                save_status(out, status, state='phase_completed', phase=phase)
                upload_safely(out)
                print('[AUTO PHASE DONE]', phase, flush=True)
            save_status(out, status, state='completed', phase=None, finished_at=now())
            upload_safely(out)
            print('[AUTO DONE] Pilot, Validation180 and diagnostic Test1220 local-search phases completed.', flush=True)
        except BaseException as exc:
            try:
                save_status(out, status, state='stopped', error=str(exc),
                            error_type=type(exc).__name__, finished_at=now())
            except Exception as report_error:
                print('[REPORT SKIPPED]', type(report_error).__name__, str(report_error), flush=True)
            upload_safely(out)
            raise
        # Closing our inherited FD releases the queue lock. No PID is killed,
        # no lock file is deleted, and no separate phase worker is left behind.


def launch(args):
    root = Path(args.suite_root).resolve()
    out = root/R.OUT
    R.B.require(root.is_dir() and not out.is_symlink(), 'Invalid suite/output directory.')
    package_hashes = R.package_identity()
    out.mkdir(exist_ok=True)
    with open_lock(out/'.auto_launch.lock') as launch_lock:
        fcntl.flock(launch_lock.fileno(), fcntl.LOCK_EX)
        with open_lock(out/'.auto_queue.lock') as queue_lock:
            try:
                fcntl.flock(queue_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                record = {}
                try:
                    record = R.B.read(out/'auto_launch.json')
                except (OSError, ValueError, TypeError):
                    pass
                print('[ALREADY RUNNING] Existing baseline queue lock is held; no new phase started.', flush=True)
                if record.get('pid'):
                    print('Queue PID:', record['pid'], flush=True)
                if record.get('console'):
                    print('Console:', record['console'], flush=True)
                return dict(state='already_running', **{k:record[k] for k in ('pid','console') if k in record})

            # Fast, read-only Validation preflight runs visibly before detaching.
            # Its existing .run.lock also prevents overlap with a manual phase.
            R.run(phase_args(root, 'check', args.seed_budget_sec, args.cpu_poll_seconds))
            R.B.require(R.package_identity() == package_hashes, 'Package changed during preflight.')
            launch_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+str(os.getpid())+'_'+secrets.token_hex(4)
            console = out/('console_auto_'+launch_id+'.log')
            plan = dict(version=R.VERSION, launch_id=launch_id, suite_root=str(root),
                phases=list(PHASES), seed_budget_sec=args.seed_budget_sec,
                cpu_poll_seconds=args.cpu_poll_seconds, package_hashes=package_hashes,
                console=str(console), prepared_at=now(), preflight='passed',
                cpu_threads=1, gpu_use='none', exclusive_cpu_reservation=False)
            R.B.write(out/'auto_launch_plan.json', plan)
            command = [sys.executable, str(PACKAGE/'launch_local_search.py'), '--supervise',
                       '--suite-root', str(root), '--queue-fd', str(queue_lock.fileno()),
                       '--launch-id', launch_id]
            env = os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1')
            child = None
            try:
                with console.open('xb', buffering=0) as log:
                    child = subprocess.Popen(command, cwd=str(PACKAGE), env=env,
                        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                        start_new_session=True, close_fds=True, pass_fds=(queue_lock.fileno(),))
                record = dict(version=R.VERSION, launch_id=launch_id, pid=child.pid,
                    console=str(console), launched_at=now(), phases=list(PHASES),
                    output_root=str(out), package_hashes=package_hashes)
                R.B.write(out/'auto_launch.json', record)
            except BaseException as exc:
                # Never signal a child that may already be running if only its
                # metadata write failed. The inherited lock still prevents duplicates.
                print('[AUTO LAUNCH ERROR]', type(exc).__name__, str(exc), flush=True)
                if child is not None:
                    print('[AUTO PROCESS PRESERVED] PID:', child.pid, 'Console:', console, flush=True)
                raise
            # Wait briefly for an identity-bound status record, not for CPU work.
            # Waiting here does not release the inherited queue lock.
            for _ in range(40):
                try:
                    current = R.B.read(out/'auto_status.json')
                except (OSError, ValueError, TypeError):
                    current = {}
                if current.get('launch_id') == launch_id and current.get('queue_pid') == child.pid:
                    R.B.require(current.get('state') != 'stopped',
                                'Automatic queue stopped during startup; inspect '+str(console))
                    break
                code = child.poll()
                R.B.require(code is None or code == 0,
                            'Automatic queue failed during startup; inspect '+str(console))
                if code == 0:
                    break
                time.sleep(.05)
            print('[AUTO STARTED] J local-search queue PID:', child.pid, flush=True)
            print('CPU only; existing controls, beta, and B experiments are unchanged.', flush=True)
            print('Sequence: pilot5 -> search-validation180 -> search-test1220; wait for selectors and active B CPU workers.', flush=True)
            print('Console:', console, flush=True)
            print('Status:', out/'auto_status.json', flush=True)
            print('Next upload:', out/'NEXT_UPLOAD.zip', flush=True)
            # Do not explicitly LOCK_UN: parent and child share the open file
            # description. Parent close is safe; an unlock would release both.
            return dict(state='started', **record)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite-root', default=str(PACKAGE.parent))
    parser.add_argument('--seed-budget-sec', type=float, default=900.)
    parser.add_argument('--cpu-poll-seconds', type=float, default=30.)
    parser.add_argument('--supervise', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--queue-fd', type=int, help=argparse.SUPPRESS)
    parser.add_argument('--launch-id', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    R.B.require(math.isfinite(args.seed_budget_sec) and args.seed_budget_sec > 0,
                'Positive finite seed budget required.')
    R.B.require(math.isfinite(args.cpu_poll_seconds) and 0 < args.cpu_poll_seconds <= 60,
                'CPU polling interval must be in (0, 60] seconds.')
    if args.supervise:
        R.B.require(args.queue_fd is not None and args.launch_id, 'Missing inherited queue identity.')
        supervise(args.suite_root, args.queue_fd, args.launch_id)
    else:
        R.B.require(args.queue_fd is None and args.launch_id is None, 'Internal queue arguments require supervisor mode.')
        launch(args)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print('[STOP]', type(exc).__name__+':', str(exc), flush=True)
        traceback.print_exc()
        sys.exit(1)
