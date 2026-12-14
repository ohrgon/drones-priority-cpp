#!/usr/bin/env python3
"""Detached, duplicate-safe launcher for this package's CPU evaluation only."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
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
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
sys.dont_write_bytecode = True

import run_mask_only as R

PACKAGE = Path(__file__).resolve().parent


def now():
    return datetime.now(timezone.utc).isoformat()


def lower_priority():
    try:
        current = os.getpriority(os.PRIO_PROCESS, 0)
        if current < 10:
            os.nice(10-current)
    except (AttributeError, OSError):
        # CPU thread limits remain mandatory. A denied niceness change is
        # reported, but never triggers a privileged retry or process mutation.
        print('[PRIORITY NOTE] Could not set niceness; CPU thread limits remain 1.', flush=True)


def open_own_lock(path):
    fd = os.open(str(path), os.O_CREAT | os.O_RDWR | getattr(os,'O_NOFOLLOW',0), 0o600)
    try:
        R.require(stat.S_ISREG(os.fstat(fd).st_mode), 'Own lock is not a regular file.')
        return os.fdopen(fd,'r+')
    except BaseException:
        os.close(fd)
        raise


def _print_progress(out, heading, pid, console):
    print(f'{heading} PID: {pid}; CPU only, 1 thread; Console: {console}', flush=True)
    print('Inspect progress: cat '+str(out/'status.json'), flush=True)


def supervise(root, queue_fd, launch_id):
    root=Path(root).resolve(); out=root/R.OUT
    R.require(out.is_dir() and not out.is_symlink(), 'Invalid own output directory.')
    expected=out/'.queue.lock'
    descriptor=os.fstat(queue_fd)
    path=os.stat(expected,follow_symlinks=False)
    R.require(stat.S_ISREG(descriptor.st_mode) and
              (descriptor.st_dev,descriptor.st_ino)==(path.st_dev,path.st_ino),
              'Inherited queue descriptor does not belong to this output.')
    # Same inherited open file description already owns the lock. A different
    # descriptor supplied by a manual caller cannot bypass a running owner.
    fcntl.flock(queue_fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    with os.fdopen(queue_fd,'r+'):
        try:
            # The parent can know the child PID only after Popen. It atomically
            # commits that PID to its own launch plan immediately afterward.
            plan=None
            for _ in range(100):
                value=R.read_json(out/'launch_plan.json')
                R.require(value.get('launch_id')==launch_id and value.get('suite_root')==str(root)
                          and value.get('version')==R.VERSION,
                          'Own launch plan identity changed.')
                if value.get('pid') is not None:
                    R.require(value['pid']==os.getpid(), 'Own launch plan PID differs from this worker.')
                    plan=value
                    break
                time.sleep(.05)
            R.require(plan is not None, 'Parent did not commit the new evaluator PID; no evaluation started.')
            R.require(R.verify_package()==plan['package_hashes'], 'Package changed after launch preflight.')
            lower_priority()
            R.run(root,launch_id)
        except BaseException as exc:
            # Run owns its scientific state/STOP/upload handling. Preserve an
            # additional startup/launcher error without overwriting that state.
            try:
                R.write_json(out/'launcher_error.json',dict(state='stopped',launch_id=launch_id,
                    pid=os.getpid(),error_type=type(exc).__name__,error=str(exc),at=now()))
                try:
                    status=R.read_json(out/'status.json')
                except (OSError,ValueError,TypeError):
                    status={}
                if status.get('launch_id')!=launch_id or status.get('state')!='stopped':
                    R.write_json(out/'status.json',dict(version=R.VERSION,state='stopped',launch_id=launch_id,
                        pid=os.getpid(),error_type=type(exc).__name__,error=str(exc),updated_at=now()))
                if hasattr(R,'upload_safely'):
                    R.upload_safely(out)
            except Exception as report_error:
                print('[LAUNCHER REPORT SKIPPED]',type(report_error).__name__,str(report_error),flush=True)
            raise


def launch(root):
    root=Path(root).resolve(); out=root/R.OUT
    R.require(root.is_dir() and not out.is_symlink(), 'Invalid suite/output directory.')
    out.mkdir(exist_ok=True)
    with open_own_lock(out/'.launch.lock') as launch_lock:
        fcntl.flock(launch_lock.fileno(),fcntl.LOCK_EX)
        with open_own_lock(out/'.queue.lock') as queue_lock:
            try:
                fcntl.flock(queue_lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                try:
                    plan=R.read_json(out/'launch_plan.json')
                except (OSError,ValueError,TypeError):
                    plan={}
                _print_progress(out,'[ALREADY RUNNING]',plan.get('pid','unknown'),plan.get('console','see output directory'))
                return dict(state='already_running',pid=plan.get('pid'),console=plan.get('console'))

            hashes=R.verify_package()
            preflight=R.preflight(root)
            R.require(R.verify_package()==hashes,'Package changed during preflight.')
            launch_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+str(os.getpid())+'_'+secrets.token_hex(4)
            console=out/('console_'+launch_id+'.log')
            plan=dict(version=R.VERSION,launch_id=launch_id,package_hashes=hashes,
                      suite_root=str(root),output_root=str(out),console=str(console),pid=None,
                      prepared_at=now(),cpu_workers=1,cpu_threads=1,gpu_use='none',
                      exclusive_cpu_reservation=False,preflight='passed')
            R.write_json(out/'launch_plan.json',plan)
            command=[sys.executable,str(PACKAGE/'launch_mask_only.py'),'--supervise',
                     '--suite-root',str(root),'--queue-fd',str(queue_lock.fileno()),'--launch-id',launch_id]
            env=os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1')
            for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
                env[key]='1'
            child=None
            try:
                with console.open('xb',buffering=0) as log:
                    child=subprocess.Popen(command,cwd=str(PACKAGE),env=env,stdin=subprocess.DEVNULL,
                        stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True,
                        pass_fds=(queue_lock.fileno(),))
                plan.update(pid=child.pid,launched_at=now())
                R.write_json(out/'launch_plan.json',plan)
            except BaseException as exc:
                # Never kill a potentially running evaluator because only a
                # metadata write failed. Its inherited lock prevents duplicates.
                if child is not None:
                    print('[PROCESS PRESERVED]',child.pid,'Console:',console,flush=True)
                raise
            # Short startup observation only. The inherited FD remains locked
            # after this parent returns; no explicit LOCK_UN is issued here.
            for _ in range(40):
                code=child.poll()
                R.require(code is None or code==0,'New evaluator failed during startup; inspect '+str(console))
                try:
                    status=R.read_json(out/'status.json')
                except (OSError,ValueError,TypeError):
                    status={}
                if status.get('launch_id')==launch_id or code==0:
                    R.require(status.get('state') not in ('stopped','failed'),
                              'New evaluator stopped during startup; inspect '+str(console))
                    break
                time.sleep(.05)
            _print_progress(out,'[SELECTORS STARTED]',child.pid,console)
            return dict(state='started',pid=child.pid,console=str(console),launch_id=launch_id)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite-root',default=str(PACKAGE.parent))
    parser.add_argument('--supervise',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--queue-fd',type=int,help=argparse.SUPPRESS)
    parser.add_argument('--launch-id',help=argparse.SUPPRESS)
    args=parser.parse_args(argv)
    if args.supervise:
        R.require(args.queue_fd is not None and args.launch_id,'Missing inherited own queue identity.')
        supervise(args.suite_root,args.queue_fd,args.launch_id)
    else:
        R.require(args.queue_fd is None and args.launch_id is None,'Internal descriptor arguments require supervisor mode.')
        launch(args.suite_root)


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        print('[STOP]',type(exc).__name__+':',str(exc),flush=True)
        traceback.print_exc()
        sys.exit(1)
