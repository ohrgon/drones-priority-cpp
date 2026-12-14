"""Read-only dependency observations for the separate mask-only CPU evaluator.

No process is signalled. No existing experiment or lock file is created,
modified, removed, or held across a rollout. A ready observation is NOT an
atomic CPU reservation: the independent B manager can start a worker later.
Call immediately before each new map (or each rule rollout) and yield at the
next boundary if B evaluation starts meanwhile.
"""
from __future__ import annotations

import fcntl
import json
import math
import os
from pathlib import Path
import stat
import time

BASELINE_OUT = 'exp_BASELINE_SWEEPS_STRUCTURED_v3'
BETA_OUT = 'exp_BETA_CPU_40M_seed42_v1'
B_OUT = 'exp_B124_MATCHED_40M_seed8_77_gpu23_v1'
PHASE_COUNTS = {'sweep-validation': 180, 'sweep-test': 1220}


class DependencyError(RuntimeError):
    pass


def _gate(state, reason, **details):
    return dict(state=state, reason=reason, exclusive_cpu_reservation=False, **details)


def _read(path):
    path = Path(path)
    if path.is_symlink():
        raise DependencyError('Existing dependency metadata is a symlink: '+str(path))
    with path.open(encoding='utf-8-sig') as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise DependencyError('Dependency JSON is not an object: '+str(path))
    return value


def probe_existing_lock(path):
    """Briefly probe an existing file only; do not create or change its bytes."""
    path = Path(path)
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0)
    try:
        fd = os.open(str(path), flags)
    except FileNotFoundError:
        return dict(state='missing', path=str(path))
    except OSError as exc:
        return dict(state='error', path=str(path), error=type(exc).__name__+': '+str(exc))
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return dict(state='error', path=str(path), error='Not a regular file.')
        acquired = False
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            acquired = True
            return dict(state='released', path=str(path))
        except BlockingIOError:
            return dict(state='held', path=str(path))
        finally:
            if acquired:
                fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def process_snapshot(suite_root):
    """Observe exact baseline script paths or B worker plan bindings in /proc."""
    root = Path(suite_root).resolve()
    baseline_scripts = {str(root/'baseline_validation_v3'/name)
                        for name in ('run_auto.py', 'run_validation.py')}
    found = []
    for folder in Path('/proc').iterdir():
        if not folder.name.isdigit() or int(folder.name) == os.getpid():
            continue
        try:
            args = (folder/'cmdline').read_bytes().decode(errors='replace').split('\0')
            args = [a for a in args if a]
            if not args:
                continue
            scripts = [a for a in args if Path(a).name in
                       ('run_auto.py', 'run_validation.py', 'run_b124_gpu23.py')]
            if not scripts:
                continue
            cwd = None
            resolved = []
            for arg in scripts:
                if Path(arg).is_absolute():
                    resolved.append(str(Path(arg).resolve()))
                else:
                    cwd = cwd or (folder/'cwd').resolve()
                    resolved.append(str((cwd/arg).resolve()))
            if any(s in baseline_scripts for s in resolved):
                found.append(dict(kind='baseline', pid=int(folder.name), args=args))
            if (any(Path(a).name == 'run_b124_gpu23.py' for a in args)
                    and any(str(root/B_OUT) in a for a in args)
                    and '--worker' in args):
                index = args.index('--worker')
                phase = args[index+1] if index+1 < len(args) else ''
                if phase in ('test', 'check'):
                    found.append(dict(kind='b_cpu', phase=phase, pid=int(folder.name), args=args))
        except (FileNotFoundError, ProcessLookupError):
            continue
        except (OSError, ValueError):
            # Processes can disappear or belong to other users during /proc
            # observation. This is an observation, never a CPU reservation.
            continue
    return found


def inspect_mask_cpu_work(suite_root, *, dependency_inspector=None,
                          process_scanner=None, lock_probe=None):
    """Return ready/waiting/failed without writing existing experiment files."""
    root = Path(suite_root).resolve()
    if dependency_inspector is None:
        # Bundle a frozen copy of the prior guard in the new package's vendor
        # directory; do not import from or mutate a live experiment directory.
        from queue_guard_reference import inspect_cpu_dependencies
        dependency_inspector = inspect_cpu_dependencies
    process_scanner = process_scanner or process_snapshot
    lock_probe = lock_probe or probe_existing_lock
    try:
        existing = dependency_inspector(root)
        if not isinstance(existing, dict) or existing.get('state') not in ('ready','waiting','failed'):
            raise DependencyError('Unrecognized controls/beta dependency state.')
        if existing['state'] != 'ready':
            return _gate(existing['state'], existing.get('reason','Controls/beta not ready.'),
                         controls_beta=existing)
        # The older guard permits a terminated beta failure to release resources.
        # This new task specifically requires completed beta evidence; keep a
        # failed beta result unresolved and do not silently treat it as success.
        beta = _read(root/BETA_OUT/'status.json')
        if beta.get('state') == 'failed':
            return _gate('failed', 'Beta evaluation recorded a failure; completion is required.',
                         beta_error=beta.get('error'))
        if beta.get('state') != 'completed':
            return _gate('waiting', 'Waiting for completed beta evaluation.')

        baseline = root/BASELINE_OUT
        auto_path = baseline/'auto_status.json'
        if not auto_path.is_file():
            return _gate('waiting', 'Baseline automatic completion record is not available.')
        auto = _read(auto_path)
        if auto.get('state') in ('stopped','failed'):
            return _gate('failed', 'Baseline queue stopped; preserve its error before proceeding.',
                         baseline_error=auto.get('error'))
        if auto.get('state') != 'completed':
            return _gate('waiting', 'Waiting for the existing baseline Validation180 and Test1220 queue.',
                         baseline_state=auto.get('state'), phase=auto.get('phase'),
                         completed_maps=auto.get('completed_maps'))
        if set(auto.get('completed_phases',[])) != set(PHASE_COUNTS):
            return _gate('failed', 'Baseline completed record omits an expected phase.')
        for phase, expected in PHASE_COUNTS.items():
            record = _read(baseline/phase/'status.json')
            if record.get('state') != 'completed' or record.get('maps') != expected:
                return _gate('failed', 'Baseline phase completion count differs.',
                             phase=phase, record=record)
        probes = [lock_probe(baseline/name) for name in ('.auto_queue.lock','.run.lock')]
        if any(p['state']=='error' for p in probes):
            return _gate('failed', 'Cannot inspect an existing baseline lock safely.', locks=probes)
        if any(p['state']!='released' for p in probes):
            return _gate('waiting', 'Waiting for the existing baseline locks to be released.', locks=probes)

        active = process_scanner(root)
        baseline_active = [p for p in active if p.get('kind')=='baseline']
        if baseline_active:
            return _gate('waiting', 'An existing baseline process is still active.', active=baseline_active)
        b_active = [p for p in active if p.get('kind')=='b_cpu']
        if b_active:
            return _gate('waiting', 'A B CPU test/check worker is active; yielding at the next rollout boundary.', active=b_active)

        # A B worker can hold its job lock just before or after it is visible in
        # /proc. Probe only its six known job folders, without scanning a volatile
        # training tree and without creating a missing lock file.
        b_locks=[]
        for budget in (1,2,4):
            for seed in (8,77):
                for name in ('.test.lock','.check.lock'):
                    p=lock_probe(root/B_OUT/f'B{budget}_seed{seed}'/name)
                    if p['state']=='error':
                        return _gate('failed', 'Cannot inspect an existing B CPU lock safely.', lock=p)
                    if p['state']=='held':
                        b_locks.append(p)
        if b_locks:
            return _gate('waiting','Existing B CPU worker lock is held.', locks=b_locks)
        return _gate('ready','Controls/beta and baseline completed; no B CPU worker is observed.',
                     note='Read-only boundary check; an independent B worker may start after this observation.')
    except (OSError, ValueError, TypeError, KeyError, DependencyError) as exc:
        return _gate('failed', 'Dependency inspection failed: '+str(exc), error_type=type(exc).__name__)


def wait_until_ready(suite_root, on_observation, *, poll_seconds=30., inspector=None, sleeper=None):
    if not math.isfinite(poll_seconds) or not 0 < poll_seconds <= 60:
        raise ValueError('Polling interval must be in (0,60] seconds.')
    inspector = inspector or inspect_mask_cpu_work
    sleeper = sleeper or time.sleep
    began = time.monotonic()
    while True:
        result = inspector(Path(suite_root))
        if not isinstance(result,dict) or result.get('state') not in ('ready','waiting','failed'):
            raise DependencyError('Unrecognized CPU dependency state.')
        on_observation(result,time.monotonic()-began)
        if result['state']=='ready':
            return result
        if result['state']=='failed':
            raise DependencyError(result.get('reason','Dependency failed.'))
        sleeper(poll_seconds)
