"""Read-only CPU dependency observations and explicit, bounded polling."""
from __future__ import annotations

import math
from pathlib import Path
import time


class DependencyError(RuntimeError):
    """Dependency corruption or an unknown state must not be retried forever."""


class CpuBusy(RuntimeError):
    """A manual non-waiting phase observed an occupied CPU evaluation slot."""


def inspect_cpu_work(root):
    from queue_guard_reference import inspect_cpu_dependencies, process_records, DEFAULT_OUT
    root = Path(root)
    gate = inspect_cpu_dependencies(root)
    if not isinstance(gate, dict) or gate.get('state') not in ('ready', 'waiting', 'failed'):
        raise DependencyError('Unrecognized controls/beta CPU dependency response.')
    result = dict(gate)
    result['exclusive_cpu_reservation'] = False
    if gate['state'] == 'ready':
        workers = process_records('run_b124_gpu23.py', root / DEFAULT_OUT)
        active = [p for p in workers if '--worker' in p['args'] and 'test' in p['args']]
        result['active_b_cpu_workers'] = active
        if active:
            result.update(state='waiting', reason='A B CPU evaluation worker is active.')
    return result


def wait_until_ready(root, on_observation, *, wait=False, poll_seconds=30., inspector=None, sleeper=None):
    """Wait only for a known busy state; preserve warnings and propagate errors."""
    if not math.isfinite(poll_seconds) or not 0 < poll_seconds <= 60:
        raise ValueError('CPU poll interval must be in (0, 60] seconds.')
    inspector = inspector or inspect_cpu_work
    sleeper = sleeper or time.sleep
    began = time.monotonic()
    while True:
        gate = inspector(Path(root))
        if not isinstance(gate, dict) or gate.get('state') not in ('ready', 'waiting', 'failed'):
            raise DependencyError('Unrecognized CPU dependency state; not automatically retried.')
        on_observation(gate, time.monotonic() - began)
        if gate['state'] == 'ready':
            return gate
        reason = str(gate.get('reason', 'CPU dependency not ready.'))
        if gate['state'] == 'failed':
            raise DependencyError(reason)
        if not wait:
            raise CpuBusy(reason + ' Use the automatic waiting launcher to queue this work.')
        sleeper(poll_seconds)
