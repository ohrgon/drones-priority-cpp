"""Read-only prior-queue gates and a map-level lock shared by new Dec1 jobs."""
from __future__ import annotations
import contextlib, fcntl, importlib.util, os, time
from pathlib import Path
from common import *

def lock_state(path):
    path=Path(path)
    if not path.exists(): return 'missing'
    try:
        with path.open('rb') as f:
            try: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError: return 'held'
            fcntl.flock(f,fcntl.LOCK_UN)
        return 'released'
    except OSError as e: return 'error:'+str(e)

def _frozen_module(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

_guard=None
_controls_guard=None
def inspect_existing_cpu(root):
    global _guard,_controls_guard
    if _guard is None:
        _guard=_frozen_module('_new900_prior_cpu_gate',PACKAGE/'frozen_jls/prior_cpu_gate.py')
        _controls_guard=_frozen_module('_new900_controls_guard',PACKAGE/'frozen_selectors/vendor/queue_guard_reference.py')
    return _guard.inspect_mask_cpu_work(root,
        dependency_inspector=_controls_guard.inspect_cpu_dependencies)

def prior_gate(root, *, cpu_inspector=None):
    """Addendum1: selectors complete, active B CPU yield; no JLS/train barrier.

    This observation cannot reserve the old B evaluator. It may start during a
    map; this queue yields before the next map. New Dec1 jobs share cpu_turn().
    A stopped/unreadable dependency is a waiting reason, never a worker failure.
    """
    root=Path(root); details=[]
    for name,relative in [('selectors','exp_SELECTORS_CPU_v2/status.json'),
                          ('B','exp_B124_MATCHED_40M_seed8_77_gpu23_v1/status.json')]:
        path=root/relative
        try:
            require(not path.is_symlink(),'Dependency state is a symlink.')
            value=read(path)
            require(isinstance(value,dict),'Dependency state is not an object.')
            reported=value.get('state')
            if name=='selectors':
                probes={n:lock_state(path.parent/n) for n in ('.queue.lock','.run.lock')}
                ok=reported=='completed' and all(v in ('missing','released') for v in probes.values())
                detail=dict(name=name,state='ready' if ok else 'waiting',reported_state=reported,locks=probes)
            else:
                active=value.get('active',[])
                require(isinstance(active,list),'B active field is not a list.')
                cpu=[p for p in active if p.get('phase') in ('test','check','evaluation','evaluate')]
                ok=reported in ('waiting_or_running','running','completed') and not cpu
                detail=dict(name=name,state='ready' if ok else 'waiting',reported_state=reported,active_cpu=cpu,
                            training_completion_required=False,all_evaluations_required=False)
            details.append(dict(detail,path=relative))
        except (OSError,ValueError,TypeError,KeyError,RuntimeError,AttributeError) as exc:
            details.append(dict(name=name,state='waiting',path=relative,error=str(exc)))
    try:
        observed=(cpu_inspector or inspect_existing_cpu)(root)
        require(isinstance(observed,dict),'CPU guard returned a non-object.')
        # Preserve the original failure detail, but dependency failure never
        # aborts this independent evaluator or any GPU training queue.
        details.append(dict(name='existing_cpu',state='ready' if observed.get('state')=='ready' else 'waiting',observation=observed))
    except (OSError,ValueError,TypeError,KeyError,RuntimeError) as exc:
        details.append(dict(name='existing_cpu',state='waiting',error=str(exc)))
    return dict(state='ready' if all(d['state']=='ready' for d in details) else 'waiting',
        reason='Addendum1: selectors completed; yield at map boundaries to active B CPU work; no B training or JLS completion barrier.',
        exclusive_cpu_reservation=False,details=details)

def wait_ready(root, out, phase, callback=None, inspector=prior_gate, poll=30., sleeper=time.sleep):
    while True:
        gate=inspector(root)
        if gate['state']=='ready': return gate
        payload=dict(state='waiting_cpu',phase=phase,cpu_gate=gate,queue_pid=os.getpid())
        if callback: callback(payload)
        else: status(out,**payload)
        sleeper(poll)

@contextlib.contextmanager
def cpu_turn(root,out,phase,inspector=prior_gate,poll=5.):
    folder=Path(root)/'exp_DEC01_CPU_COORDINATION_v1'
    require(not folder.is_symlink(),'Shared CPU coordination directory is a symlink.')
    folder.mkdir(exist_ok=True)
    path=folder/'.cpu.lock'
    require(not path.is_symlink(),'Shared CPU lock is a symlink.')
    with path.open('a+b') as f:
        while True:
            wait_ready(root,out,phase,inspector=inspector)
            try: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                status(out,state='waiting_cpu',phase=phase,cpu_reason='Another new Dec1 evaluator holds the shared map-level lock.')
                time.sleep(poll);continue
            if inspector(root)['state']=='ready': break
            fcntl.flock(f,fcntl.LOCK_UN)
        try: yield
        finally: fcntl.flock(f,fcntl.LOCK_UN)
