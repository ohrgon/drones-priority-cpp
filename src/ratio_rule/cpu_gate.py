"""Read-only gates; only the new Dec1 coordination lock is held during work."""
from __future__ import annotations
import contextlib, fcntl, os, stat, sys, time
from pathlib import Path
from common import PACKAGE, NEW_OUT, require, read, lock_open
sys.path.insert(0,str(PACKAGE/'frozen_selectors'))
from mask_cpu_gate import inspect_mask_cpu_work,probe_existing_lock

def prior_gate(root):
    root=Path(root);details=[]
    # The original read-only guard checks controls/beta/baseline and active B
    # CPU test/check processes/locks. It does not wait for B training to finish.
    # An unreadable/stopped dependency is evidence for waiting, never a fatal
    # ratio-worker error. JLS completion/status is deliberately not inspected.
    try:
        original=inspect_mask_cpu_work(root)
        require(isinstance(original,dict) and original.get('state') in ('ready','waiting','failed'),
                'Unrecognized prior CPU dependency observation')
        observed=dict(original)
        observed['reported_state']=original['state']
        observed['state']='ready' if original['state']=='ready' else 'waiting'
        observed['name']='controls_beta_baseline_and_active_B_cpu'
    except (OSError,ValueError,RuntimeError,TypeError,KeyError) as exc:
        observed=dict(name='controls_beta_baseline_and_active_B_cpu',state='waiting',
                      reason='Prior CPU dependencies could not be read.',error=str(exc))
    details.append(observed)
    entries=[('selectors',root/'exp_SELECTORS_CPU_v2/status.json',('.queue.lock',)),
             ('B_cpu_status',root/'exp_B124_MATCHED_40M_seed8_77_gpu23_v1/status.json',())]
    for name,path,locknames in entries:
        if not path.is_file():details.append(dict(name=name,state='waiting',reason='Missing completion record',path=str(path)));continue
        try:value=read(path)
        except (OSError,ValueError,RuntimeError) as e:details.append(dict(name=name,state='waiting',reason='Unreadable completion record',error=str(e)));continue
        if not isinstance(value,dict):
            details.append(dict(name=name,state='waiting',reason='Completion record is not an object',path=str(path)));continue
        active=[]
        if name=='selectors':
            ready=value.get('state')=='completed'
            reason='Selector evaluation must be completed and its queue lock released.'
        else:
            # B's supervisor holds .run.lock during GPU training too, so that
            # lock must not be a CPU barrier. Use its CPU-worker records plus
            # the independent process and job-lock checks above instead.
            active=value.get('active',[])
            ready=(value.get('state') in ('waiting_or_running','running','completed','waiting','waiting_cpu') and isinstance(active,list)
                   and not any(not isinstance(worker,dict) or worker.get('phase') in ('test','check','evaluate','evaluation')
                               for worker in active))
            reason='B status must be readable and active CPU test/check workers must be absent; GPU training may continue.'
        probes=[probe_existing_lock(path.parent/n) for n in locknames]
        ready=ready and all(p['state'] in ('missing','released') for p in probes)
        details.append(dict(name=name,state='ready' if ready else 'waiting',reason=reason,active=active,reported_state=value.get('state'),
                            phase=value.get('phase'),error=value.get('error'),locks=probes,path=str(path)))
    return dict(state='ready' if all(d['state']=='ready' for d in details) else 'waiting',
                reason='Selectors must be complete; yield to active B CPU work at map boundaries. B training and JLS completion are not prerequisites.',
                exclusive_cpu_reservation=False,details=details)

def new900_gate(root):
    path=Path(root)/NEW_OUT/'PRIMARY_COMPLETE.json'
    if not path.is_file():return dict(state='waiting',reason='Waiting for New900 primary completion; no new map is evaluated yet.',path=str(path))
    try:v=read(path)
    except (OSError,ValueError,RuntimeError) as e:return dict(state='waiting',reason='Unreadable New900 completion receipt',error=str(e))
    ok=isinstance(v,dict) and v.get('state')=='completed' and v.get('maps')==900
    return dict(state='ready' if ok else 'waiting',reason='New900 primary receipt inspected.',receipt=v)

def wait_ready(root,observe,*,new900=False,inspector=prior_gate,poll=30.,sleeper=time.sleep):
    require(0<poll<=60,'Polling must be in (0,60] sec')
    while True:
        gate=inspector(root)
        if gate['state']=='ready' and new900:gate=new900_gate(root)
        observe(gate)
        if gate['state']=='ready':return gate
        sleeper(poll)

@contextlib.contextmanager
def cpu_turn(root,observe,*,new900=False,inspector=prior_gate,poll=5.):
    folder=Path(root)/'exp_DEC01_CPU_COORDINATION_v1'
    require(not folder.is_symlink(),'Shared coordination directory is a symlink')
    folder.mkdir(exist_ok=True)
    fd=lock_open(folder/'.cpu.lock')
    try:
        while True:
            wait_ready(root,observe,new900=new900,inspector=inspector)
            try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                observe(dict(state='waiting',reason='Another Dec1 job holds the shared map-level CPU lock.'))
                time.sleep(poll);continue
            gate=inspector(root)
            if gate['state']=='ready' and (not new900 or new900_gate(root)['state']=='ready'):break
            fcntl.flock(fd,fcntl.LOCK_UN)
        try:yield
        finally:fcntl.flock(fd,fcntl.LOCK_UN)
    finally:os.close(fd)
