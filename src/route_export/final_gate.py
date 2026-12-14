"""Read-only completion gates for the final route snapshot; never runs policies."""
from __future__ import annotations
import fcntl, json, os, time
from pathlib import Path
import export_routes as E
from process_identity import package_processes,process_info

NEW_OUT='exp_CONFIRMATION900_CPU_v1_1'
B_OUT='exp_B124_MATCHED_40M_seed8_77_gpu23_v1'
ABC_OUT='exp_SELECTION_RELAXED_B124_CPU_v1'
POLICIES=tuple(f'B{b}_seed{s}' for b in (1,2,4) for s in (8,42,77))+('strict_seed42',)
PHASES=('classical','rules','strict_seed8','strict_seed42','strict_seed77','relaxed_seed8','relaxed_seed42','relaxed_seed77')
STATES=(('baseline','exp_BASELINE_SWEEPS_STRUCTURED_v3/auto_status.json'),
        ('selectors','exp_SELECTORS_CPU_v2/status.json'),
        ('B',B_OUT+'/status.json'),('new900',NEW_OUT+'/status.json'),
        ('ABC',ABC_OUT+'/status.json'))
PACKAGES={'baseline':('baseline_validation_v3',),'selectors':('selector_controls_cpu_v2',),
 'B':('b124_same_schedule_v2','b124_manager_compat_v2_1'),
 'new900':('newmaps_replication_cpu_v1_1_final',),'ABC':('abc_relaxed_b124_cpu_v1',)}
TERMINAL_INCOMPLETE={'stopped','failed','verification_failed','completed_with_held_policies',
 'completed_with_recorded_failures','completed_with_reference_mismatch'}


class TerminalDependencyIncomplete(RuntimeError):
    def __init__(self,gate):
        super().__init__('A required dependency ended without the complete frozen scope; no final snapshot can be certified.')
        self.gate=gate


def dependency_processes(root,label,value,folder):
    found={p['pid']:p for p in package_processes(root,PACKAGES[label],(folder,))}
    # An advertised live PID also blocks terminal handling, even if its argv is unusual.
    for key in ('pid','queue_pid','supervisor_pid','manager_pid'):
        pid=value.get(key)
        if isinstance(pid,int) and pid>1:
            info=process_info(pid)
            if info and info['state']!='Z':found[pid]=info
    return list(found.values())


def lock_free(path):
    p=Path(path)
    if not p.exists():return True
    E.require(not p.is_symlink(),'Dependency lock is a symlink.')
    with p.open('rb') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return False
        fcntl.flock(f,fcntl.LOCK_UN)
    return True


def canonical(value):
    # ABC uses json's default ensure_ascii=True for frozen object hashes.
    import hashlib
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def inspected_json(path,root,evidence):
    p=E.under_root(root,path)
    E.require(p.is_file(),'Pending receipt: '+str(p))
    h=E.sha(p);value=E.read(p)
    E.require(isinstance(value,dict),'Receipt is not an object: '+str(p))
    E.require(E.sha(p)==h,'Receipt changed while read: '+str(p))
    evidence[str(p.relative_to(root))]=h
    return value


def verify_files(root,folder,receipt):
    files=receipt.get('files',{})
    E.require(isinstance(files,dict) and files,'Completion receipt has no files.')
    for name,expected in files.items():
        E.require(Path(name).name==name,'Nested receipt file refused.')
        p=E.under_root(root,folder/name)
        E.require(p.is_file() and E.sha(p)==expected,'Committed file missing or changed: '+str(p))


def verify_complete_receipts(root,evidence):
    """Called only after every queue reports completed and releases its lock."""
    # Original B evaluations: each trained seed has its own Test1220 receipt.
    bbase=root/B_OUT
    plan=inspected_json(bbase/'plan.json',root,evidence)
    expected={f'B{b}_seed{s}' for b in (1,2,4) for s in (8,77)}
    jobs={j['job_id']:j for j in plan['jobs']}
    E.require(set(jobs)==expected,'B plan job membership differs.')
    for key in sorted(expected):
        job=jobs[key];folder=E.under_root(root,job['job_dir'])
        E.require(folder==bbase/key,'B job directory differs.')
        training=inspected_json(folder/'training_result.json',root,evidence)
        E.require(training.get('state')=='completed' and training.get('actual_timesteps')==40_001_536,'B training receipt incomplete.')
        result=inspected_json(folder/'evaluation_test_result.json',root,evidence)
        E.require(result.get('state')=='completed' and result.get('job_id')==key and result.get('split')=='test' and result.get('n_maps')==1220,'B Test receipt incomplete.')
        E.require(result.get('optimizer_updates')==0,'B evaluation performed updates.')
        cp=result['checkpoint'];E.require(cp['num_timesteps']==40_001_536,'B checkpoint step differs.')
        checkpoint=E.under_root(root,cp['path'])
        E.require(E.sha(checkpoint)==cp['sha256'],'B model hash differs.')
        verify_files(root,folder/'evaluation/test',result)

    nbase=root/NEW_OUT
    for name in ('PRIMARY_COMPLETE.json','SECONDARY_COMPLETE.json'):
        r=inspected_json(nbase/name,root,evidence)
        E.require(r.get('state')=='completed' and r.get('maps')==900,'New900 completion missing: '+name)
    for phase in PHASES:
        r=inspected_json(nbase/'completed_phases'/(phase+'.json'),root,evidence)
        E.require(r.get('state')=='completed' and r.get('maps')==900,'New900 phase incomplete: '+phase)
        E.require(E.sha(nbase/'per_phase'/(phase+'.csv'))==r['csv_sha256'],'New900 phase CSV changed: '+phase)

    abase=root/ABC_OUT
    plan=inspected_json(abase/'plan.json',root,evidence)
    E.require(plan['identity']==canonical(plan['parameters']),'ABC frozen plan digest differs.')
    E.require(tuple(plan['parameters']['policies'])==POLICIES,'ABC policy membership differs.')
    overall=inspected_json(abase/'COMPLETE.json',root,evidence)
    E.require(overall.get('state')=='completed' and set(overall['completed_policies'])==set(POLICIES) and overall.get('maps')==9*1080+180,'ABC final receipt incomplete.')
    for key in POLICIES:
        base=abase/'policies'/key
        r=inspected_json(base/'complete.json',root,evidence)
        expected_maps=180 if key=='strict_seed42' else 1080
        E.require(r.get('state')=='completed' and r.get('policy')==key and r.get('plan')==plan['identity'] and r.get('maps')==expected_maps,'ABC policy receipt differs: '+key)
        E.require(r.get('validation_complete')==180 and r.get('new900_complete')==(0 if key=='strict_seed42' else 900),'ABC dataset counts differ.')
        binding=inspected_json(base/'binding.json',root,evidence)
        E.require(canonical(binding)==r['binding_sha256'],'ABC binding digest differs.')
        cp=binding['native']['checkpoint']
        E.require(cp['sha256']==r['checkpoint_sha256'] and cp['num_timesteps']==40_001_536,'ABC checkpoint identity differs.')
        E.require(E.sha(E.under_root(root,cp['path']))==cp['sha256'],'ABC checkpoint file differs.')
        E.require(E.sha(base/'route_index.csv')==r['route_index_sha256'],'ABC route index changed.')
        gate=inspected_json(base/'REFERENCE_GATE_PASS.json',root,evidence)
        E.require(gate.get('state')=='passed' and gate.get('maps')==4 and E.sha(base/'REFERENCE_GATE_PASS.json')==r['reference_gate_sha256'],'ABC reference gate incomplete.')
        splits={'validation'} if key=='strict_seed42' else {'validation','replication'}
        E.require({x['split'] for x in r['datasets']}==splits,'ABC dataset membership differs.')
        for entry in r['datasets']:
            path=E.under_root(root,entry['receipt'])
            E.require(path==base/entry['split']/'complete.json' and E.sha(path)==entry['sha256'],'ABC dataset receipt changed.')
            d=inspected_json(path,root,evidence)
            E.require(d.get('state')=='completed' and d.get('maps')==(180 if entry['split']=='validation' else 900),'ABC dataset incomplete.')
            verify_files(root,path.parent,d)


def inspect_dependencies(root,deep=False):
    root=Path(root).resolve();details=[];evidence={}
    for label,relative in STATES:
        try:
            path=root/relative;value=inspected_json(path,root,evidence)
            locks={name:lock_free(path.parent/name) for name in ('.queue.lock','.run.lock','.auto_queue.lock')}
            processes=dependency_processes(root,label,value,path.parent.name)
            idle=all(locks.values()) and not value.get('active') and not processes
            ok=value.get('state')=='completed' and idle
            if label=='baseline':ok=ok and set(value.get('completed_phases',[]))=={'sweep-validation','sweep-test'}
            if label=='selectors':ok=ok and value.get('completed_stage_rows')==39200 and value.get('expected_stage_rows')==39200
            terminal=(value.get('state') in TERMINAL_INCOMPLETE or str(value.get('state','')).startswith('completed_with_')
                or (value.get('state')=='completed' and not ok)) and idle
            details.append(dict(name=label,path=relative,ready=ok,state=value.get('state'),locks_released=locks,
                active_processes=processes,terminal_incomplete=terminal))
        except (OSError,ValueError,TypeError,KeyError,RuntimeError) as exc:
            details.append(dict(name=label,path=relative,ready=False,error=str(exc)))
    ready=all(x['ready'] for x in details)
    if ready and deep:
        try:verify_complete_receipts(root,evidence)
        except (OSError,ValueError,TypeError,KeyError,RuntimeError) as exc:
            details.append(dict(name='complete_receipt_authentication',ready=False,terminal_incomplete=True,error=str(exc)));ready=False
    terminal=any(x.get('terminal_incomplete') for x in details)
    return dict(state='ready' if ready else ('terminal_incomplete' if terminal else 'waiting'),details=details,deep_verified=bool(ready and deep),
        receipt_hashes=evidence,fingerprint=E.digest(evidence),at=E.now(),
        reason='Final export waits for baseline, selectors, B Test, full New900, and all ten ABC policy jobs. Timing is not a dependency.')


def wait_for_dependencies(root,out,poll=30.,inspector=inspect_dependencies,sleeper=time.sleep):
    while True:
        gate=inspector(root,deep=True)
        if gate['state']=='ready':return gate
        if gate['state']=='terminal_incomplete':raise TerminalDependencyIncomplete(gate)
        E.write(Path(out)/'status.json',dict(version=E.VERSION,state='waiting_dependencies',phase='final_export',
            queue_pid=os.getpid(),updated_at=E.now(),dependencies=gate,route_arrays_read=0))
        print('[WAIT FINAL EXPORT] '+', '.join(d['name'] for d in gate['details'] if not d['ready']),flush=True)
        sleeper(poll)
