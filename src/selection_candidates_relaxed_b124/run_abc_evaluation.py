#!/usr/bin/env python3
"""Ten independent CPU policy jobs; no GPU jobs or old experiment writes."""
from __future__ import annotations
import argparse, fcntl, os, subprocess, sys, time
from pathlib import Path
from common import *


def worker_processes(root):
    expected=str(PACKAGE/'evaluate_worker.py');root=str(Path(root).resolve());found=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            args=[x for x in (p/'cmdline').read_bytes().decode(errors='replace').split('\0') if x]
            if expected in args and '--suite-root' in args and args[args.index('--suite-root')+1]==root:
                found.append(dict(pid=int(p.name),policy=args[args.index('--policy')+1],args=args))
        except (OSError,ValueError,IndexError):continue
    return found


def completed(out,key,plan):
    require(plan['identity']==digest(plan['parameters']),'Frozen plan digest differs.')
    folder=Path(out)/'policies'/key;f=folder/'complete.json'
    if not f.exists():return False
    r=read(f)
    require(r.get('state')=='completed' and r.get('policy')==key and r.get('plan')==plan['identity'],'Completed policy identity differs.')
    require(r.get('maps')==(180 if key=='strict_seed42' else 1080),'Completed policy map count differs.')
    require(digest(read(folder/'binding.json'))==r['binding_sha256'],'Completed policy binding differs.')
    require(sha(folder/'route_index.csv')==r['route_index_sha256'] and sha(folder/'REFERENCE_GATE_PASS.json')==r['reference_gate_sha256'],'Completed policy output hash differs.')
    for entry in r['datasets']:
        q=beneath(entry['receipt'],folder);require(q.is_file() and sha(q)==entry['sha256'],'Completed dataset receipt differs.')
        receipt=read(q)
        for name,h in receipt['files'].items():require(sha(beneath(q.parent/name,q.parent))==h,'Completed dataset artifact differs: '+name)
    return True


def inspect_policies(root,out,plan,bind=False):
    from native_bridge import resolve_policy,PolicyPending
    states={};bindings={}
    for key in POLICIES:
        try:
            if completed(out,key,plan):
                receipt=read(Path(out)/'policies'/key/'complete.json')
                states[key]={'state':'completed','identity_gate':'passed','validation_complete':180,'new900_complete':0 if key=='strict_seed42' else 900,'checkpoint_sha256':receipt['checkpoint']['sha256']};continue
            held=Path(out)/'held'/ (key+'.json')
            if held.exists():states[key]=read(held);continue
            binding=resolve_policy(root,key);states[key]={'state':'ready','checkpoint_sha256':binding['native']['checkpoint']['sha256']}
            if bind:bindings[key]=binding
        except PolicyPending as exc:states[key]={'state':'waiting_reference','reason':str(exc)}
        except Exception as exc:
            failure=dict(state='held',policy=key,at=now(),error_type=type(exc).__name__,error=str(exc),scope='this_policy_only')
            if bind:write(Path(out)/'held'/ (key+'.json'),failure)
            states[key]=failure
    return states,bindings


def check(root):
    from data_inputs import preflight
    root=Path(root).resolve();out=root/OUT
    report=preflight(root,out);plan=read(out/'plan.json')
    states,_=inspect_policies(root,out,plan,bind=False)
    write(out/'policy_gates_at_check.json',dict(at=now(),policies=states,route_replays=0))
    safe_upload(out)
    print('[CHECK PASS] Package; New900+Validation180 hashes and MAIN initial conditions; no route evaluation or GPU use.',flush=True)
    for key,item in states.items():print('[POLICY]',key,item['state'],item.get('reason',item.get('error','')),flush=True)
    print('The four-map native Raw+Refined identity gate runs only after START, separately for each policy.',flush=True)
    return out


def supervise(root,lock_fd):
    root=Path(root).resolve();out=root/OUT;plan=read(out/'plan.json')
    require(plan['identity']==digest(plan['parameters']),'Frozen plan digest differs.')
    # fd inherited from START makes duplicate launch prevention atomic.
    fcntl.flock(lock_fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    print('[QUEUED] ABC Relaxed B1/2/4 x seed8/42/77 + Strict42 Validation; CPU1; per-policy Test gates; no GPU use.',flush=True)
    while True:
        processes=worker_processes(root)
        if processes:
            status(out,state='waiting_existing_worker',active=processes,queue_pid=os.getpid())
            time.sleep(10);continue
        states,_=inspect_policies(root,out,plan,bind=True)
        done=[k for k,v in states.items() if v['state']=='completed'];held=[k for k,v in states.items() if v['state']=='held']
        ready=[k for k,v in states.items() if v['state']=='ready'];waiting=[k for k,v in states.items() if v['state']=='waiting_reference']
        # The small missing Validation table is completed before the nine long
        # jobs whenever its authenticated model/reference is ready.
        ready.sort(key=lambda k:(k!='strict_seed42',POLICIES.index(k)))
        if len(done)==len(POLICIES):
            result=dict(state='completed',at=now(),policies=states,completed_policies=done,held_policies=[],maps=9*1080+180,device='cpu',torch_threads=1)
            write(out/'COMPLETE.json',result);status(out,**result);safe_upload(out);print('[ALL DONE] Ten policy jobs completed.',flush=True);return
        if not ready:
            status(out,state='waiting_dependencies' if waiting else 'completed_with_held_policies',policies=states,completed_policies=done,held_policies=held,waiting_policies=waiting,queue_pid=os.getpid())
            safe_upload(out)
            if not waiting:return
            time.sleep(30);continue
        key=ready[0]
        status(out,state='starting_policy',policy=key,policies=states,queue_pid=os.getpid())
        env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']='';env['PYTHONDONTWRITEBYTECODE']='1'
        for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):env[n]='1'
        p=subprocess.Popen([sys.executable,'-B','-u',str(PACKAGE/'evaluate_worker.py'),'--suite-root',str(root),'--policy',key],cwd=root,env=env,start_new_session=True)
        print('[START POLICY]',key,'PID',p.pid,flush=True)
        result=p.wait()
        if result not in (0,2,75) and not (out/'held'/ (key+'.json')).exists():
            write(out/'held'/ (key+'.json'),dict(state='held',policy=key,at=now(),error='Worker exited without a complete receipt',returncode=result,scope='this_policy_only'))
        print('[POLICY EXIT]',key,result,flush=True)


def launch(root):
    root=Path(root).resolve();out=root/OUT;out.mkdir(exist_ok=True)
    require(not out.is_symlink(),'Output symlink refused.')
    # Inspect the lock before CHECK, so an already running evaluator is preserved.
    fd=os.open(out/'.queue.lock',os.O_RDWR|os.O_CREAT,0o600)
    try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd);print('[ALREADY RUNNING] Existing ABC evaluator preserved.');return
    try:
        check(root)
        logfile=out/('console_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+str(os.getpid())+'.log')
        env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']='';env['PYTHONDONTWRITEBYTECODE']='1'
        for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):env[n]='1'
        with logfile.open('ab',buffering=0) as log:
            p=subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),'--suite-root',str(root),'--phase','supervise','--lock-fd',str(fd)],stdout=log,stderr=subprocess.STDOUT,cwd=root,env=env,pass_fds=(fd,),start_new_session=True)
        write(out/'launch.json',dict(pid=p.pid,console=str(logfile),at=now()))
        print('[QUEUED] ABC CPU supervisor PID:',p.pid)
        print('Console:',logfile);print('Status:',out/'status.json');print('Upload:',out/'NEXT_UPLOAD.zip')
    finally:os.close(fd)


def show(root):
    root=Path(root).resolve();out=root/OUT
    if not (out/'plan.json').exists():print('Not registered. Run CHECK_CPU.sh first.');return
    plan=read(out/'plan.json');states,_=inspect_policies(root,out,plan,bind=False)
    value=read(out/'status.json') if (out/'status.json').exists() else {'state':'checked_only'}
    value['policies']=states;value['actual_worker_processes']=worker_processes(root)
    value['current_progress']={k:read(out/'policies'/k/'progress.json') for k in POLICIES if (out/'policies'/k/'progress.json').exists()}
    print(json.dumps(value,ensure_ascii=False,indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('--suite-root',default=str(PACKAGE.parent));p.add_argument('--phase',choices=('check','start','supervise','status','upload'),required=True);p.add_argument('--lock-fd',type=int);a=p.parse_args()
    if a.phase=='check':check(a.suite_root)
    elif a.phase=='start':launch(a.suite_root)
    elif a.phase=='supervise':
        require(a.lock_fd is not None,'Supervisor must be started through START_WHEN_IDLE_CPU.sh.')
        try:supervise(a.suite_root,a.lock_fd)
        finally:os.close(a.lock_fd)
    elif a.phase=='status':show(a.suite_root)
    else:safe_upload(Path(a.suite_root)/OUT)
if __name__=='__main__':main()
