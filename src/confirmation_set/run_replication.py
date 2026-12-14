#!/usr/bin/env python3
"""New immutable CPU queue; inspect/generate only until explicitly launched."""
from __future__ import annotations
import argparse, fcntl, os, subprocess, sys, time, traceback
from pathlib import Path
from common import *
from cpu_coordination import wait_ready,prior_gate,lock_state

PHASES=('classical','rules','strict_seed8','strict_seed42','strict_seed77','relaxed_seed8','relaxed_seed42','relaxed_seed77')

def reference_maps(root):
    refs=csv_read(PACKAGE/'frozen_selectors/provenance/original_identity1400.csv')
    manifest={r['map_id']:r for r in csv_read(PACKAGE/'frozen_selectors/provenance/evaluation_manifest1400.csv')}
    # IDs fixed from metadata alone: lowest SHA in tier1 andtier5, plus2 OSM.
    chosen=[min([r for r in refs if r['split']=='test' and r['source']=='synthetic' and r['tier']==tier],key=lambda r:r['map_sha256']) for tier in ('tier_1','tier_5')]
    chosen+=sorted([r for r in refs if r['split']=='test' and r['source']=='osm'],key=lambda r:r['map_sha256'])[:2]
    for r in chosen:
        r['path']=manifest[r['map_id']]['path'];r['sha256']=r['map_sha256']
        require(Path(r['path']).is_file(),'Historical replay map missing: '+r['path'])
    return chosen

def check(root):
    root=Path(root).resolve();require(root.is_dir(),'Suite root not found.')
    out=root/OUT;require(not out.is_symlink(),'Output directory is a symlink.');out.mkdir(exist_ok=True)
    package_id=verify_package()
    from map_set import preflight
    rr,report=preflight(root,out,package_id)
    plan=dict(version=VERSION,suite_root=str(root),out=str(out),package_id=package_id,protocol_sha256=PROTOCOL_SHA,addendum1_sha256=ADDENDUM1_SHA,addendum2_sha256=ADDENDUM2_SHA,map_manifest_sha256=MANIFEST_SHA,n_maps=900,reference_maps=reference_maps(root),phases=list(PHASES),cpu_threads=1,gpu_use='none',bootstrap_seed=SEED,bootstrap_replicates=10000,wait_policy='selectors_complete+active_B_CPU_yield+shared_Dec1_lock',secondary_JLS_cpu_budgets=[10,60],rule_run_count=7,unique_primary_routes_per_map=31)
    plan['identity']=digest(plan)
    if (out/'plan.json').exists():require(read(out/'plan.json')==plan,'Existing output belongs to a different frozen plan; do not overwrite.')
    else:write(out/'plan.json',plan)
    safe_upload(out);return out,plan

def child(root,out,name,args):
    status(out,state='starting_phase',phase=name,queue_pid=os.getpid())
    print('[START]',name,flush=True)
    inherited=int(os.environ['NEWMAPS_QUEUE_FD'])
    result=subprocess.run([sys.executable,str(PACKAGE/args[0]),*args[1:]],cwd=str(PACKAGE),check=False,pass_fds=(inherited,))
    require(result.returncode==0,'Worker failed: '+name+' exit='+str(result.returncode)+'; earlier committed route results are retained.')
    safe_upload(out)

def supervise(root,fd,launch):
    out=Path(root)/OUT;plan=read(out/'plan.json')
    require(plan['package_id']==verify_package(),'Package changed between launch and worker.')
    expected=os.stat(out/'.queue.lock',follow_symlinks=False);actual=os.fstat(fd)
    require((expected.st_dev,expected.st_ino)==(actual.st_dev,actual.st_ino),'Inherited queue lock does not belong to this output.')
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.environ['NEWMAPS_QUEUE_FD']=str(fd)
    # Worker subprocesses inherit this queue lock, so a killed supervisor cannot
    # permit a duplicate launcher while an orphan worker is still calculating.
    try:
        with os.fdopen(fd,'a+b'):
            try: os.nice(10)
            except OSError: pass
            wait_ready(root,out,'reference_gate')
            for phase in PHASES:
                child(root,out,'gate_'+phase,['route_worker.py','--suite-root',str(root),'--out',str(out),'--phase',phase,'--reference'])
            write(out/'REFERENCE_GATE_PASS.json',dict(state='passed',all_methods_and_six_models=True,maps=len(plan['reference_maps']),at=now(),plan_id=plan['identity']))
            for phase in PHASES:
                child(root,out,phase,['route_worker.py','--suite-root',str(root),'--out',str(out),'--phase',phase])
            child(root,out,'A1_A3_H1',['analyze.py','--out',str(out)])
            child(root,out,'secondary_JLS_cpu10_60',['secondary_worker.py','--suite-root',str(root),'--out',str(out)])
            status(out,state='completed',phase=None,completed_at=now(),queue_pid=os.getpid(),primary_complete=True,secondary_complete=True)
            print('[DONE] New900 primary andsecondary complete.',flush=True)
    except BaseException as e:
        status(out,state='stopped',error_type=type(e).__name__,error=str(e),queue_pid=os.getpid(),finished_at=now())
        safe_upload(out);traceback.print_exc();raise
    safe_upload(out)

def launch(root):
    root=Path(root).resolve();out=root/OUT;out.mkdir(exist_ok=True)
    require(not out.is_symlink(),'Output is a symlink.')
    fd=os.open(out/'.queue.lock',os.O_CREAT|os.O_RDWR|getattr(os,'O_NOFOLLOW',0),0o600)
    try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd);raise RuntimeError('This queue or a retained worker is already running. Use STATUS.sh; no duplicate launch.')
    try:
        check(root)
        launchid=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+str(os.getpid())
        console=out/('console_'+launchid+'.log')
        with console.open('ab',buffering=0) as log:
            p=subprocess.Popen([sys.executable,str(PACKAGE/'run_replication.py'),'--suite-root',str(root),'--supervise','--queue-fd',str(fd),'--launch-id',launchid],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(fd,))
        write(out/'launch.json',dict(launch_id=launchid,queue_pid=p.pid,console=str(console),at=now()))
        print('[QUEUED] New900 CPU queue PID:',p.pid,flush=True)
        print('Waiting for selector completion; yielding to active B CPU work. B training and JLS completion are not prerequisites. GPU use: none; CPU 1 thread.',flush=True)
        print('Console:',console,flush=True);print('Next upload:',out/'NEXT_UPLOAD.zip',flush=True)
    finally:os.close(fd)

def show(root):
    out=Path(root)/OUT
    if (out/'status.json').is_file():print(json.dumps(read(out/'status.json'),ensure_ascii=False,indent=2))
    else:print('No evaluation status yet; check or launch has not completed.')
    print('Queue lock:',lock_state(out/'.queue.lock'))
    for name in ('REFERENCE_GATE_PASS.json','PRIMARY_COMPLETE.json','SECONDARY_COMPLETE.json'):
        print(name,read(out/name)['state'] if (out/name).is_file() else 'pending')
    print('Prior dependencies:',json.dumps(prior_gate(root),ensure_ascii=False))
    print('Upload:',out/'NEXT_UPLOAD.zip')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--suite-root',default=str(PACKAGE.parent));p.add_argument('--check',action='store_true');p.add_argument('--start',action='store_true');p.add_argument('--status',action='store_true');p.add_argument('--supervise',action='store_true');p.add_argument('--queue-fd',type=int);p.add_argument('--launch-id');a=p.parse_args()
    if a.check:check(a.suite_root)
    elif a.start:launch(a.suite_root)
    elif a.status:show(a.suite_root)
    elif a.supervise:supervise(Path(a.suite_root),a.queue_fd,a.launch_id)
    else:p.error('Choose --check/--start/--status')
