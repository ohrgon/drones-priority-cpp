#!/usr/bin/env python3
"""Register a read-only-dependency benchmark queue; never starts GPU work."""
from __future__ import annotations
import argparse, os, statistics, subprocess, sys, time, zipfile
from pathlib import Path
from timing_common import *

def check(root):
    root=Path(root).resolve();require(root.is_dir(),'Suite root missing.')
    out=root/OUT;require(not out.is_symlink(),'Output root symlink.');out.mkdir(exist_ok=True)
    package_id=verify_package(root);selected=selected_records(root)
    plan=dict(version=VERSION,package_id=package_id,candidates=CANDIDATES,
        maps=[{k:r[k] for k in ('map_id','map_sha256','initial_pair_id','pattern','tier')} for r in selected],
        manifest_sha256=sha(root/NEW_OUT/'evaluation_manifest900.csv'),
        repetitions=3,cpu_threads=1,gpu_use=False,hardware=hardware(),
        clock='time.perf_counter and time.process_time',
        excludes=['map and model loading','output','reference-file hashing'],
        includes=['candidate construction','refinement','native replay verification'],
        protocol_addendum_4_supplement2_sha256=SUPPLEMENT2_SHA256,
        idle_gate='terminal status + released locks + no related process; candidate receipts remain separate',
        cancelled_L0_S0_are_dependencies=False)
    # The runtime identity contains machine/platform and frozen inputs, not time.
    if (out/'plan.json').exists():require(read(out/'plan.json')==plan,'Frozen timing plan changed.')
    else:write(out/'plan.json',plan)
    write(out/'check.json',dict(state='passed',at=now(),package_id=package_id,
        candidates=len(CANDIDATES),maps=len(selected),runs=len(CANDIDATES)*len(selected)*3,
        map_arrays_loaded=False,performance_results_loaded=False,optimizer_updates=0))
    print('[CHECK PASS] Timing metadata only:34 candidates x90 maps x3 repetitions; no map arrays or performance results read.',flush=True)
    return out

def upload(out):
    out=Path(out);target=out/'NEXT_UPLOAD.zip';tmp=out/('NEXT_UPLOAD.writing.'+str(os.getpid())+'.zip')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if not p.is_file() or p.is_symlink() or p.name.startswith('.') or 'NEXT_UPLOAD' in p.name or '.writing.' in p.name:continue
            if p.suffix in ('.json','.csv','.txt','.log'):z.write(p,p.relative_to(out).as_posix())
        for name in ('PACKAGE_SHA256.json','DEPENDENCIES.json'):
            z.write(PACKAGE/name,'provenance/'+name)
        z.write(PACKAGE/'provenance/PROTOCOL_ADDENDUM_4_SUPP2_KO.md','provenance/PROTOCOL_ADDENDUM_4_SUPP2_KO.md')
    os.replace(tmp,target)

def collect(out):
    values=[]
    for p in sorted((Path(out)/'measurements').glob('*/complete.json')):
        c=read(p);require(c['state']=='completed' and c['repetitions']==3,'Bad timing receipt.')
        require(sha(p.parent/'runs.json')==c['runs_sha256'],'Timing measurement hash changed.')
        records=read(p.parent/'runs.json');identity=c['identity']
        for r in records['runs']:
            values.append(dict(candidate=identity['candidate'],map_id=identity['map_id'],
                map_sha256=identity['map_sha256'],initial_pair_id=identity['initial_pair_id'],
                repetition=r['repetition'],wall_sec=r['wall_sec'],cpu_sec=r['cpu_sec']))
    csv_write(Path(out)/'candidate_map_runs.csv',values)
    medians=[]
    groups={}
    for r in values:groups.setdefault((r['candidate'],r['map_id']),[]).append(r)
    for (candidate,mapid),rr in sorted(groups.items()):
        require(len(rr)==3 and {r['repetition'] for r in rr}=={1,2,3},'Timing repetitions differ.')
        medians.append(dict(candidate=candidate,map_id=mapid,map_sha256=rr[0]['map_sha256'],
            wall_median_sec=statistics.median(r['wall_sec'] for r in rr),
            cpu_median_sec=statistics.median(r['cpu_sec'] for r in rr)))
    csv_write(Path(out)/'candidate_map_medians.csv',medians)
    return len(medians)

def supervise(root,fd):
    root=Path(root).resolve();out=root/OUT;plan=read(out/'plan.json')
    require(plan['package_id']==verify_package(root),'Package identity changed.')
    failures=[]
    try:
        while True:
            gate=completion_gate(root)
            if gate['state']=='ready':break
            status(out,state='waiting_cpu',cpu_gate=gate,queue_pid=os.getpid(),completed_pairs=collect(out))
            upload(out);time.sleep(30)
        for candidate in CANDIDATES:
            status(out,state='running',candidate=candidate,queue_pid=os.getpid(),completed_pairs=collect(out))
            args=[sys.executable,'-u',str(PACKAGE/'timing_worker.py'),'--suite-root',str(root),
                  '--candidate',candidate,'--lock-fd',str(fd)]
            worker=subprocess.run(args,env=environment(),pass_fds=(fd,))
            if worker.returncode:
                failures.append(dict(candidate=candidate,returncode=worker.returncode,at=now()))
            collect(out);upload(out)
        count=collect(out)
        state='completed' if count==34*90 and not failures else 'completed_with_failures'
        receipt=dict(state=state,completed_at=now(),package_id=plan['package_id'],
            candidate_map_pairs=count,expected_pairs=34*90,repetitions=3,failures=failures,
            files={name:sha(out/name) for name in ('candidate_map_runs.csv','candidate_map_medians.csv')})
        write(out/'COMPLETE.json',receipt);status(out,**receipt,queue_pid=os.getpid());upload(out)
        print('[DONE]' if state=='completed' else '[HELD]',state,flush=True)
    except Exception as e:
        status(out,state='stopped',error_type=type(e).__name__,error=str(e),queue_pid=os.getpid())
        upload(out);raise

def launch(root):
    root=Path(root).resolve();out=check(root)
    prior=prior_timing_guard(root)
    require(prior['ready'],'Existing planning-time v1/v1.1 registration/process/lock found; v1.2 was not started: '+json.dumps(prior,ensure_ascii=False))
    p=out/'.queue.lock';require(not p.is_symlink(),'Queue lock symlink.')
    fd=os.open(p,os.O_RDWR|os.O_CREAT,0o600)
    try:
        try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print('[ALREADY RUNNING] Existing timing queue preserved.');return
        if (out/'COMPLETE.json').exists() and read(out/'COMPLETE.json').get('state')=='completed':
            print('[ALREADY COMPLETE] No repeated timing.');return
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        console=out/('console_'+stamp+'_'+str(os.getpid())+'.log')
        with console.open('a',buffering=1) as stream:
            process=subprocess.Popen([sys.executable,'-u',str(PACKAGE/'timing.py'),'supervise',
                '--suite-root',str(root),'--lock-fd',str(fd)],env=environment(),
                stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,
                start_new_session=True,pass_fds=(fd,))
        write(out/'launch.json',dict(pid=process.pid,console=str(console),at=now()))
        print('[QUEUED] Planning-time CPU benchmark PID:',process.pid)
        print('Waits for CPU work to terminate and release processes/locks, including Table19; candidate reference receipts are checked separately. Cancelled L0/S0 excluded.')
        print('Status:',out/'status.json');print('Next upload:',out/'NEXT_UPLOAD.zip')
    finally:os.close(fd)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('check','start','status','supervise'))
    p.add_argument('--suite-root',required=True);p.add_argument('--lock-fd',type=int)
    args=p.parse_args();root=Path(args.suite_root).resolve()
    if args.mode=='check':check(root)
    elif args.mode=='start':launch(root)
    elif args.mode=='supervise':
        require(args.lock_fd is not None,'Missing inherited queue lock.');supervise(root,args.lock_fd)
    else:
        file=root/OUT/'status.json'
        print(json.dumps(read(file),ensure_ascii=False,indent=2) if file.exists() else 'No registered timing status yet.')
