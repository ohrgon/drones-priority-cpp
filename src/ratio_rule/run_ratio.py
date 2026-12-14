#!/usr/bin/env python3
"""CPU-only ratio evaluation. Review the package before launching on the server."""
from __future__ import annotations
import argparse,fcntl,gzip,os,subprocess,sys,time,traceback
from pathlib import Path
from common import *
from cpu_gate import prior_gate,new900_gate,wait_ready,cpu_turn
from ratio_runtime import N,native_rollout,compare_independent
import numpy as np

EXISTING_PHASES=('strict_validation','strict_synthetic_test','strict_osm_test',
                 'relaxed_validation','relaxed_synthetic_test','relaxed_osm_test')

def check(root):
    root=Path(root).resolve();require(root.is_dir(),'Suite root missing')
    out=root/OUT;require(not out.is_symlink(),'Output symlink refused');out.mkdir(exist_ok=True)
    package_id=verify_package();N.verify_sources();rr=N.records()
    for rec in rr:N.validate_map(rec)
    refs=csv_read(PACKAGE/'provenance/independent_ratio_strict_synthetic720_raw_per_map.csv')
    require(len(refs)==720 and len({r['map_id'] for r in refs})==720,'Expected 720 fixed Independent reference maps')
    require({r['map_id'] for r in refs}=={r['map_id'] for r in rr if r['source']=='synthetic' and r['split']=='test'},'Independent reference IDs differ')
    result=dict(state='passed',at=now(),package_id=package_id,maps=1400,route_evaluations=0,gpu_use='none',cpu_threads=1,
                new900='deferred until PRIMARY_COMPLETE; no new900 array read',addendum2_sha256=ADDENDUM_SHA)
    write(out/'preflight.json',result)
    plan=dict(version=VERSION,package_id=package_id,suite_root=str(root),newmaps_output=str(root/NEW_OUT),
              existing_phases=list(EXISTING_PHASES),new_phases=['strict_replication','relaxed_replication'],
              strict_B=0,relaxed_B=6,rule='ratio',candidate_pool_unchanged=True,stages=['Raw','Refined'],
              cpu_threads=1,gpu_use='none',independent_abs_tolerance_seconds=2e-6,
              prior_gate='controls+beta+baseline+selectors_complete_and_no_active_B_CPU_worker',
              source_addendum1_sha256=ADDENDUM1_SHA,
              independent_reference_mismatch='record_and_continue_with_explicit_unverified_final_status',
              new900_gate='PRIMARY_COMPLETE.json and exact manifest',shared_map_lock='exp_DEC01_CPU_COORDINATION_v1/.cpu.lock')
    plan['plan_id']=digest(plan)
    if (out/'plan.json').exists():require(read(out/'plan.json')==plan,'Output belongs to another frozen plan')
    else:write(out/'plan.json',plan)
    upload_safely(out)
    print('[CHECK PASS] Existing1400 identities and ratio reference720 IDs; no route evaluation. New900 deferred.',flush=True)
    return out,plan

def new_records(root):
    root=Path(root);folder=root/NEW_OUT
    require(new900_gate(root)['state']=='ready','New900 primary not complete')
    receipt=read(folder/'PRIMARY_COMPLETE.json')
    require(receipt.get('protocol_sha256')==PROTOCOL_SHA,'New900 original protocol differs')
    rr=csv_read(folder/'evaluation_manifest900.csv');expected=csv_read(PACKAGE/'provenance/newmaps_seed20261201_manifest.csv')
    require(len(rr)==len(expected)==900 and len({r['map_id'] for r in rr})==900,'New900 count/identity differs')
    expected_by_name={r['name']:r for r in expected}
    for rec in rr:
        exp=expected_by_name[rec['name']]
        require(rec['map_id']=='replication/'+rec['name'] and rec['source']=='synthetic' and rec['split']=='replication','New900 namespace differs')
        require(rec['map_sha256']==exp['sha256'] and rec['sha256']==exp['sha256'],'New900 map hash differs')
        require(rec['pattern']==exp['pattern'] and rec['tier']=='tier_'+exp['tier'][-1],'New900 strata differ')
        require(int(rec['active_cells'])==int(exp['active_cells']),'New900 active-cell count differs')
        path=Path(rec['path']).resolve()
        require(path.parent==(folder/'maps').resolve() and path.name==rec['name'],'New900 array outside frozen output/maps')
        N.validate_map(rec)
    return sorted(rr,key=lambda r:r['map_id'])

def export_rows(out,rows):
    csv_write(out/'raw_per_run.csv',[r for r in rows if r['stage']=='Raw'])
    csv_write(out/'refined_per_run.csv',[r for r in rows if r['stage']=='Refined'])

def reference_quality(checks):
    """Audit result independent of task completion; absent checks cannot pass."""
    maps=sorted({str(c['map_id']) for c in checks})
    mismatch=sorted({str(c['map_id']) for c in checks if not c['matched']})
    complete=len(maps)==720 and len(checks)==720*9
    return dict(state='reference_mismatch' if mismatch else ('passed' if complete else 'incomplete'),
                checked_maps=len(maps),expected_maps=720,checked_fields=len(checks),
                expected_fields=720*9,mismatched_maps=mismatch,mismatched_map_count=len(mismatch),
                verified=bool(complete and not mismatch),
                interpretation='Independent reference check; native simulator consistency checks remain mandatory.')

def record_independent_check(out,row,reference,checks):
    cc=compare_independent(row,reference)
    checks.extend(cc);csv_write(Path(out)/'independent_ratio_comparison.csv',checks)
    if not all(c['matched'] for c in cc):
        print('[REFERENCE MISMATCH] Independent ratio comparison: '+row['map_id']+'; recorded, evaluation continues.',flush=True)
    return reference_quality(checks)

def export_routes(out,rows,plan_id):
    target=out/'ratio_routes.csv.gz';tmp=target.with_name(target.name+'.writing.'+str(os.getpid()))
    fields=['split','source','map_id','map_sha256','method','stage','train_seed','rule_run_seed',
            'start_r','start_c','start_heading','is_success','n_actions','actions','T_sec','Lw_sec',
            'Tdagger_sec','Ltilde_sec','max_steps','initial_pair_id']
    with gzip.open(tmp,'wt',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for row in rows:
            trace=N.load_trace(out,row,'ratio',0,plan_id,row['family'],row['stage'])
            a=np.asarray(trace['actions']);require(len(a)==int(row['steps']) and np.isin(a,[0,1,2,3]).all(),'Stored export actions invalid')
            r={k:row.get(k) for k in fields};r.update(n_actions=len(a),actions=''.join(map(str,a.astype(int))))
            w.writerow(r)
    os.replace(tmp,target)
    write(out/'ratio_routes_manifest.json',dict(at=now(),path=target.name,sha256=sha(target),rows=len(rows),
        action_convention='0=up,1=right,2=down,3=left',failed_complete_metrics='T_sec/Lw_sec empty; Tdagger_sec/Ltilde_sec are failure-inclusive',
        native_raw_refined_replay=True,selection_portfolio_member=False))

def run(root,plan,launch_id):
    root=Path(root);out=root/OUT;plan_id=plan['plan_id'];rows=[];checks=[];completed=[];last_upload=[0.];last_gate=[None]
    status=dict(version=VERSION,launch_id=launch_id,queue_pid=os.getpid(),state='running',phase='reference_gate',
                completed_phases=[],completed_stage_rows=0,expected_existing_unique_maps=1400,expected_new_unique_maps=900,
                expected_final_stage_rows=9200,cpu_threads=1,gpu_use='none',started_at=now(),exclusive_cpu_reservation=False,
                independent_reference=reference_quality(checks),native_reference_gate='pending')
    def update(**kw):
        status.update(kw);status['updated_at']=now();write(out/'status.json',status)
    def observe(gate):
        update(state='running' if gate['state']=='ready' else 'waiting_cpu',cpu_gate=gate)
        text=(gate['state'],gate.get('reason'))
        if text!=last_gate[0]:print('[CPU]',*text,flush=True);last_gate[0]=text
        if time.monotonic()-last_upload[0]>600:upload_safely(out);last_upload[0]=time.monotonic()
    def pair(rec,family,policy='ratio',seed=0,new=False):
        raw=N.cached_route(out,rec,policy,seed,plan_id,family,'Raw')
        refined=N.cached_route(out,rec,policy,seed,plan_id,family,'Refined')
        if raw is not None and refined is not None:return [raw,refined]
        with cpu_turn(root,observe,new900=new):
            a=N.validate_map(rec)
            update(state='running',map_id=rec['map_id'],mask_family=family,current_stage='Raw')
            if raw is None:
                if policy=='ratio':raw,trace=native_rollout(a,rec,family)
                else:raw,trace=N.native_rollout(a,rec,policy,seed,family)
                N.store_route(out,rec,policy,seed,plan_id,raw,trace,family,'Raw')
            if refined is None:
                update(current_stage='Refined')
                trace=N.load_trace(out,rec,policy,seed,plan_id,family,'Raw')
                refined,rtrace,audit,segments=N.refine_route(a,raw,trace,family)
                N.store_route(out,rec,policy,seed,plan_id,refined,rtrace,family,'Refined',audit,segments)
        return [raw,refined]
    try:
        require(verify_package()==plan['package_id'],'Source freeze differs after launch')
        update();rr=N.records()
        from original_selector_gate import frozen_gate_records,compare_historical,GateMismatch
        tasks=frozen_gate_records(rr,csv_read(PACKAGE/'frozen_selectors/provenance/historical_selectors.csv'))
        require(len(tasks)==16,'Historical gate count differs')
        gate_rows=[];gate_checks=[]
        for i,t in enumerate(tasks,1):
            update(phase='reference_gate',map_index=i,phase_maps=16)
            pp=pair(t['record'],t['mask_family'],t['policy'],t['rule_run_seed'])
            gate_rows.extend(pp)
            for row in pp:
                try:gate_checks.extend(compare_historical(row,t['reference_rows'][row['stage']]))
                except GateMismatch as exc:
                    gate_checks.extend(exc.checks);csv_write(out/'reference_gate_checks.csv',gate_checks);raise
            csv_write(out/'reference_gate_checks.csv',gate_checks);csv_write(out/'reference_gate_per_run.csv',gate_rows)
        write(out/'reference_gate.json',dict(state='passed',maps=4,routes=16,stage_rows=32,at=now(),plan_id=plan_id))
        update(native_reference_gate='passed')
        print('[REFERENCE PASS] Original Strict/Relaxed selectors Raw/Refined on four fixed maps.',flush=True)
        refs={r['map_id']:r for r in csv_read(PACKAGE/'provenance/independent_ratio_strict_synthetic720_raw_per_map.csv')}
        phases=list(EXISTING_PHASES)+['strict_replication','relaxed_replication'];new_rr=None
        for phase in phases:
            family,scope=phase.split('_',1);is_new=scope=='replication'
            if is_new:
                update(phase=phase)
                wait_ready(root,observe,new900=True)
                if new_rr is None:new_rr=new_records(root)
                selected=new_rr
            else:_,selected=N.phase_records(rr,phase)
            update(state='running',phase=phase,phase_maps=len(selected),completed_maps_phase=0)
            print('[PHASE]',phase,len(selected),'maps',flush=True)
            for index,rec in enumerate(selected,1):
                update(map_index=index,map_id=rec['map_id'])
                pp=pair(rec,family,new=is_new);rows.extend(pp)
                if family=='strict' and rec['map_id'] in refs:
                    quality=record_independent_check(out,pp[0],refs[rec['map_id']],checks)
                    update(independent_reference=quality)
                update(completed_maps_phase=index,completed_stage_rows=len(rows))
                if index==1 or index%25==0 or index==len(selected):
                    export_rows(out,rows);upload_safely(out)
                    print('[MAP]',phase,str(index)+'/'+str(len(selected)),flush=True)
            completed.append(phase);update(completed_phases=completed)
            export_rows(out,rows);export_routes(out,rows,plan_id)
            from analyze_ratio import summarize
            with cpu_turn(root,observe,new900=is_new):summarize(root,out,rows,root/NEW_OUT,completed)
            if phase==EXISTING_PHASES[-1]:
                require(len(rows)==5600 and len(checks)==720*9,'Existing1400 counts/gate differ')
                quality=reference_quality(checks)
                write(out/'existing_complete.json',dict(state='completed' if quality['verified'] else 'completed_with_reference_mismatch',
                    route_evaluation_complete=True,at=now(),unique_maps=1400,stage_rows=5600,
                    independent_strict_synthetic720_matched=quality['verified'],independent_reference=quality,plan_id=plan_id))
            upload_safely(out);print('[PHASE DONE]',phase,flush=True)
        require(len(rows)==9200,'Final ratio count differs')
        quality=reference_quality(checks)
        final_state='completed' if quality['verified'] else 'completed_with_reference_mismatch'
        write(out/'new900_complete.json',dict(state=final_state,route_evaluation_complete=True,at=now(),
            unique_maps=900,stage_rows=3600,independent_reference=quality,plan_id=plan_id))
        update(state=final_state,route_evaluation_complete=True,independent_reference=quality,phase=None,finished_at=now());upload_safely(out)
        label='[DONE]' if quality['verified'] else '[DONE WITH REFERENCE MISMATCH]'
        print(label,'ratio Strict/Relaxed Raw/Refined: existing1400 + new900. Upload:',out/'NEXT_UPLOAD.zip',flush=True)
    except BaseException as e:
        update(state='stopped',error_type=type(e).__name__,error=str(e),finished_at=now())
        write(out/'error.json',dict(error_type=type(e).__name__,error=str(e),traceback=traceback.format_exc(),at=now()))
        try:export_rows(out,rows);csv_write(out/'independent_ratio_comparison.csv',checks)
        except Exception as secondary:print('[REPORT SKIPPED]',str(secondary),flush=True)
        upload_safely(out);print('[STOP]',type(e).__name__,str(e),flush=True);raise

def supervise(root,fd,launch_id):
    root=Path(root).resolve();out=root/OUT
    actual=os.fstat(fd);expected=os.stat(out/'.queue.lock',follow_symlinks=False)
    require((actual.st_dev,actual.st_ino)==(expected.st_dev,expected.st_ino),'Inherited own lock identity differs')
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    with os.fdopen(fd,'r+'):
        try:os.nice(10)
        except OSError:pass
        run(root,read(out/'plan.json'),launch_id)

def require_no_prior_ratio_work(root):
    """Do not silently repeat a v1 run in the new v1.1 output directory.

    A preflight-only v1 folder is allowed. Prior files/locks are read-only;
    there is no signalling, cache migration, or recursive experiment scan.
    """
    from mask_cpu_gate import probe_existing_lock
    root=Path(root).resolve();prior=root/'exp_RATIO_CONTROLS_CPU_v1'
    if not prior.exists():return
    require(prior.is_dir() and not prior.is_symlink(),'Prior ratio v1 output is not a readable real directory.')
    observed=probe_existing_lock(prior/'.queue.lock')
    require(observed['state'] in ('missing','released'),
            'Prior ratio v1 queue lock is held or unreadable; v1.1 did not start.')
    for filename,pidkey in (('launch.json','pid'),('status.json','queue_pid')):
        path=prior/filename
        if not path.exists():continue
        value=read(path)
        require(isinstance(value,dict),'Prior ratio v1 process record is unreadable: '+str(path))
        require(not str(value.get('state','')).startswith('completed'),
                'Prior ratio v1 completion exists; no automatic rerun or migration.')
        pid=value.get(pidkey)
        if pid is None:continue
        require(isinstance(pid,int) and pid>0,'Prior ratio v1 process identity is invalid.')
        process=Path('/proc')/str(pid)
        try:
            args=(process/'cmdline').read_bytes().decode(errors='replace').split('\0')
            scripts=[arg for arg in args if Path(arg).name=='run_ratio.py']
            if scripts:
                cwd=(process/'cwd').resolve()
                active=any((Path(script) if Path(script).is_absolute() else cwd/script).resolve()
                           ==root/'ratio_controls_cpu_v1'/'run_ratio.py' for script in scripts)
                require(not active,'Prior ratio v1 process remains active; v1.1 did not start.')
        except FileNotFoundError:pass
        except OSError as exc:
            raise RuntimeError('Cannot safely inspect prior ratio v1 process: '+str(exc)) from exc
    for name in ('reference_gate.json','reference_gate_checks.csv','reference_gate_per_run.csv',
                 'raw_per_run.csv','refined_per_run.csv','existing_complete.json','new900_complete.json',
                 'ratio_routes.csv.gz','ratio_routes_manifest.json'):
        require(not (prior/name).exists(),'Prior ratio v1 evaluation artifact exists; no automatic rerun or migration: '+str(prior/name))
    routes=prior/'routes'
    require(not routes.is_symlink(),'Prior ratio v1 route directory is a symlink.')
    if routes.exists():
        require(routes.is_dir(),'Prior ratio v1 route location is not a directory.')
        def unreadable(error):raise RuntimeError('Cannot inspect prior ratio v1 route markers: '+str(error))
        for folder,dirs,files in os.walk(routes,followlinks=False,onerror=unreadable):
            require(not any((Path(folder)/name).is_symlink() for name in dirs),
                    'Prior ratio v1 route marker contains a symlink directory.')
            require(not files,'Prior ratio v1 route cache exists; no automatic rerun or migration: '+str(folder))

def launch(root):
    root=Path(root).resolve();require_no_prior_ratio_work(root)
    out=root/OUT;require(not out.is_symlink(),'Output symlink refused');out.mkdir(exist_ok=True)
    fd=lock_open(out/'.queue.lock')
    try:
        try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:print('[ALREADY RUNNING] Use STATUS.sh; existing evaluator preserved.');return
        out,plan=check(root)
        launch_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+str(os.getpid())
        console=out/('console_'+launch_id+'.log')
        with console.open('xb',buffering=0) as log:
            child=subprocess.Popen([sys.executable,str(PACKAGE/'run_ratio.py'),'--suite-root',str(root),'--supervise',
                '--queue-fd',str(fd),'--launch-id',launch_id],cwd=str(PACKAGE),env=os.environ.copy(),
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(fd,))
        write(out/'launch.json',dict(launch_id=launch_id,pid=child.pid,console=str(console),at=now()))
        print('[QUEUED] ratio CPU evaluator PID:',child.pid,flush=True)
        print('CPU 1 thread; wait selectors, yield to active B CPU work, no B-training/JLS completion dependency; new900 after primary receipt.',flush=True)
        print('Console:',console,flush=True);print('Next upload:',out/'NEXT_UPLOAD.zip',flush=True)
    finally:os.close(fd)

def show(root):
    out=Path(root)/OUT
    print(json.dumps(read(out/'status.json'),ensure_ascii=False,indent=2) if (out/'status.json').is_file() else 'Not started.')
    print('Prior:',json.dumps(prior_gate(root),ensure_ascii=False))
    print('New900:',json.dumps(new900_gate(root),ensure_ascii=False))
    print('Upload:',out/'NEXT_UPLOAD.zip')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--suite-root',default=str(PACKAGE.parent))
    for flag in ('check','start','status','supervise'):p.add_argument('--'+flag,action='store_true')
    p.add_argument('--queue-fd',type=int);p.add_argument('--launch-id');a=p.parse_args()
    if a.check:check(a.suite_root)
    elif a.start:launch(a.suite_root)
    elif a.status:show(a.suite_root)
    elif a.supervise:
        require(a.queue_fd is not None and a.launch_id,'Missing inherited lock/launch identity')
        supervise(a.suite_root,a.queue_fd,a.launch_id)
    else:p.error('Choose --check/--start/--status')
