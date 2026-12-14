#!/usr/bin/env python3
"""Published [13] model evaluation: existing Test1220 + Validation180, then New900 after primary receipt."""
from __future__ import annotations
import argparse,fcntl,gzip,os,subprocess,sys,time,traceback
from pathlib import Path
from common import *
from cpu_gate import prior_gate,new900_gate,wait_ready,cpu_turn
from published_runtime import N,load_policy,selftest_policy,native_rollout,refine_rollout,compare_reference
import numpy as np
EXISTING_PHASES=('strict_synthetic_test','strict_osm_test','strict_validation')
MODEL=PACKAGE/'models/ppo_grid_model.zip'

def existing_records():
    return N.records()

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
        require(int(rec['active_cells'])==int(exp['active_cells']),'New900 active count differs')
        path=Path(rec['path']).resolve();require(path.parent==(folder/'maps').resolve() and path.name==rec['name'],'New900 map path differs')
        N.validate_map(rec)
    return sorted(rr,key=lambda r:r['map_id'])

def load_records(suite_root,scope='test',verify=True):
    require(scope in ('test','validation','existing','new900'),'Unknown scope')
    if scope=='new900':return new_records(suite_root)
    rr=existing_records()
    if scope!='existing':rr=[r for r in rr if r['split']==scope]
    if verify:
        for r in rr:N.validate_map(r)
    return rr

def check(root):
    root=Path(root).resolve();require(root.is_dir(),'Suite root missing');out=root/OUT
    require(not out.is_symlink(),'Output symlink refused');out.mkdir(exist_ok=True)
    package_id=verify_package();N.verify_sources();rr=load_records(root,'existing')
    refs=csv_read(PACKAGE/'reference/published_synthetic900_raw.csv')
    require(len(refs)==900 and {r['map_id'] for r in refs}=={r['map_id'] for r in rr if r['source']=='synthetic'},'Published reference900 identity differs')
    for r in refs:
        rec=next(x for x in rr if x['map_id']==r['map_id'])
        require(all(rec[k]==r[k] for k in ('split','pattern','tier')),'Reference cohort differs')
        require(int(rec['active_cells'])==int(r['N']) and int(rec['max_steps'])==int(r['H']),'Reference N/H differs')
    model_test=selftest_policy(MODEL)
    result=dict(state='passed',at=now(),package_id=package_id,maps=1400,route_evaluations=0,model=model_test,
                gpu_use='none',cpu_threads=1,new900='not read until PRIMARY_COMPLETE',addendum3_sha256=ADDENDUM3_SHA)
    write(out/'preflight.json',result)
    plan=dict(version=VERSION,package_id=package_id,suite_root=str(root),condition='P0',model_sha256=MODEL_SHA,
              existing_phases=list(EXISTING_PHASES),new_phases=['strict_replication'],stages=['Raw','Refined'],
              physics=N.PHYSICS,raw_primary=True,candidate_pool_unchanged=True,cpu_threads=1,gpu_use='none',
              addendum3_sha256=ADDENDUM3_SHA,reference_tolerance_sec=1e-6,
              reference_scope='old SyntheticTest720 plus Validation180; all actions must match',
              old_test_is_exploratory=True,prior_gate='selectors_completed_and_active_B_CPU_absent',
              new900_gate='PRIMARY_COMPLETE with exact protocol/manifest',shared_map_lock='exp_DEC01_CPU_COORDINATION_v1/.cpu.lock')
    plan['plan_id']=digest(plan)
    if (out/'plan.json').exists():require(read(out/'plan.json')==plan,'Existing output belongs to another frozen plan')
    else:write(out/'plan.json',plan)
    upload_safely(out);print('[CHECK PASS] Existing1400 identities + model numerical gate; no routes/new900 evaluation.',flush=True)
    return out,plan

def export_rows(out,rows):
    csv_write(out/'raw_per_run.csv',[r for r in rows if r['stage']=='Raw'])
    csv_write(out/'refined_per_run.csv',[r for r in rows if r['stage']=='Refined'])
    summary=[]
    for source,split in sorted({(r['source'],r['split']) for r in rows}):
        for stage in ('Raw','Refined'):
            rr=[r for r in rows if (r['source'],r['split'],r['stage'])==(source,split,stage)]
            if not rr:continue
            summary.append(dict(condition='P0',source=source,split=split,stage=stage,maps=len(rr),success=sum(r['is_success'] for r in rr),
                exploratory=split!='replication',**{k:float(np.mean([r[k] for r in rr])) for k in ('Tdagger_sec','Ltilde_sec','Jdagger_sec','steps','turns','coverage_pct')}))
    csv_write(out/'summary.csv',summary)

def export_routes(out,rows,plan_id):
    target=out/'published_routes.csv.gz';temp=target.with_name(target.name+'.writing.'+str(os.getpid()))
    fields=['split','source','map_id','map_sha256','condition','method','stage','train_seed','seed','model_sha256',
            'start_r','start_c','start_heading','is_success','n_actions','actions','T_sec','Lw_sec','Tdagger_sec','Ltilde_sec','max_steps','initial_pair_id']
    with gzip.open(temp,'wt',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for row in rows:
            trace=N.load_trace(out,row,'P0',0,plan_id,'strict',row['stage']);a=np.asarray(trace['actions'])
            require(len(a)==int(row['steps']) and np.isin(a,[0,1,2,3]).all(),'Invalid stored export actions')
            rr={k:row.get(k) for k in fields};rr.update(n_actions=len(a),actions=''.join(map(str,a.astype(int))));writer.writerow(rr)
    os.replace(temp,target)
    write(out/'published_routes_manifest.json',dict(at=now(),path=target.name,sha256=sha(target),rows=len(rows),
          action_convention='0 U, 1 R, 2 D, 3 L',raw_primary=True,model_sha256=MODEL_SHA,selection_portfolio_member=False))

def commit_phase(out,phase,rows,plan_id):
    rr=[r for r in rows if ((r['split']=='replication') if phase=='strict_replication' else
        (r['split']=='validation') if phase=='strict_validation' else
        (r['split']=='test' and r['source']==('synthetic' if phase=='strict_synthetic_test' else 'osm')))]
    expected={'strict_synthetic_test':720,'strict_osm_test':500,'strict_validation':180,'strict_replication':900}[phase]
    require(len(rr)==expected*2 and len({r['map_id'] for r in rr})==expected,'Phase snapshot count mismatch')
    require(len({(r['map_id'],r['stage']) for r in rr})==len(rr),'Duplicate phase map/stage')
    folder=out/'per_phase';folder.mkdir(exist_ok=True);path=folder/(phase+'.csv');csv_write(path,rr)
    receipts=out/'completed_phases';receipts.mkdir(exist_ok=True)
    write(receipts/(phase+'.json'),dict(state='completed',phase=phase,maps=expected,stage_rows=len(rr),
        csv_path='per_phase/'+path.name,csv_sha256=sha(path),plan_id=plan_id,model_sha256=MODEL_SHA,at=now()))

def run(root,plan,launch_id):
    root=Path(root);out=root/OUT;plan_id=plan['plan_id'];rows=[];checks=[];completed=[];last=[None,0.]
    status=dict(version=VERSION,launch_id=launch_id,queue_pid=os.getpid(),state='running',phase='reference_gate',
                completed_phases=[],completed_stage_rows=0,expected_existing_unique_maps=1400,expected_new_unique_maps=900,
                expected_final_stage_rows=4600,cpu_threads=1,gpu_use='none',started_at=now(),exclusive_cpu_reservation=False,
                native_reference_gate='pending',model_sha256=MODEL_SHA)
    def update(**kw):
        status.update(kw);status['updated_at']=now();write(out/'status.json',status)
    def observe(gate):
        update(state='running' if gate['state']=='ready' else 'waiting_cpu',cpu_gate=gate)
        message=(gate['state'],gate.get('reason'))
        if message!=last[0]:print('[CPU]',*message,flush=True);last[0]=message
        if time.monotonic()-last[1]>600:upload_safely(out);last[1]=time.monotonic()
    model=None
    def pair(rec,policy='P0',seed=0,new=False):
        nonlocal model
        raw=N.cached_route(out,rec,policy,seed,plan_id,'strict','Raw');refined=N.cached_route(out,rec,policy,seed,plan_id,'strict','Refined')
        if raw is not None and refined is not None:return [raw,refined]
        with cpu_turn(root,observe,new900=new):
            arr=N.validate_map(rec);update(state='running',map_id=rec['map_id'],current_stage='Raw',policy=policy)
            if raw is None:
                if policy=='P0':
                    if model is None:model=load_policy(MODEL)
                    raw,trace=native_rollout(arr,rec,model)
                else:raw,trace=N.native_rollout(arr,rec,policy,seed,'strict')
                N.store_route(out,rec,policy,seed,plan_id,raw,trace,'strict','Raw')
            if refined is None:
                update(current_stage='Refined');trace=N.load_trace(out,rec,policy,seed,plan_id,'strict','Raw')
                refined,rtrace,audit,segments=refine_rollout(arr,raw,trace)
                N.store_route(out,rec,policy,seed,plan_id,refined,rtrace,'strict','Refined',audit,segments)
        return [raw,refined]
    try:
        require(verify_package()==plan['package_id'],'Package changed after launch');update();rr=existing_records()
        from original_selector_gate import frozen_gate_records,compare_historical,GateMismatch
        tasks=[t for t in frozen_gate_records(rr,csv_read(PACKAGE/'frozen_selectors/provenance/historical_selectors.csv')) if t['mask_family']=='strict']
        require(len(tasks)==8,'Historical Strict gate count differs');gate_rows=[];gate_checks=[]
        for index,t in enumerate(tasks,1):
            update(phase='reference_gate',map_index=index,phase_maps=8)
            pp=pair(t['record'],t['policy'],t['rule_run_seed']);gate_rows.extend(pp)
            for row in pp:
                try:gate_checks.extend(compare_historical(row,t['reference_rows'][row['stage']]))
                except GateMismatch as exc:gate_checks.extend(exc.checks);csv_write(out/'reference_gate_checks.csv',gate_checks);raise
            csv_write(out/'reference_gate_checks.csv',gate_checks);csv_write(out/'reference_gate_per_run.csv',gate_rows)
        write(out/'reference_gate.json',dict(state='passed',maps=4,routes=8,stage_rows=16,at=now(),plan_id=plan_id));update(native_reference_gate='passed')
        print('[REFERENCE PASS] Original Strict selectors Raw/Refined on four fixed maps.',flush=True)
        refs={r['map_id']:r for r in csv_read(PACKAGE/'reference/published_synthetic900_raw.csv')}
        for phase in list(EXISTING_PHASES)+['strict_replication']:
            new=phase=='strict_replication';update(phase=phase)
            if new:
                wait_ready(root,observe,new900=True);selected=new_records(root)
            else:_,selected=N.phase_records(rr,phase)
            update(state='running',phase_maps=len(selected),completed_maps_phase=0)
            print('[PHASE]',phase,len(selected),'maps',flush=True)
            for index,rec in enumerate(selected,1):
                update(map_index=index,map_id=rec['map_id']);pp=pair(rec,new=new);rows.extend(pp)
                if rec['map_id'] in refs:
                    trace=N.load_trace(out,rec,'P0',0,plan_id,'strict','Raw');arr=N.validate_map(rec)
                    cc=compare_reference(pp[0],trace,refs[rec['map_id']],arr);checks.extend(cc)
                    if not all(c['matched'] for c in cc):
                        csv_write(out/'published_reference_checks.csv',checks);raise RuntimeError('Published policy native replay mismatch: '+rec['map_id'])
                update(completed_maps_phase=index,completed_stage_rows=len(rows),published_reference_checked_maps=len(checks)//12)
                if index==1 or index%25==0 or index==len(selected):
                    export_rows(out,rows);csv_write(out/'published_reference_checks.csv',checks);upload_safely(out)
                    print('[MAP]',phase,str(index)+'/'+str(len(selected)),flush=True)
            commit_phase(out,phase,rows,plan_id)
            completed.append(phase);update(completed_phases=completed);export_rows(out,rows);export_routes(out,rows,plan_id)
            if phase=='strict_osm_test':
                write(out/'test_complete.json',dict(state='completed',at=now(),maps=1220,stage_rows=2440,plan_id=plan_id))
            if phase==EXISTING_PHASES[-1]:
                require(len(rows)==2800 and len(checks)==900*12,'Existing counts/reference differ')
                write(out/'existing_complete.json',dict(state='completed',at=now(),unique_maps=1400,stage_rows=2800,reference_maps=900,plan_id=plan_id))
            upload_safely(out);print('[PHASE DONE]',phase,flush=True)
        require(len(rows)==4600,'Final row count differs')
        write(out/'new900_complete.json',dict(state='completed',at=now(),maps=900,stage_rows=1800,plan_id=plan_id,addendum3_sha256=ADDENDUM3_SHA))
        update(state='completed',phase=None,finished_at=now());upload_safely(out)
        print('[DONE] P0 Raw/Refined existing1400 + new900. Upload:',out/'NEXT_UPLOAD.zip',flush=True)
    except BaseException as exc:
        update(state='stopped',error_type=type(exc).__name__,error=str(exc),finished_at=now())
        write(out/'error.json',dict(error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc(),at=now()))
        try:export_rows(out,rows);csv_write(out/'published_reference_checks.csv',checks)
        except Exception as secondary:print('[REPORT SKIPPED]',str(secondary),flush=True)
        upload_safely(out);print('[STOP]',type(exc).__name__,str(exc),flush=True);raise

def launch(root):
    root=Path(root).resolve();out=root/OUT;require(not out.is_symlink(),'Output symlink refused');out.mkdir(exist_ok=True)
    fd=lock_open(out/'.queue.lock')
    try:
        try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:print('[ALREADY RUNNING] Existing P0 evaluator preserved.');return
        out,plan=check(root);launch_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+str(os.getpid());console=out/('console_'+launch_id+'.log')
        with console.open('xb',buffering=0) as log:
            child=subprocess.Popen([sys.executable,str(PACKAGE/'run_published.py'),'--suite-root',str(root),'--supervise','--queue-fd',str(fd),'--launch-id',launch_id],
                cwd=str(PACKAGE),env=os.environ.copy(),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(fd,))
        write(out/'launch.json',dict(launch_id=launch_id,pid=child.pid,console=str(console),at=now()))
        print('[QUEUED] P0 CPU evaluator PID:',child.pid,flush=True);print('Console:',console,flush=True)
        print('CPU1; Test1220 then Validation180; new900 after PRIMARY_COMPLETE. No GPU or learning.',flush=True)
        print('Next upload:',out/'NEXT_UPLOAD.zip',flush=True)
    finally:os.close(fd)

def supervise(root,fd,launch_id):
    root=Path(root).resolve();out=root/OUT;actual=os.fstat(fd);expected=os.stat(out/'.queue.lock',follow_symlinks=False)
    require((actual.st_dev,actual.st_ino)==(expected.st_dev,expected.st_ino),'Inherited queue-lock identity differs')
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    with os.fdopen(fd,'r+'):
        try:os.nice(10)
        except OSError:pass
        run(root,read(out/'plan.json'),launch_id)

def show(root):
    out=Path(root)/OUT;print(json.dumps(read(out/'status.json'),ensure_ascii=False,indent=2) if (out/'status.json').is_file() else 'Not started.')
    print('Prior:',json.dumps(prior_gate(root),ensure_ascii=False));print('New900:',json.dumps(new900_gate(root),ensure_ascii=False));print('Upload:',out/'NEXT_UPLOAD.zip')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--suite-root',default=str(PACKAGE.parent))
    for flag in ('check','start','status','supervise'):parser.add_argument('--'+flag,action='store_true')
    parser.add_argument('--queue-fd',type=int);parser.add_argument('--launch-id');args=parser.parse_args()
    if args.check:check(args.suite_root)
    elif args.start:launch(args.suite_root)
    elif args.status:show(args.suite_root)
    elif args.supervise:
        require(args.queue_fd is not None and args.launch_id,'Missing queue identity');supervise(args.suite_root,args.queue_fd,args.launch_id)
    else:parser.error('Choose --check/--start/--status')
