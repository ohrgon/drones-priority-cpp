#!/usr/bin/env python3
"""Frozen Table 18 selectors: native Raw/Refined replay with no training."""
from __future__ import annotations
import csv
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
import zipfile
from functools import lru_cache

os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['PYTHONDONTWRITEBYTECODE']='1'
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
sys.dont_write_bytecode=True
PACKAGE=Path(__file__).resolve().parent
sys.path.insert(0,str(PACKAGE/'vendor'))
import numpy as np
from core_ch4 import ExperimentCore, ExperimentEnvConfig
from coverage_core import validate_priority_map
from policy_rules import PLAN, choose
from mask_cpu_gate import wait_until_ready
from eval_refinement import refine_route, original_refiner, verify_sources
from relaxed_adapter import load_runtime, audited_step

VERSION='selector_controls_cpu_v2_20261130'
OUT='exp_SELECTORS_CPU_v2'
PHYSICS=dict(grid_size=50,cell_size_m=16.,v_straight=11.462,v_turn=5.670,
    step_budget_factor=5.,history_alpha=.96,initialization='priority_mass',mask_mode='progress')
PHASES=('strict_validation','strict_osm_test','strict_synthetic_test',
        'relaxed_validation','relaxed_osm_test','relaxed_synthetic_test')
PHASE_COUNTS={family+'_'+split:n for family in ('strict','relaxed')
    for split,n in (('validation',180),('osm_test',500),('synthetic_test',720))}
RELAXED_PLAN=(('priority_visited',(0,)),('unvisited_first_heading',(0,)))
TIME_TOL=2e-6

def rules_for(family):
    require(family in ('strict','relaxed'),'Unexpected selector family.')
    return PLAN if family=='strict' else RELAXED_PLAN

@lru_cache(maxsize=1)
def relaxed_runtime():
    return load_runtime(PACKAGE/'refinement_native/relaxed',
                        PACKAGE/'refinement_original/ch5_vendor/test8_original.py')

def require(ok,message):
    if not ok: raise RuntimeError(message)

def now(): return datetime.now(timezone.utc).isoformat()
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(obj): return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def read_json(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def safe(x):
    if isinstance(x,dict): return {str(k):safe(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)): return [safe(v) for v in x]
    if isinstance(x,np.generic): return safe(x.item())
    if isinstance(x,np.ndarray): return safe(x.tolist())
    if isinstance(x,float) and not math.isfinite(x): return None
    return x

def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    require(not path.is_symlink(),'Symlink output refused: '+str(path))
    tmp=path.with_name(path.name+'.writing.'+str(os.getpid()))
    with tmp.open('x',encoding='utf-8') as f:
        json.dump(safe(value),f,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
    os.replace(tmp,path)

def csv_read(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def csv_write(path,rows):
    if not rows:return
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    require(not path.is_symlink(),'Symlink output refused.')
    fields=sorted({key for r in rows for key in r})
    tmp=path.with_name(path.name+'.writing.'+str(os.getpid()))
    with tmp.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for row in rows:
            row=safe(row)
            w.writerow({k:json.dumps(v,sort_keys=True) if isinstance(v,(dict,list)) else v for k,v in row.items()})
    os.replace(tmp,path)

def verify_package():
    expected=read_json(PACKAGE/'PACKAGE_SHA256.json')['files']
    actual={p.relative_to(PACKAGE).as_posix():sha(p) for p in PACKAGE.rglob('*')
        if p.is_file() and p.name!='PACKAGE_SHA256.json' and '__pycache__' not in p.parts and '.pyc'!=p.suffix}
    require(actual==expected,'Package differs from frozen manifest; preserve it and inspect.')
    require(Path(sys.modules['core_ch4'].__file__).resolve()==PACKAGE/'vendor/core_ch4.py','Unexpected simulator import.')
    return actual

def array_hash(a):
    a=np.ascontiguousarray(a,dtype=np.uint8)
    return hashlib.sha256(np.asarray(a.shape,dtype='<i8').tobytes()+a.tobytes()).hexdigest()

def records():
    manifest=csv_read(PACKAGE/'provenance/evaluation_manifest1400.csv')
    refs={r['map_id']:r for r in csv_read(PACKAGE/'provenance/original_identity1400.csv')}
    require(len(manifest)==len(refs)==1400 and len({r['map_id'] for r in manifest})==1400,'Expected 1,400 unique maps.')
    require(Counter((r['source'],r['split']) for r in manifest)=={('synthetic','validation'):180,('synthetic','test'):720,('osm','test'):500},'Split counts changed.')
    result=[]
    for r in manifest:
        ref=refs[r['map_id']]
        require(r['sha256']==ref['map_sha256'],'Manifest/reference hash mismatch.')
        require(all(r[k]==ref[k] for k in ('source','split','pattern','tier','active_cells')),'Manifest/reference metadata mismatch.')
        result.append({**ref,'path':r['path']})
    return sorted(result,key=lambda r:r['map_id'])

def validate_map(rec):
    a=validate_priority_map(np.load(rec['path'],allow_pickle=False),50,min_active=2)
    require(array_hash(a)==rec['map_sha256'],'Map hash mismatch: '+rec['map_id'])
    require(int(np.count_nonzero(a))==int(rec['active_cells']),'Target count mismatch.')
    initial=int(hashlib.sha256(json.dumps(('initial',rec['map_sha256'],'priority_mass',0,20260907),sort_keys=True,default=str).encode()).hexdigest()[:8],16)
    core=ExperimentCore(ExperimentEnvConfig(**PHYSICS));core.reset(a,seed=initial)
    pair=hashlib.sha256(json.dumps([rec['map_sha256'],'priority_mass',0,20260907,core.start_pos,core.start_heading],sort_keys=True).encode()).hexdigest()
    require(pair==rec['initial_pair_id'] and list(core.start_pos)==[int(rec['start_r']),int(rec['start_c'])]
        and core.start_heading==int(rec['start_heading']),'MAIN initial-condition mismatch: '+rec['map_id'])
    require(core.max_steps==int(rec['max_steps']),'H mismatch.')
    require(abs(core.time_straight_sec-float(rec['time_straight_sec']))<1e-12 and abs(core.time_turn_sec-float(rec['time_turn_sec']))<1e-12,'Motion model mismatch.')
    return a

def preflight(root):
    root=Path(root).resolve();require(root.is_dir(),'Suite root missing.')
    out=root/OUT;require(not out.is_symlink(),'Output is symlink.');out.mkdir(exist_ok=True)
    hashes=verify_package();verify_sources();rr=records();started=time.monotonic()
    for rec in rr:validate_map(rec)
    result=dict(state='passed',version=VERSION,checked_at=now(),maps=1400,
        split_counts={'validation':180,'synthetic_test':720,'osm_test':500},
        package_identity=digest(hashes),array_hashes_and_initial_conditions='all_matched',
        train_arrays_read=0,model_checkpoints_loaded=0,gpu_use='none',elapsed_sec=time.monotonic()-started)
    write_json(out/'preflight.json',result)
    print('[CHECK PASS] Validation180 + Synthetic720 + OSM500 hashes and MAIN initial conditions; no route evaluation yet.',flush=True)
    return result

def native_rollout(a,rec,policy,run_seed,family='strict'):
    require(family in ('strict','relaxed'),'Unexpected mask family.')
    core=(ExperimentCore(ExperimentEnvConfig(**PHYSICS)) if family=='strict'
          else relaxed_runtime().make_core())
    core.reset(a,start=(int(rec['start_r']),int(rec['start_c'])),heading=int(rec['start_heading']),seed=42,map_name=rec['map_id'])
    if policy=='original_random':
        rng=np.random.default_rng(original_refiner().V.stable_seed(42,rec['map_sha256'],'random',0))
    else:rng=np.random.default_rng(run_seed)
    actions=[];multi=0;greedy_checks=0
    started=time.perf_counter()
    while not (core._done or core.complete_at_reset):
        mask,phase=core.mask_details();multi+=int(np.count_nonzero(mask)>1)
        if policy=='original_random':action=int(rng.choice(4,p=np.asarray(mask,dtype=float)/np.count_nonzero(mask)))
        elif policy=='original_priority_greedy':action=int(original_refiner().V.priority_action(core,mask))
        elif family=='strict':action=choose(core,mask,phase,int(core.heading),policy,rng)
        else:action=relaxed_runtime().choose(core,mask,policy)
        require(action in range(4) and bool(mask[action]),'Rule selected masked action.')
        if policy=='straight':
            require(action==core.greedy_action(),'Straight/native immediate-greedy mismatch.');greedy_checks+=1
        if family=='relaxed':audited_step(core,int(action))
        else:core.step(int(action))
        actions.append(int(action))
        require(len(actions)<=int(rec['max_steps']),'Action limit overrun.')
    core.assert_consistent();info=core.info(final=True)
    require(int(info['invalid_action_count'])==0,'Masked rule attempted invalid action.')
    require(core.max_steps==int(rec['max_steps']),'Runtime H differs.')
    active=core.active_mask;times=core.first_visit_time[active];w=core.weight_map[active].astype(float)
    visited=np.isfinite(times);Z=float(core.max_steps)*core.time_turn_sec
    success=bool(visited.all());elapsed=float(core.elapsed_time_sec)
    mass=float(w.sum());vsum=float(np.dot(w[visited],times[visited]));remaining=float(w[~visited].sum())
    L=(vsum+Z*remaining)/mass;T=elapsed if success else Z
    require(success==bool(info['is_success']),'Coverage/success mismatch.')
    if success:require(abs(L-float(info['priority_weighted_first_visit_latency_sec']))<TIME_TOL,'Latency identity failed.')
    require(abs(L-(float(info['censored_weighted_waiting_time_sec'])+(Z-elapsed)*remaining/mass))<TIME_TOL,'Failure-inclusive latency reconstruction differs.')
    row={k:rec[k] for k in ('map_id','map_sha256','source','split','pattern','tier','initial_pair_id')}
    row.update({k:int(rec[k]) for k in ('start_r','start_c','start_heading','active_cells','max_steps')})
    row.update(policy=policy,rule_run_seed=run_seed,is_success=int(success),
        mask_family=family,family=family,effective_B=0 if family=='strict' else 6,
        mask_mode='progress' if family=='strict' else 'relaxed',
        stage='Raw',refinement_applied=False,optimizer_updates=0,model_checkpoints_loaded=0,
        policy_kind='random_within_mask' if policy in ('random','straight_rand','original_random') else 'deterministic_rule',
        time_straight_sec=core.time_straight_sec,time_turn_sec=core.time_turn_sec,
        T_sec=elapsed if success else None,Lw_sec=L if success else None,J_sec=.5*(elapsed+L) if success else None,
        Tdagger_sec=T,Ltilde_sec=L,Jdagger_sec=.5*(T+L),Z_sec=Z,Ltilde_over_Z=L/Z,
        elapsed_prefix_sec=elapsed,covered_priority_ratio=1-remaining/mass,
        censored_weighted_waiting_time_sec=float(info['censored_weighted_waiting_time_sec']),
        weighted_visited_time_sum=vsum,unvisited_priority_mass=remaining,total_priority_mass=mass,
        steps=len(actions),turns=int(info['turn_count']),invalid_actions=0,
        first_visit_count=int(info['first_visit_count']),
        coverage_pct=float(info['coverage_pct']),choice_steps=multi,choice_fraction=multi/max(1,len(actions)),
        native_greedy_checks=greedy_checks,raw_native_termination_reason=info['termination_reason'],
        evaluation_stop_kind='complete' if success else 'external_action_cap',
        evaluation_seed=42,initial_seed=20260907,
        rollout_wall_sec_instrumented=time.perf_counter()-started,numpy_version=np.__version__)
    for k in ('revisit_steps','zero_transit_steps','oscillation_steps','nonprogress_steps','mask_k1_count','mask_k2_count','mask_k3_count','mask_k4_count'):
        row[k]=int(info[k])
    require(success or len(actions)==core.max_steps,'Incomplete before external cap.')
    trace=dict(actions=np.asarray(actions,dtype=np.uint8),first_visit_time_sec=core.first_visit_time.copy())
    return row,trace

def route_cache(out,rec,policy,seed,plan_id,family='strict',stage='Raw'):
    key=hashlib.sha256(rec['map_id'].encode()).hexdigest()[:24]
    folder=out/'routes'/family/key;name=policy+'_seed'+str(seed)+'_'+stage
    return folder,folder/(name+'.json'),folder/(name+'.npz'),dict(plan_id=plan_id,map_id=rec['map_id'],map_sha256=rec['map_sha256'],initial_pair_id=rec['initial_pair_id'],policy=policy,rule_run_seed=seed,mask_family=family,stage=stage)

def cached_route(out,rec,policy,seed,plan_id,family='strict',stage='Raw'):
    _,receipt,trace,identity=route_cache(out,rec,policy,seed,plan_id,family,stage)
    if not receipt.is_file():return None
    old=read_json(receipt)
    require(old['identity']==identity and digest(old['row'])==old['row_sha256'],'Cached row identity/hash changed.')
    require(trace.is_file() and sha(trace)==old['trace_sha256'],'Cached trace missing or changed.')
    if stage=='Refined':
        audit_path=receipt.with_suffix('.audit.json')
        require(audit_path.is_file() and sha(audit_path)==old['audit_sha256'],'Cached refinement audit missing or changed.')
    return old['row']

def load_trace(out,rec,policy,seed,plan_id,family='strict',stage='Raw'):
    require(cached_route(out,rec,policy,seed,plan_id,family,stage) is not None,'Missing committed route.')
    target=route_cache(out,rec,policy,seed,plan_id,family,stage)[2]
    with np.load(target,allow_pickle=False) as f:return {k:f[k].copy() for k in f.files}

def store_route(out,rec,policy,seed,plan_id,row,trace,family='strict',stage='Raw',audit=None,segments=None):
    folder,receipt,target,identity=route_cache(out,rec,policy,seed,plan_id,family,stage)
    folder.mkdir(parents=True,exist_ok=True);require(not folder.is_symlink(),'Symlink route folder refused.')
    temp=target.with_name(target.name+'.writing.'+str(os.getpid()))
    with temp.open('xb') as f:np.savez_compressed(f,**trace)
    os.replace(temp,target)
    extra={}
    if stage=='Refined':
        require(audit is not None and segments is not None,'Missing refinement audit.')
        audit_path=receipt.with_suffix('.audit.json')
        write_json(audit_path,dict(audit=audit,segments=segments))
        extra['audit_sha256']=sha(audit_path)
    write_json(receipt,dict(identity=identity,row=row,row_sha256=digest(row),trace_sha256=sha(target),completed_at=now(),**extra))

def independent_refs():
    result={}
    for file in ('independent_mask_only_validation180_per_map.csv','independent_mask_only_synthetic720_per_map.csv'):
        for r in csv_read(PACKAGE/'provenance'/file):result[r['map_id']]=r
    require(len(result)==900,'Independent reference counts differ.');return result

def compare_independent(rec,rows,reference):
    if rec['source']=='osm':return []
    ref=reference[rec['map_id']]
    require(all(str(rec[k])==ref[k] for k in ('map_sha256','split','pattern','tier','active_cells','start_r','start_c','start_heading')),'Independent-reference identity differs.')
    require(int(ref['max_steps_H'])==int(rec['max_steps']),'Independent H differs.')
    checks=[]
    for policy,seeds in PLAN:
        rr=[r for r in rows if r['policy']==policy]
        require(len(rr)==len(seeds),'Missing rule repeat.')
        for name,field,tol in [('complete_share','is_success',1e-12),('T_sec','T_sec',TIME_TOL),('Lw_sec','Lw_sec',TIME_TOL),('J_sec','J_sec',TIME_TOL),('steps','steps',5.1e-5),('turns','turns',5.1e-5)]:
            actual=None if any(r[field] is None for r in rr) else float(np.mean([r[field] for r in rr]))
            expected=float(ref[policy+'_'+name]);delta=None if actual is None else actual-expected
            checks.append(dict(map_id=rec['map_id'],split=rec['split'],policy=policy,metric=name,actual=actual,expected=expected,delta=delta,tolerance=tol,matched=bool(delta is not None and abs(delta)<=tol)))
    return checks

def export_results(out,rows,checks,completed):
    csv_write(out/'all_per_run.csv',rows)
    csv_write(out/'raw_per_run.csv',[r for r in rows if r['stage']=='Raw'])
    csv_write(out/'refined_per_run.csv',[r for r in rows if r['stage']=='Refined'])
    csv_write(out/'independent_reference_comparison.csv',checks)
    from summarize_results import summarize
    summarize(rows,csv_read(PACKAGE/'provenance/ppo_reference_all.csv'),out,completed,bootstrap=False,
              historical_rows=csv_read(PACKAGE/'provenance/historical_selectors.csv'))

def make_upload(out):
    """Explicit own outputs only; never scan changing training/resume trees."""
    names=['status.json','preflight.json','launch_plan.json','launch.json','run_plan.json','all_per_run.csv',
        'raw_per_run.csv','refined_per_run.csv','rule_per_map.csv','summary.csv',
        'same_mask_comparison_per_map.csv','same_mask_comparison_summary.csv','common_success_comparison.csv',
        'ppo_seedwise_comparison.csv','table18a_strict_refined.csv','table18b_relaxed_success.csv',
        'table18c_relaxed_refined_common_success.csv','paired_bootstrap_20000.csv',
        'independent_reference_comparison.csv','reference_gate.json','reference_gate_checks.csv',
        'reference_gate_per_run.csv','error.json','launcher_error.json']
    target=out/'NEXT_UPLOAD.zip';tmp=out/('NEXT_UPLOAD.writing.'+str(os.getpid())+'.zip')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for name in names:
            try:
                path=out/name
                if not path.is_file() or path.is_symlink():continue
                data=path.read_bytes()
            except OSError:continue
            z.writestr(name,data)
        for path in (PACKAGE/'PROTOCOL.json',PACKAGE/'PACKAGE_SHA256.json'):
            z.write(path,'package/'+path.name)
        z.writestr('TRACE_LOCATION.txt','Full per-run actions and first-visit arrays remain in '+str(out/'routes')+'. They are excluded from this compact upload.\n')
    os.replace(tmp,target)

def upload_safely(out):
    try:make_upload(out)
    except Exception as exc:print('[UPLOAD SKIPPED]',type(exc).__name__,str(exc),flush=True)

def phase_records(rr,phase):
    family,scope=phase.split('_',1)
    require(family in ('strict','relaxed'),'Unknown phase family.')
    selected=[r for r in rr if
        (scope=='validation' and r['split']=='validation') or
        (scope=='osm_test' and r['source']=='osm' and r['split']=='test') or
        (scope=='synthetic_test' and r['source']=='synthetic' and r['split']=='test')]
    require(len(selected)==PHASE_COUNTS[phase],'Phase size changed: '+phase)
    return family,selected


def run(root,launch_id):
    root=Path(root).resolve();out=root/OUT
    expected_maps=sum(PHASE_COUNTS[p] for p in PHASES)
    expected_routes=sum(PHASE_COUNTS[p]*sum(len(ss) for _,ss in rules_for(p.split('_',1)[0])) for p in PHASES)
    status=dict(version=VERSION,state='running',launch_id=launch_id,pid=os.getpid(),started_at=now(),
        phase=None,completed_phases=[],completed_maps_total=0,completed_routes_total=0,completed_stage_rows=0,
        expected_maps_total=expected_maps,expected_unique_maps=1400,expected_routes_total=expected_routes,
        expected_stage_rows=2*expected_routes,reference_gate_routes=16,cpu_threads=1,gpu_use='none',exclusive_cpu_reservation=False)
    def update(**kw):status.update(kw,updated_at=now());write_json(out/'status.json',status)
    rows=[];checks=[];completed=[];last_upload=time.monotonic();last_print=[None]
    def observe(gate,waited):
        nonlocal last_upload
        update(state='waiting_cpu' if gate['state']=='waiting' else 'running',cpu_state=gate['state'],cpu_reason=gate['reason'],cpu_wait_seconds_current=waited)
        text=(gate['state'],gate['reason']);changed=text!=last_print[0]
        if changed:print('[CPU]',gate['state'],gate['reason'],flush=True);last_print[0]=text
        if changed or time.monotonic()-last_upload>=600:
            upload_safely(out);last_upload=time.monotonic()
    try:
        update();hashes=verify_package();plan_id=digest(hashes)
        if (out/'run_plan.json').exists():require(read_json(out/'run_plan.json')['plan_id']==plan_id,'Existing output belongs to another source freeze.')
        else:write_json(out/'run_plan.json',dict(version=VERSION,plan_id=plan_id,package_hashes=hashes,
            physics=PHYSICS,strict_policy_plan=PLAN,relaxed_policy_plan=RELAXED_PLAN,phases=PHASES,
            stages=['Raw','Refined'],reference_gate_selection='First two map_id-sorted Test maps in each domain; all four original selectors.'))
        upload_safely(out);rr=records();cref=independent_refs()

        def route_pair(rec,policy,seed,family,array_cache):
            result=[]
            raw=cached_route(out,rec,policy,seed,plan_id,family,'Raw')
            if raw is None:
                wait_until_ready(root,observe,poll_seconds=30.)
                if not array_cache:array_cache.append(validate_map(rec))
                update(current_policy=policy,current_rule_seed=seed,current_stage='Raw',mask_family=family)
                raw,trace=native_rollout(array_cache[0],rec,policy,seed,family)
                store_route(out,rec,policy,seed,plan_id,raw,trace,family,'Raw')
            result.append(raw)
            refined=cached_route(out,rec,policy,seed,plan_id,family,'Refined')
            if refined is None:
                wait_until_ready(root,observe,poll_seconds=30.)
                if not array_cache:array_cache.append(validate_map(rec))
                update(current_policy=policy,current_rule_seed=seed,current_stage='Refined',mask_family=family)
                trace=load_trace(out,rec,policy,seed,plan_id,family,'Raw')
                refined,rtrace,audit,segments=refine_route(array_cache[0],raw,trace,family)
                require(refined['mask_family']==family,'Refined family changed.')
                store_route(out,rec,policy,seed,plan_id,refined,rtrace,family,'Refined',audit,segments)
            result.append(refined)
            return result

        from original_selector_gate import frozen_gate_records, compare_historical, GateMismatch
        gate_checks=[];gate_rows=[]
        update(phase='reference_gate',reference_gate_state='running',completed_gate_routes=0)
        historical=csv_read(PACKAGE/'provenance/historical_selectors.csv')
        tasks=frozen_gate_records(rr,historical)
        require(len(tasks)==16,'Expected 16 original-selector gate routes.')
        print('[REFERENCE START] 4 Test maps x original Strict/Relaxed Random/Priority-Greedy; Raw + Refined.',flush=True)
        for ix,task in enumerate(tasks,1):
            rec=task['record'];update(map_id=rec['map_id'],map_index=ix,n_maps_phase=16)
            pair=route_pair(rec,task['policy'],task['rule_run_seed'],task['mask_family'],[])
            gate_rows.extend(pair)
            for row in pair:
                try:gate_checks.extend(compare_historical(row,task['reference_rows'][row['stage']]))
                except GateMismatch as exc:
                    gate_checks.extend(exc.checks)
                    csv_write(out/'reference_gate_checks.csv',gate_checks)
                    csv_write(out/'reference_gate_per_run.csv',gate_rows)
                    write_json(out/'reference_gate.json',dict(state='failed',plan_id=plan_id,failed_at=now(),error=str(exc)))
                    raise
            update(completed_gate_routes=ix)
            csv_write(out/'reference_gate_checks.csv',gate_checks);csv_write(out/'reference_gate_per_run.csv',gate_rows)
            upload_safely(out)
        write_json(out/'reference_gate.json',dict(state='passed',plan_id=plan_id,completed_at=now(),
            maps=4,routes=16,stage_rows=32,checks=len(gate_checks),all_matched=True,
            selection='First two map_id-sorted Synthetic Test and first two OSM Test maps.'))
        update(reference_gate_state='passed');upload_safely(out)
        print('[REFERENCE PASS] Original Table 18 Raw/Refined reproduced on all four fixed maps.',flush=True)

        maps_done=0
        for phase in PHASES:
            verify_package();family,selected=phase_records(rr,phase)
            update(phase=phase,mask_family=family,n_maps_phase=len(selected),completed_maps_phase=0)
            print('[PHASE START]',phase,len(selected),'maps; Raw + Refined',flush=True)
            for index,rec in enumerate(selected,1):
                update(map_id=rec['map_id'],map_index=index);array_cache=[];map_rows=[]
                for policy,seeds in rules_for(family):
                    for seed in seeds:
                        map_rows.extend(route_pair(rec,policy,seed,family,array_cache))
                        update(completed_routes_total=(len(rows)+len(map_rows))//2,completed_stage_rows=len(rows)+len(map_rows))
                rows.extend(map_rows)
                new_checks=compare_independent(rec,[r for r in map_rows if r['stage']=='Raw'],cref) if family=='strict' else []
                checks.extend(new_checks)
                if not all(x['matched'] for x in new_checks):
                    export_results(out,rows,checks,completed)
                    raise RuntimeError('Independent native replay mismatch: '+rec['map_id']+'; see independent_reference_comparison.csv')
                maps_done+=1;update(completed_maps_phase=index,completed_maps_total=maps_done)
                if index==1 or index%25==0 or index==len(selected) or time.monotonic()-last_upload>600:
                    export_results(out,rows,checks,completed);upload_safely(out);last_upload=time.monotonic()
                    primary='straight' if family=='strict' else 'priority_visited'
                    rr_primary=next(r for r in map_rows if r['policy']==primary and r['stage']=='Refined')
                    print('[MAP]',phase,str(index)+'/'+str(len(selected)),primary,'Refined success='+str(rr_primary['is_success']),
                        'Tdagger='+str(rr_primary['Tdagger_sec']),'Ltilde='+str(rr_primary['Ltilde_sec']),flush=True)
            completed.append(phase);update(completed_phases=list(completed))
            export_results(out,rows,checks,completed)
            wait_until_ready(root,observe,poll_seconds=30.)
            from summarize_results import summarize
            summarize(rows,csv_read(PACKAGE/'provenance/ppo_reference_all.csv'),out,completed,bootstrap=True,
                historical_rows=historical)
            upload_safely(out);print('[PHASE DONE]',phase,flush=True)
        require(len(rows)==2*expected_routes and maps_done==expected_maps,'Final output counts differ.')
        update(state='completed',phase=None,finished_at=now(),current_policy=None,current_rule_seed=None,current_stage=None)
        upload_safely(out);print('[DONE]',expected_routes,'Raw routes + original Refined stages on 1,400 unique maps. Upload:',out/'NEXT_UPLOAD.zip',flush=True)
    except BaseException as exc:
        try:
            update(state='stopped',error_type=type(exc).__name__,error=str(exc))
            write_json(out/'error.json',dict(launch_id=launch_id,error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc(),at=now()))
            export_results(out,rows,checks,completed)
        except Exception as secondary:print('[REPORT SKIPPED]',type(secondary).__name__,str(secondary),flush=True)
        upload_safely(out);print('[STOP]',type(exc).__name__,str(exc),flush=True);raise

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--check',action='store_true',required=True)
    parser.add_argument('--suite-root',default=str(PACKAGE.parent));args=parser.parse_args()
    preflight(Path(args.suite_root))
