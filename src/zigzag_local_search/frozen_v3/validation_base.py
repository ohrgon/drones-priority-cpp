#!/usr/bin/env python3
"""Validation-only CPU pilot for an objective-directed routing comparator.

Default --phase check verifies original Validation180 identities without routing.
No Test map array, trained model, optimizer or GPU is used. This package is
separate from all existing training/evaluation outputs.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime,timezone
import csv
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
import zipfile

os.environ['CUDA_VISIBLE_DEVICES']=''
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name]='1'
sys.dont_write_bytecode=True
PACKAGE=Path(__file__).resolve().parent
sys.path.insert(0,str(PACKAGE/'vendor'))
import numpy as np
from core_ch4 import ExperimentCore,ExperimentEnvConfig
from coverage_core import validate_priority_map
from planners_ch4 import ClassicalPlanner
from route_local_search import problem_from_native,score_walk
from timed_search import improve_timed

VERSION='baseline_validation180_pilot_v1_20261129'
OUT='exp_BASELINE_VALIDATION180_v1'
MANIFEST_SHA='6c3853577b5a8b96178e89caa81311091b6aa17c37f6cb11dfdeb4f24a77e68a'
COUNTS={('synthetic','train'):900,('synthetic','validation'):180,('synthetic','test'):720,('osm','test'):500}
PHYSICS=dict(grid_size=50,cell_size_m=16.,v_straight=11.462,v_turn=5.670,
             step_budget_factor=5.,history_alpha=.96,initialization='priority_mass',mask_mode='boundary')
INITIAL_SEED=20260907
EVAL_SEED=42


def require(ok,message):
    if not ok:raise RuntimeError(message)


def now():return datetime.now(timezone.utc).isoformat()


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()


def array_hash(a):
    a=np.ascontiguousarray(a,dtype=np.uint8)
    return hashlib.sha256(np.asarray(a.shape,dtype='<i8').tobytes()+a.tobytes()).hexdigest()


def safe(v):
    if isinstance(v,dict):return {str(k):safe(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [safe(x) for x in v]
    if isinstance(v,np.generic):return safe(v.item())
    if isinstance(v,np.ndarray):return safe(v.tolist())
    if isinstance(v,float) and not math.isfinite(v):return None
    return v


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    require(not path.is_symlink(),'Refuse symlink output.')
    temp=path.with_name(path.name+'.writing.'+str(os.getpid()))
    temp.write_text(json.dumps(safe(value),sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(temp,path)


def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def files_hashes():
    return {p.relative_to(PACKAGE).as_posix():sha(p) for p in sorted(PACKAGE.rglob('*'))
            if p.is_file() and p.suffix in ('.py','.json','.csv','.sh') and '__pycache__' not in p.parts
            and p.relative_to(PACKAGE).parts[0] not in ('tests','verification') and p.name!='PACKAGE_SHA256.json'}


def verify_sources():
    require(files_hashes()==read(PACKAGE/'PACKAGE_SHA256.json')['files'],'Package changed after preparation.')
    for r in read(PACKAGE/'provenance'/'sources.json'):
        require(sha(PACKAGE/r['file'])==r['sha256'],'Authenticated input changed: '+r['file'])
    require(Path(sys.modules['core_ch4'].__file__).resolve().parent==PACKAGE/'vendor','Foreign native runtime import.')


def stable_seed(*items):
    return int(hashlib.sha256(json.dumps(items,sort_keys=True,default=str).encode()).hexdigest()[:8],16)


def initial_condition(a,map_sha,config=None):
    """Same map-hash/priority_mass/replicate0/initialseed identity as MAIN test8."""
    config=config or ExperimentEnvConfig(**PHYSICS)
    core=ExperimentCore(config)
    core.reset(a,seed=stable_seed('initial',map_sha,'priority_mass',0,INITIAL_SEED))
    pair=hashlib.sha256(json.dumps([map_sha,'priority_mass',0,INITIAL_SEED,core.start_pos,core.start_heading],sort_keys=True).encode()).hexdigest()
    return dict(start=list(core.start_pos),heading=int(core.start_heading),pair_id=pair)


def reset_core(a,ic,map_id='',config=None):
    core=ExperimentCore(config or ExperimentEnvConfig(**PHYSICS))
    core.reset(a,start=tuple(ic['start']),heading=ic['heading'],seed=EVAL_SEED,map_name=map_id)
    return core


def scored_prefix(core,error=None):
    core.assert_consistent();row=safe(core.info(final=True))
    active=core.active_mask;times=core.first_visit_time[active];w=core.weight_map[active].astype(float)
    visited=np.isfinite(times);Z=float(core.max_steps)*core.time_turn_sec
    success=bool(visited.all());total=float(w.sum());elapsed=float(core.elapsed_time_sec)
    score=(float(np.dot(w[visited],times[visited]))+float(w[~visited].sum())*Z)/total
    require(success==bool(row['is_success']),'Native success mismatch.')
    if success:require(math.isclose(score,float(row['priority_weighted_first_visit_latency_sec']),abs_tol=2e-6),'Native first-visit latency mismatch.')
    row.update(fixed_cap_tau_sec=Z,fixed_cap_weighted_first_visit_latency_sec=score,
               fixed_cap_completion_score_sec=elapsed if success else Z,
               fixed_cap_objective_sec=.5*((elapsed if success else Z)+score),
               actual_completion_time_sec=elapsed if success else None,
               prefix_elapsed_time_sec=elapsed,planner_error=error)
    return row


def classical_route(a,ic,method,*,map_id='',seed_budget_sec=900.,config=None):
    start=time.perf_counter()
    core=reset_core(a,ic,map_id,config);planner=ClassicalPlanner(method,None)
    actions=[];compute=0.;error=None
    while not(core._done or core.complete_at_reset):
        if time.perf_counter()-start>=seed_budget_sec:
            error='seed_generation_wall_budget_exhausted';break
        tick=time.perf_counter()
        try:action=planner.act(core)
        except Exception as exc:
            error='planner_exception:'+type(exc).__name__+':'+str(exc);break
        compute+=time.perf_counter()-tick
        if action is None:
            error='planner_exhausted_before_complete';break
        require(action in range(4) and core.feasible_mask()[action],'Classical planner proposed invalid physical action.')
        core.step(int(action));actions.append(int(action))
    elapsed=time.perf_counter()-start
    return dict(row=scored_prefix(core,error),actions=actions,
                first_visit_time_sec=core.first_visit_time.copy(),
                planning_wall_sec=elapsed,action_selection_compute_sec=compute,
                seed_generation_wall_budget_sec=float(seed_budget_sec),
                seed_generation_wall_budget_kind='soft_between_action_calls',
                seed_generation_wall_budget_overrun_sec=max(0.,elapsed-float(seed_budget_sec)))


def replay(a,ic,actions,*,map_id='',config=None):
    core=reset_core(a,ic,map_id,config)
    for action in actions:
        require(not(core._done or core.complete_at_reset),'Route contains a tail after completion/horizon.')
        core.step(int(action))
    return core


def reference_rows():
    with (PACKAGE/'provenance'/'original_validation180_raw.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    require(len(rows)==180 and len({r['map_id'] for r in rows})==180,'Original Validation reference changed.')
    require(all(r['source']=='synthetic' and r['split']=='validation' for r in rows),'Reference must contain Validation only.')
    return {r['map_id']:r for r in rows}


def locate_manifest(root):
    paths=[root/p for p in ('chapter4_relaxedB6_C3NT_COST_SWEEP_seed42/cost11/manifest.csv',
        'chapter4_C3NT_COST11_STRICT_BETA_0_05_1_seed42/beta0p5/manifest.csv','chapter4_5m_seed42/manifest.csv')]
    choices=[p for p in paths if p.is_file() and not p.is_symlink() and sha(p)==MANIFEST_SHA]
    require(choices,'Original frozen manifest was not found; no routing started.')
    path=choices[0]
    with path.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    require(Counter((r['source'],r['split']) for r in rows)==COUNTS,'Original split metadata changed.')
    for key in ('map_id','sha256','path'):
        require(len({r[key] for r in rows})==2300,'Duplicate map/split identity: '+key)
    validation=[r for r in rows if r['source']=='synthetic' and r['split']=='validation']
    require(len(validation)==180,'Expected Validation180. Filename prefixes are not split labels.')
    return path,sorted(validation,key=lambda r:r['map_id'])


def validate_map(rec,reference):
    require(rec['source']=='synthetic' and rec['split']=='validation','Refusing Test/train array access.')
    a=validate_priority_map(np.load(rec['path'],allow_pickle=False),50,min_active=2)
    require(array_hash(a)==rec['sha256'],'Validation array hash changed: '+rec['map_id'])
    expected=reference[rec['map_id']]
    require(rec['sha256']==expected['map_sha256'],'Map reference differs.')
    ic=initial_condition(a,rec['sha256'])
    require(ic['pair_id']==expected['initial_pair_id'] and ic['start']==[int(expected['start_r']),int(expected['start_c'])]
            and ic['heading']==int(expected['start_heading']),'MAIN initial-condition reproduction failed.')
    require(int(np.count_nonzero(a))==int(expected['active_cells']) and math.ceil(5*np.count_nonzero(a))==int(expected['max_steps']),
            'Reference active-cell count/horizon changed.')
    return a,ic


def select_pilot(records):
    """Five maps, one per tier, chosen by minimum map SHA before any route score."""
    groups={}
    for r in records:groups.setdefault(str(r['tier']),[]).append(r)
    require(len(groups)==5,'Expected five Validation tiers.')
    return [min(group,key=lambda r:(r['sha256'],r['map_id'])) for tier,group in sorted(groups.items())]


def cpu_gate(root):
    from queue_guard_reference import inspect_cpu_dependencies,process_records,DEFAULT_OUT as B_OUT
    g=inspect_cpu_dependencies(root)
    require(g['state']=='ready','Existing controls/beta CPU evaluations are not released: '+g['reason'])
    workers=process_records('run_b124_gpu23.py',root/B_OUT)
    require(not any('--worker' in p['args'] and 'test' in p['args'] for p in workers),'A new B CPU evaluation is active.')
    # This is an observation, not an exclusive reservation across independent launchers.
    return g


def evaluate_one(rec,a,ic,output,plan_identity,seed_budget_sec):
    key=hashlib.sha256(rec['map_id'].encode()).hexdigest()[:24]
    folder=output/'maps'/key;folder.mkdir(parents=True,exist_ok=True)
    receipt=folder/'complete.json'
    identity=dict(plan_identity=plan_identity,map_id=rec['map_id'],map_sha256=rec['sha256'],initial_pair_id=ic['pair_id'])
    if receipt.is_file():
        old=read(receipt);require(old['identity']==identity,'Cached map identity changed.')
        for name,checksum in old['files'].items():require(sha(folder/name)==checksum,'Cached map artifact changed.')
        return read(folder/'rows.json'),True
    seeds={}
    for name,method in (('BCD','bcd'),('WLG','weighted_latency_greedy')):
        seeds[name]=classical_route(a,ic,method,map_id=rec['map_id'],seed_budget_sec=seed_budget_sec)
    meta=dict(map_id=rec['map_id'],map_sha256=rec['sha256'],source='synthetic',split='validation',
              pattern=rec['pattern'],tier=rec['tier'],initial_pair_id=ic['pair_id'],start_r=ic['start'][0],
              start_c=ic['start'][1],start_heading=ic['heading'],evaluation_seed=EVAL_SEED,initial_seed=INITIAL_SEED,
              stage='Raw',beta=.5,mask_constraint='physical_boundary',optimizer_updates=0)
    rows=[];traces={}
    for name,s in seeds.items():
        rows.append(dict(s['row'],**meta,method=name,seed_construction_wall_sec=s['planning_wall_sec'],
                         total_planning_and_verification_wall_sec=s['planning_wall_sec'],
                         total_planning_compute_sec=s['action_selection_compute_sec'],
                         action_selection_compute_sec=s['action_selection_compute_sec'],
                         seed_generation_wall_budget_sec=seed_budget_sec,
                         seed_generation_wall_budget_kind=s['seed_generation_wall_budget_kind'],
                         seed_generation_wall_budget_overrun_sec=s['seed_generation_wall_budget_overrun_sec']))
        traces[name+'_actions']=np.asarray(s['actions'],np.int8)
        traces[name+'_first_visit_time_sec']=s['first_visit_time_sec']
    problem=problem_from_native(reset_core(a,ic,rec['map_id']))
    complete={name:s['actions'] for name,s in seeds.items() if bool(s['row']['is_success'])}
    warm_time=sum(s['planning_wall_sec'] for s in seeds.values())
    warm_compute=sum(s['action_selection_compute_sec'] for s in seeds.values())
    for seconds in (10.,60.):
        name=f'JLocalSearch_extra{int(seconds)}s';tick=time.perf_counter()
        if complete:
            result=improve_timed(problem,complete,seconds=seconds,seed=stable_seed('baseline_search',rec['sha256'],20261129))
            actions=result.best.actions;search_wall=time.perf_counter()-tick
            audit_start=time.perf_counter();core=replay(a,ic,actions,map_id=rec['map_id']);row=scored_prefix(core)
            require(row['is_success'] and abs(row['mission_time_sec']-result.best.T)<2e-6 and
                    abs(row['priority_weighted_first_visit_latency_sec']-result.best.Lw)<2e-6,'Candidate native replay mismatch.')
            require(result.best.J<=min(seeds[n]['row']['fixed_cap_objective_sec'] for n in complete)+2e-6,'Initial feasible route objective worsened.')
            audit_wall=time.perf_counter()-audit_start
            search=dict(candidates_attempted=result.candidates_attempted,accepted_changes=result.accepted_changes,
                        infeasible_candidates=result.infeasible_candidates,interrupted_candidates=result.interrupted_candidates,
                        search_termination=result.termination,best_input_name=result.best_input_name,
                        connector_cache_entries=result.connector_cache_entries)
        else:
            chosen=min(seeds,key=lambda n:(seeds[n]['row']['fixed_cap_objective_sec'],n))
            actions=seeds[chosen]['actions'];search_wall=0.;audit_start=time.perf_counter()
            core=replay(a,ic,actions,map_id=rec['map_id']);row=scored_prefix(core,'no_complete_warm_start')
            audit_wall=time.perf_counter()-audit_start
            search=dict(candidates_attempted=0,accepted_changes=0,infeasible_candidates=0,interrupted_candidates=0,
                        search_termination='no_complete_warm_start',best_input_name=chosen,connector_cache_entries=0)
        rows.append(dict(row,**meta,**search,method=name,extra_search_budget_sec=seconds,
                         measured_search_call_wall_sec=search_wall,native_replay_wall_sec=audit_wall,
                         seed_construction_wall_sec=warm_time,
                         seed_planning_compute_sec=warm_compute,
                         total_planning_compute_sec=warm_compute+search_wall,
                         total_planning_and_verification_wall_sec=warm_time+search_wall+audit_wall,
                         n_complete_warm_starts=len(complete),seed_generation_wall_budget_sec=seed_budget_sec,
                         seed_generation_wall_budget_kind='soft_between_action_calls'))
        traces[name+'_actions']=np.asarray(actions,np.int8)
        traces[name+'_first_visit_time_sec']=core.first_visit_time.copy()
    traces['priority_map']=a
    tmp=folder/'traces.writing.npz';np.savez_compressed(tmp,**traces);os.replace(tmp,folder/'traces.npz')
    write(folder/'rows.json',rows)
    write(receipt,dict(state='completed',identity=identity,files={n:sha(folder/n) for n in ('rows.json','traces.npz')},finished_at=now()))
    return rows,False


def summarize(rows):
    result=[]
    for method in sorted({r['method'] for r in rows}):
        group=[r for r in rows if r['method']==method];success=[r for r in group if r['is_success']]
        result.append(dict(method=method,n_maps=len(group),n_success=len(success),
            success_pct=100*len(success)/len(group),
            mean_Tdagger=float(np.mean([r['fixed_cap_completion_score_sec'] for r in group])),
            mean_Ltilde=float(np.mean([r['fixed_cap_weighted_first_visit_latency_sec'] for r in group])),
            mean_Jdagger=float(np.mean([r['fixed_cap_objective_sec'] for r in group])),
            own_success_T=float(np.mean([r['mission_time_sec'] for r in success])) if success else None,
            own_success_Lw=float(np.mean([r['priority_weighted_first_visit_latency_sec'] for r in success])) if success else None,
            mean_total_planning_and_verification_wall_sec=float(np.mean([r['total_planning_and_verification_wall_sec'] for r in group])),
            scope='Validation pilot/development only; no Test generalization claim'))
    return result


def make_upload(out):
    temp=out/'NEXT_UPLOAD.writing.zip';target=out/'NEXT_UPLOAD.zip'
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file() and p.suffix in ('.json','.csv') and '.writing.' not in p.name:z.write(p,p.relative_to(out).as_posix())
        for name in ('README_KO.md','PACKAGE_SHA256.json'):
            z.write(PACKAGE/name,'package_reference/'+name)
    os.replace(temp,target)


def run(args):
    root=Path(args.suite_root).resolve();out=root/OUT
    require(root.is_dir() and not out.is_symlink(),'Invalid suite/output root.')
    verify_sources()
    require(importlib.metadata.version('numpy')=='2.2.6','Use original dqn_env NumPy2.2.6; no automatic install/change.')
    manifest,records=locate_manifest(root);refs=reference_rows()
    require(set(refs)=={r['map_id'] for r in records},'Original Validation reference and manifest IDs differ.')
    out.mkdir(exist_ok=True)
    with (out/'.run.lock').open('a+') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        frozen=dict(version=VERSION,suite_root=str(root),manifest_sha256=MANIFEST_SHA,package_hashes=files_hashes())
        experiment=out/'experiment.json'
        if experiment.is_file():require(read(experiment)==frozen,'Existing output belongs to a different frozen package.')
        else:write(experiment,frozen)
        checks=[]
        for rec in records:
            _,ic=validate_map(rec,refs)
            checks.append(dict(map_id=rec['map_id'],map_sha256=rec['sha256'],initial_pair_id=ic['pair_id']))
        write(out/'preflight.json',dict(state='passed',time_utc=now(),maps=180,loaded_array_split='validation',
              Test_arrays_loaded=0,Train_arrays_loaded=0,optimizer_updates=0,CUDA_visible_devices='',
              manifest_sha256=sha(manifest),reference_initial_conditions_reproduced=180,identities=checks))
        print('[CHECK PASS] Validation180 original hashes and MAIN initial conditions; Test arrays loaded=0',flush=True)
        make_upload(out)
        if args.phase=='check':return
        gate=cpu_gate(root)
        write(out/'cpu_gate_latest.json',dict(checked_at=now(),gate=gate))
        try:os.nice(10)
        except OSError:pass
        chosen=select_pilot(records) if args.phase=='pilot' else records
        scope=out/args.phase;scope.mkdir(exist_ok=True)
        plan=dict(version=VERSION,phase=args.phase,manifest_sha256=MANIFEST_SHA,package_hashes=files_hashes(),
                  map_ids=[r['map_id'] for r in chosen],budgets_extra_search_seconds=[10.,60.],
                  seed_generation_wall_budget_sec=args.seed_budget_sec,search_seed_rule='sha256(baseline_search,mapsha,20261129)',
                  validation_only=True,raw_only=True,cpu_worker_count=1,numpy_threads=1,
                  note='10/60s apply only to improvement; seed construction and replay also reported in total.')
        pp=scope/'plan.json'
        if pp.exists():require(read(pp)==plan,'Frozen Validation plan changed; keep previous experiment separate.')
        else:write(pp,plan)
        identity=digest(plan);rows=[]
        try:
            for i,rec in enumerate(chosen):
                gate=cpu_gate(root)
                write(out/'cpu_gate_latest.json',dict(checked_at=now(),gate=gate))
                a,ic=validate_map(rec,refs)
                write(scope/'status.json',dict(state='running',updated_at=now(),map_index=i+1,n_maps=len(chosen),map_id=rec['map_id']))
                new,cached=evaluate_one(rec,a,ic,scope,identity,args.seed_budget_sec);rows.extend(new)
                fields=sorted({k for r in rows for k in r})
                with (scope/'per_map.csv').open('w',encoding='utf-8-sig',newline='') as f:
                    writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(safe(rows))
                write(scope/'summary.json',summarize(rows));make_upload(out)
                print(f'[MAP {i+1}/{len(chosen)}] {rec["map_id"]} cached={cached}; '+
                      '; '.join(f'{r["method"]}: success={int(r["is_success"])} Jdagger={r["fixed_cap_objective_sec"]:.3f}' for r in new),flush=True)
            write(scope/'status.json',dict(state='completed',finished_at=now(),maps=len(chosen),rows=len(rows),Test_arrays_loaded=0))
            make_upload(out);print('[DONE]',args.phase,'upload:',out/'NEXT_UPLOAD.zip',flush=True)
        except BaseException as exc:
            write(scope/'status.json',dict(state='failed',time_utc=now(),error=str(exc),error_type=type(exc).__name__,completed_maps=len(rows)//4))
            make_upload(out);raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite-root',default=str(PACKAGE.parent))
    p.add_argument('--phase',choices=('check','pilot','validation'),default='check')
    p.add_argument('--seed-budget-sec',type=float,default=900.,help='Per BCD/WLG construction wall budget; failures retained.')
    a=p.parse_args();require(math.isfinite(a.seed_budget_sec) and a.seed_budget_sec>0,'Positive finite seed budget required.')
    run(a)


if __name__=='__main__':
    try:main()
    except BaseException as exc:
        print('[STOP]',type(exc).__name__+':',str(exc),flush=True);traceback.print_exc();sys.exit(1)
