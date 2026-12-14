"""Fresh-process workers: byte-frozen simulators, rules, PPO and refinement."""
from __future__ import annotations
import argparse, copy, importlib, importlib.metadata, math, sys, time
from pathlib import Path
from common import *
from cpu_coordination import cpu_turn
import numpy as np

RULES=(('straight',0),('priority',0),('random',1),('random',2),('random',3),
       ('original_priority_greedy',42),('original_random',42))

def rule_name(policy, seed):
    require((policy,int(seed)) in RULES,'Unregistered rule/seed.')
    return policy+('_'+str(seed) if policy=='random' else '')

def rule_identity(row):
    matches=[(policy,seed) for policy,seed in RULES
             if rule_name(policy,seed)==row['method'] and int(row['seed'])==seed]
    require(len(matches)==1,'Rule method/seed does not match frozen registry.')
    policy,seed=matches[0]
    require(row.get('policy',policy)==policy,'Explicit rule policy differs.')
    return policy,seed

def ic(rec): return dict(start=[int(rec['start_r']),int(rec['start_c'])],heading=int(rec['start_heading']),pair_id=rec['initial_pair_id'])
def map_array(rec):
    a=np.load(rec['path'],allow_pickle=False)
    require(array_hash(a)==rec['map_sha256'],'Map array changed: '+rec['map_id'])
    return a
def key(rec): return hashlib.sha256(rec['map_id'].encode()).hexdigest()[:24]

def normalize(row, rec, method, family, stage, trace=None, seed=None):
    success=bool(row['is_success'])
    if 'fixed_cap_completion_score_sec' in row:
        T=float(row['fixed_cap_completion_score_sec']);L=float(row['fixed_cap_weighted_first_visit_latency_sec'])
    elif 'Tdagger_sec' in row:
        T=float(row['Tdagger_sec']);L=float(row['Ltilde_sec'])
    else:
        require(trace is not None,'Native PPO normalization requires first-visit trace.')
        weights=np.asarray(trace['priority_map'],dtype=float); times=np.asarray(trace['first_visit_time_sec'],dtype=float)
        targets=weights>0; seen=targets & np.isfinite(times); Z=int(row['max_steps'])*float(row['time_turn_sec'])
        require(success==bool(np.isfinite(times[targets]).all()),'PPO completion disagrees with first visits.')
        T=float(row['mission_time_sec']) if success else Z
        L=(float(np.dot(weights[seen],times[seen]))+Z*float(weights[targets & ~seen].sum()))/float(weights.sum())
    base={k:rec[k] for k in ('map_id','map_sha256','initial_pair_id','source','split','pattern','tier','start_r','start_c','start_heading','active_cells','max_steps')}
    return dict(base,method=method,family=family,stage=stage,seed=seed,success=int(success),T=T,L=L,J=.5*(T+L),coverage_pct=float(row['coverage_pct']),steps=int(row['steps']),time_straight_sec=float(rec.get('time_straight_sec',16/11.462)),time_turn_sec=float(rec.get('time_turn_sec',16/5.670)),Z_sec=int(rec['max_steps'])*float(rec.get('time_turn_sec',16/5.670)),checkpoint_sha256=row.get('checkpoint_sha256'),native_reward_beta=row.get('native_reward_beta'),deployment_beta=.5)

def route_cache(out,phase,rec,identity):
    folder=Path(out)/'routes'/phase/key(rec); p=folder/'complete.json'
    if p.is_file():
        c=read(p);require(c['identity']==identity,'Cached phase/map identity changed.')
        for name,h in c['files'].items(): require(sha(folder/name)==h,'Cached route artifact changed: '+str(folder/name))
        return folder,read(folder/'rows.json')
    return folder,None

def commit(folder,identity,rows,traces,audits):
    folder.mkdir(parents=True,exist_ok=True);write(folder/'rows.json',rows);save_npz(folder/'traces.npz',traces);write(folder/'audit.json',audits)
    write(folder/'complete.json',dict(identity=identity,completed_at=now(),files={n:sha(folder/n) for n in ('rows.json','traces.npz','audit.json')}))

def load_classical():
    sys.path.insert(0,str(PACKAGE/'frozen_baseline'))
    import run_validation as v
    return v

def classical(rec,a,out,plan_id):
    v=load_classical(); rows,_=v.evaluate_map(rec,a,ic(rec),Path(out)/'classical',plan_id,search=False)
    names=next(r['candidate_names'] for r in rows if r['method']=='Portfolio-J')
    require(len(names)==18,'Classical candidate enumeration changed.')
    normalized=[normalize(r,rec,r['method'],'BCD' if r['method']=='BCD' else 'WLG' if r['method']=='WLG' else 'Sweep',r['stage'].title()) for r in rows if r['method'] in names+['Sweep-BoundWitness']]
    return normalized,dict(candidate_names=names,legacy_selected_rows_excluded=True)

def load_rules():
    sys.path.insert(0,str(PACKAGE/'frozen_selectors'))
    import run_mask_only as m
    m.verify_sources()
    return m

def rules(m,rec,a):
    rows=[];traces={};audits={}
    for policy,seed in RULES:
        raw,trace=m.native_rollout(a,rec,policy,seed,'strict')
        ref,rt,audit,segments=m.refine_route(a,raw,trace,'strict')
        name=rule_name(policy,seed)
        for stage,row,arr in [('Raw',raw,trace),('Refined',ref,rt)]:
            normalized=normalize(row,rec,name,'Strict-rule',stage,arr,seed)
            normalized['policy']=policy
            rows.append(normalized)
            for field in ('actions','first_visit_time_sec'): traces[name+'__'+stage+'__'+field]=arr[field]
        audits[name]=dict(audit=audit,segments=segments,native_raw=raw,native_refined=ref)
    return rows,traces,audits

def load_ppo(root,family,seed):
    sys.path.insert(0,str(PACKAGE/'frozen_main'))
    from ch5_vendor import test8_original as v
    import ch5_common as c
    import seed_evaluation as e
    template=read(PACKAGE/'frozen_main/templates'/ (family+'.json'))
    cp=next(m for m in read(PACKAGE/'provenance/models.json') if m['family']==family and m['seed']==seed)
    path=Path(root)/cp['relative_path'];require(sha(path)==cp['sha256'],'PPO weights changed before load.')
    spec=copy.deepcopy(template['spec']);spec['seed']=seed
    native=dict(key=family+'_seed'+str(seed),label=family.title()+' PPO seed'+str(seed),kind='ppo',family=family,runtime_kind=family,beta=.5,B=0 if family=='strict' else 6,nominal_m=40,seed=seed,native_version=template['native_version'],snapshot=str(PACKAGE/'frozen_main/runtime'/family),sources={n:dict(sha256=h) for n,h in template['runtime_hashes'].items()},spec=spec,settings=template['settings'],software=template['software'],checkpoint=dict(path=str(path),sha256=cp['sha256'],num_timesteps=cp['step']))
    # Resource override only. All PPO optimizer settings/checkpoint metadata
    # remain authenticated, and no optimizer call is made.
    native['settings']=copy.deepcopy(native['settings'])
    native['original_torch_threads']=native['settings'].get('torch_threads',4)
    native['settings']['torch_threads']=1
    import torch
    torch.set_num_threads(1)
    try: torch.set_num_interop_threads(1)
    except RuntimeError: require(torch.get_num_interop_threads()==1,'Cannot enforce one Torch interop thread.')
    rt=e._load_runtime(native)
    model=e._load_model(rt,native)
    require(torch.get_num_threads()==1,'PPO inference must use one CPU thread.')
    return v,c,rt,model,native

def ppo(runtime,rec,a):
    v,c,rt,model,native=runtime
    found=v.initial_condition(rt,rec,a)
    require(all(found[k]==value for k,value in ic(rec).items()),'PPO initial condition differs from frozen new map identity.')
    raw,tr=v.evaluate_map(rt,native,model,rec,a,found)
    ref,rf,audit,segments=c.common_refine(rt,raw,tr)
    method=native['family'].title()+'-PPO'
    rows=[normalize(row,rec,method,native['family'].title(),stage,trace,native['seed']) for row,stage,trace in ((raw,'Raw',tr),(ref,'Refined',rf))]
    traces={stage+'__'+k:trace[k] for stage,trace in [('Raw',tr),('Refined',rf)] for k in ('actions','first_visit_time_sec','positions','time_sec')}
    return rows,traces,dict(audit=audit,segments=segments,native_raw=raw,native_refined=ref)

def reference_compare(root,rec,rows,phase,audits=None):
    identity_checks=[]
    if phase=='classical':
        folder=Path(root)/'exp_BASELINE_SWEEPS_STRUCTURED_v3/sweep-test/maps'/key(rec)
        receipt=read(folder/'complete.json')
        require(receipt['identity']['map_sha256']==rec['map_sha256'] and receipt['identity']['initial_pair_id']==rec['initial_pair_id'],'Old classical reference identity changed.')
        for n,h in receipt['files'].items(): require(sha(folder/n)==h,'Old classical reference cache changed.')
        old=read(folder/'rows.json');lookup={(r['method'],r['stage'].title()):normalize(r,rec,r['method'],'',r['stage'].title()) for r in old}
        refs=[lookup[(r['method'],r['stage'])] for r in rows]
    elif phase=='rules':
        refs=[]
        historical=None
        for r in rows:
            policy,seed=rule_identity(r)
            if policy in ('original_priority_greedy','original_random'):
                if historical is None:
                    historical=csv_read(PACKAGE/'frozen_selectors/provenance/historical_selectors.csv')
                matches=[x for x in historical if x['map_id']==rec['map_id']
                         and x['mask_family'].lower()=='strict' and x['policy']==policy
                         and x['stage']==r['stage'] and int(x['rule_run_seed'])==42]
                require(len(matches)==1,'Missing/duplicate historical original selector reference.')
                require(audits is not None,'Native rule rows required for historical reproduction audit.')
                native=audits[r['method']]['native_'+r['stage'].lower()]
                # This immutable comparator checks initial conditions, action
                # count, turns, success, timings and failure-inclusive metrics.
                sys.path.insert(0,str(PACKAGE/'frozen_selectors'))
                from original_selector_gate import compare_historical
                extra=compare_historical(native,matches[0])
                identity_checks.extend(dict(x,phase=phase,method=r['method'],reference_kind='submitted_Table18') for x in extra)
                old=matches[0]
                refs.append(dict(T=float(old['Tdagger_sec']),L=float(old['Ltilde_sec']),
                                 J=float(old['Jdagger_sec']),success=int(float(old['is_success']))))
                continue
            p=Path(root)/'exp_SELECTORS_CPU_v2/routes/strict'/key(rec)/(policy+'_seed'+str(seed)+'_'+r['stage']+'.json')
            old=read(p)
            require(old['identity']['map_sha256']==rec['map_sha256'] and old['identity']['initial_pair_id']==rec['initial_pair_id'],'Old selector identity differs.')
            require(digest(old['row'])==old['row_sha256'],'Old selector row checksum differs.')
            refs.append(normalize(old['row'],rec,r['method'],'Strict-rule',r['stage'],seed=seed))
    else:
        family,seed=phase.split('_seed');seed=int(seed)
        refs=[]
        old=csv_read(PACKAGE/'frozen_selectors/provenance/ppo_reference_all.csv')
        for r in rows:
            choices=[x for x in old if x['map_id']==rec['map_id'] and x['mask_family'].lower()==family and int(x['train_seed'])==seed and x['stage'].lower()==r['stage'].lower()]
            require(len(choices)==1,'Missing/duplicate original PPO reference row: '+phase+' '+rec['map_id'])
            x=choices[0]
            require(x['map_sha256']==rec['map_sha256'] and x['initial_pair_id']==rec['initial_pair_id'] and x['checkpoint_sha256']==r['checkpoint_sha256'],'PPO reference identity/checkpoint differs.')
            refs.append(dict(T=float(x['Tdagger_sec']),L=float(x['Ltilde_sec']),J=float(x['Jdagger_sec']),success=int(float(x['is_success']))))
    checks=list(identity_checks)
    for r,old in zip(rows,refs):
        require(int(r['success'])==int(old['success']),'Existing Test replay completion mismatch: '+phase)
        for metric in ('T','L','J'):
            delta=r[metric]-old[metric]
            require(abs(delta)<=2e-6,'Existing Test replay mismatch: '+phase+' '+rec['map_id']+' '+r['method']+' '+r['stage']+' '+metric+' delta='+str(delta))
            checks.append(dict(map_id=rec['map_id'],phase=phase,method=r['method'],stage=r['stage'],metric=metric,actual=r[metric],expected=old[metric],delta=delta,tolerance=2e-6))
    return checks

def work(root,out,phase,reference=False):
    package_id=verify_package(); plan=read(Path(out)/'plan.json');require(plan['package_id']==package_id,'Worker package differs from plan.')
    require(phase in ('classical','rules','strict_seed8','strict_seed42','strict_seed77','relaxed_seed8','relaxed_seed42','relaxed_seed77'),'Unknown frozen primary phase.')
    if not reference:
        gate=read(Path(out)/'REFERENCE_GATE_PASS.json')
        require(gate.get('state')=='passed' and gate.get('plan_id')==plan['identity'],'Every existing Test replay gate must pass before new route evaluation.')
    records=plan['reference_maps'] if reference else csv_read(Path(out)/'evaluation_manifest900.csv')
    require(len(records)==(4 if reference else 900),'Frozen reference/new map count differs.')
    sub='gate_'+phase if reference else phase; ident=digest(dict(plan=plan['identity'],phase=sub))
    runtime=None; results=[]; checks=[];timings=[];phase_started=time.perf_counter()
    for index,rec in enumerate(records,1):
        rec['sha256']=rec['map_sha256']
        identity=dict(plan=ident,map_id=rec['map_id'],map_sha256=rec['map_sha256'],initial_pair_id=rec['initial_pair_id'])
        folder,cached=route_cache(out,sub,rec,identity)
        if cached is None:
            with cpu_turn(root,out,sub):
                started_wall=time.perf_counter();started_cpu=time.process_time()
                status(out,state='running',phase=sub,map_index=index,n_maps=len(records),map_id=rec['map_id'],worker_pid=os.getpid())
                a=map_array(rec)
                if phase=='classical': rows,audit=classical(rec,a,Path(out)/sub,ident);traces={}
                elif phase=='rules':
                    if runtime is None: runtime=load_rules()
                    rows,traces,audit=rules(runtime,rec,a)
                else:
                    family,seed=phase.split('_seed')
                    if runtime is None: runtime=load_ppo(root,family,int(seed))
                    rows,traces,audit=ppo(runtime,rec,a)
                if reference: checks.extend(reference_compare(root,rec,rows,phase,audit))
                commit(folder,identity,rows,traces,audit)
                timings.append(dict(map_id=rec['map_id'],native_and_commit_wall_sec=time.perf_counter()-started_wall,native_and_commit_cpu_sec=time.process_time()-started_cpu,reused=False))
        else:
            rows=cached
            if reference: checks.extend(reference_compare(root,rec,rows,phase,read(folder/'audit.json')))
            timings.append(dict(map_id=rec['map_id'],native_and_commit_wall_sec=None,native_and_commit_cpu_sec=None,reused=True))
        results.extend(rows)
        csv_write(Path(out)/'per_phase'/(sub+'.csv'),results)
        csv_write(Path(out)/'timings'/(sub+'.csv'),timings)
        status(out,state='running',phase=sub,completed_maps=index,n_maps=len(records),phase_elapsed_wall_sec=time.perf_counter()-phase_started,worker_pid=os.getpid(),map_id=rec['map_id'])
        if reference: csv_write(Path(out)/'reference_checks'/(phase+'.csv'),checks)
        if index==1 or index%10==0 or index==len(records):
            print('[PROGRESS]',sub,str(index)+'/'+str(len(records)),flush=True);safe_upload(out)
    write(Path(out)/'completed_phases'/(sub+'.json'),dict(state='completed',phase=sub,identity=ident,maps=len(records),rows=len(results),csv_sha256=sha(Path(out)/'per_phase'/(sub+'.csv')),at=now()))
    print('[DONE]',sub,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--suite-root',required=True);p.add_argument('--out',required=True);p.add_argument('--phase',required=True);p.add_argument('--reference',action='store_true');a=p.parse_args()
    work(Path(a.suite_root),Path(a.out),a.phase,a.reference)
