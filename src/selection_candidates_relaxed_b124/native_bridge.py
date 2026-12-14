"""Authenticated native policy bridge, also callable by the separate timing task.

resolve_policy is read-only. evaluate_memory has no filesystem writes. Native
masked policy rollout, B guard, and common refinement sources are byte-original.
"""
from __future__ import annotations
import copy, importlib.metadata, math, os, sys
from pathlib import Path
from common import *
import b124_evaluation as E
from ch5_vendor import test8_original as V

class PolicyPending(RuntimeError): pass


def _must_file(path,why):
    p=Path(path)
    if not p.is_file():raise PolicyPending(why+': '+str(p))
    require(not p.is_symlink(),'Symlink source refused: '+str(p))
    return p

def _verified_files(folder,receipt,required):
    require(set(required)<=set(receipt.get('files',{})),'Source receipt missing required outputs.')
    for name,h in receipt['files'].items():
        f=beneath(Path(folder)/name,folder)
        require(f.is_file() and sha(f)==h,'Source result file missing or changed: '+str(f))

def _reference_ids():
    rows=csv_read(PACKAGE/'provenance/original_identity1400.csv')
    chosen=[min((r for r in rows if r['split']=='test' and r['source']=='synthetic' and r['tier']==t),key=lambda r:r['map_sha256']) for t in ('tier_1','tier_5')]
    chosen+=sorted((r for r in rows if r['split']=='test' and r['source']=='osm'),key=lambda r:r['map_sha256'])[:2]
    return [r['map_id'] for r in chosen]

def _selected_references(raws,refs,cp):
    output={}
    for stage,rows in [('Raw',raws),('Refined',refs)]:
        by={r['map_id']:r for r in rows}
        require(len(by)==len(rows),'Duplicate source map rows: '+stage)
        for mid in _reference_ids():
            require(mid in by,'Reference Test map missing: '+mid)
            r=by[mid]
            require(r['checkpoint_sha256']==cp['sha256'] and int(float(r['checkpoint_step']))==FINAL_STEPS,'Reference model identity differs.')
            require(r['split']=='test','Identity replay requires existing Test records.')
            output.setdefault(mid,{})[stage]=r
    return output

def _new_seed(root,key):
    base=Path(root)/B_OUT
    pp=_must_file(base/'plan.json','B plan not yet available');plan=read(pp)
    jobs=[j for j in plan['jobs'] if j['job_id']==key]
    require(len(jobs)==1,'Missing/duplicate B plan job: '+key);job=jobs[0]
    folder=beneath(job['job_dir'],base)
    require(folder==base/key,'Unexpected B job folder.')
    jd=_must_file(folder/'job_definition.json','B definition pending')
    require(sha(jd)==job['job_definition_sha256'],'B job definition hash differs from frozen B plan.')
    template=read(PACKAGE/'templates'/('B'+str(job['B'])+'.json'))
    require(job['runtime_hashes']==template['runtime_hashes'],'B source runtime differs from audited template.')
    require(job['spec']['environment']==template['spec']['environment'],'B environment differs from audited template.')
    trp=_must_file(folder/'training_result.json','Waiting for this policy training receipt')
    training=read(trp)
    require(training.get('state')=='completed','Training receipt is not completed.')
    require(training.get('actual_timesteps')==FINAL_STEPS and training.get('status',{}).get('ppo_epoch_counter')==19532,'Training schedule not the registered final boundary.')
    cp=E._checkpoint(job,training);native=E._native_job(job,training,cp)
    ep=_must_file(folder/'evaluation_test_result.json','Waiting for this policy existing Test evaluation')
    er=read(ep)
    require(er.get('state')=='completed' and er.get('job_id')==key and er.get('B')==job['B'] and er.get('seed')==job['seed'],'Test receipt identity/state mismatch.')
    require(er.get('n_maps')==1220 and er.get('split')=='test' and er.get('optimizer_updates')==0,'Existing Test evaluation incomplete.')
    require(er.get('device')=='cpu' and er.get('torch_threads')==4,'Historical B evaluation resource protocol differs.')
    require(er.get('checkpoint',{}).get('sha256')==cp['sha256'] and er.get('checkpoint',{}).get('num_timesteps')==FINAL_STEPS,'Test result is for a different model.')
    ev=folder/'evaluation/test'
    _verified_files(ev,er,('raw_per_map.csv','refined_per_map.csv','identity.json','budget_guard_audit.json'))
    refs=_selected_references(csv_read(ev/'raw_per_map.csv'),csv_read(ev/'refined_per_map.csv'),cp)
    return native,refs,{str(x):sha(x) for x in (pp,jd,trp,ep,ev/'raw_per_map.csv',ev/'refined_per_map.csv')}

def _seed42_reference(root,B,cp):
    # Only the historically named B124 refinement outputs, never arbitrary CSVs.
    candidates=[]
    for base in sorted(Path(root).glob('chapter5_B124_40M_COMMON_REFINEMENT*')):
        f=base/'methods'/f'B{B}'/'complete.json'
        if not f.is_file():continue
        r=read(f)
        if r.get('checkpoint_sha256')==cp['sha256'] and int(r.get('checkpoint_step',-1))==FINAL_STEPS and r.get('key')==f'B{B}':
            candidates.append((f,r))
    if not candidates:raise PolicyPending('Waiting for authenticated historical seed42 Raw+Refined Test receipt for B'+str(B))
    valid=[]
    for f,r in candidates:
        _verified_files(f.parent,r,('raw_per_map.csv','refined_per_map.csv'))
        raw=[x for x in csv_read(f.parent/'raw_per_map.csv') if x['split']=='test']
        ref=[x for x in csv_read(f.parent/'refined_per_map.csv') if x['split']=='test']
        if len(raw)==1220 and len(ref)==1220:
            valid.append((f,r,raw,ref))
    if not valid:raise PolicyPending('Historical seed42 complete Test membership pending for B'+str(B))
    # Multiple exact copies are harmless only when reference metrics are identical.
    refs=[_selected_references(a,b,cp) for _,_,a,b in valid]
    require(all(x==refs[0] for x in refs),'Ambiguous seed42 refinement references.')
    f=valid[0][0]
    return refs[0],{str(x):sha(x) for x in (f,f.parent/'raw_per_map.csv',f.parent/'refined_per_map.csv')}

def _old_seed42(root,key):
    import seed42_source as I
    B=int(key.split('_')[0][1:])
    # Existing original plan, exact final hashes, original PPO schedule/runtime,
    # and historical Raw metrics use the original shared checks; the adapter
    # authenticates only this B's server training folder and final checkpoint.
    ctx=I.source_context_one(root,B,scope='validation');old=ctx['jobs']['B'+str(B)]
    snap=Path(old['snapshot'])
    native=dict(key=key,label=f'Relaxed B={B} seed42 40M',kind='ppo',family='relaxed',runtime_kind='relaxed',beta=.5,B=B,nominal_m=40,seed=42,
        native_version=old['native_version'],snapshot=str(snap),sources=copy.deepcopy(old['sources']),spec=old['spec'],settings=old['settings'],software=old['software'],checkpoint=old['checkpoint'])
    source_hashes=read(PACKAGE/'reference/uploaded_B124_plan.json')['runtime']['relaxed']['hashes']
    for name,h in source_hashes.items():
        require((snap/name).is_file() and sha(snap/name)==h,'Original seed42 runtime changed: '+name)
        native['sources'][name]={'sha256':h}
    refs,provenance=_seed42_reference(root,B,native['checkpoint']);provenance.update(ctx['protected'])
    return native,refs,provenance

def _strict42(root):
    template=read(PACKAGE/'templates/strict.json')
    cp=next(x for x in read(PACKAGE/'provenance/models.json') if x['family']=='strict' and x['seed']==42)
    f=_must_file(Path(root)/cp['relative_path'],'Strict42 model missing')
    require(sha(f)==cp['sha256'],'Strict42 exact checkpoint hash differs.')
    spec=copy.deepcopy(template['spec']);spec['seed']=42
    native=dict(key='strict_seed42',label='Strict seed42 40M',kind='ppo',family='strict',runtime_kind='strict',beta=.5,B=0,nominal_m=40,seed=42,
        native_version=template['native_version'],snapshot=str(PACKAGE/'runtime/strict'),sources={n:{'sha256':h} for n,h in template['runtime_hashes'].items()},
        spec=spec,settings=template['settings'],software=template['software'],checkpoint=dict(path=str(f),sha256=cp['sha256'],num_timesteps=cp['step']))
    allrows=csv_read(PACKAGE/'reference/strict_seed42_test_reference.csv')
    refs=_selected_references([r for r in allrows if r['stage']=='Raw'],[r for r in allrows if r['stage']=='Refined'],native['checkpoint'])
    return native,refs,{str(f):sha(f)}

def resolve_policy(root,key):
    require(key in POLICIES,'Unregistered policy '+key)
    if key=='strict_seed42':native,refs,src=_strict42(root)
    elif key.endswith('_seed42'):native,refs,src=_old_seed42(root,key)
    else:native,refs,src=_new_seed(root,key)
    native=copy.deepcopy(native)
    native['original_torch_threads']=native['settings'].get('torch_threads',4)
    native['settings']['torch_threads']=1
    return dict(version=VERSION,key=key,native=native,reference_rows=refs,source_files=src,device='cpu',torch_threads=1,optimizer_updates=0)

def load_runtime_model(binding):
    E.force_cpu();native=copy.deepcopy(binding['native'])
    import torch
    torch.set_num_threads(1)
    try:torch.set_num_interop_threads(1)
    except RuntimeError:require(torch.get_num_interop_threads()==1,'Cannot enforce one interop thread.')
    if native['family']=='strict':
        import seed_evaluation
        rt=seed_evaluation._load_runtime(native)
        rt.guard={'patch_version':'not_applicable_strict_B0','B':0}
    else:rt=E._load_runtime(native)
    model=E._load_model(rt,native)
    require(torch.get_num_threads()==torch.get_num_interop_threads()==1,'Evaluation must use one CPU thread.')
    return rt,native,model

def _motion_stats(row,trace):
    import numpy as np
    acts=np.asarray(trace['actions'],dtype=int)
    headings=np.r_[int(row['start_heading']),acts[:-1]] if len(acts) else np.empty(0,dtype=int)
    turn=(acts!=headings);straight=~turn
    ns=np.r_[0,np.cumsum(straight,dtype=np.int64)];nt=np.r_[0,np.cumsum(turn,dtype=np.int64)]
    priority=np.asarray(trace['priority_map'],float);active=priority>0
    visits=np.asarray(trace['first_visit_step'])[active].astype(int);weights=priority[active]
    seen=visits>=0;total=float(weights.sum());steps=visits[seen]
    require((steps<=len(acts)).all(),'First-visit index exceeds actions.')
    A=float(np.dot(weights[seen],ns[steps])/total);B=float(np.dot(weights[seen],nt[steps])/total)
    require(int(ns[-1])==int(row['move_straight_count']) and int(nt[-1])==int(row['turn_count']),'Native movement-count decomposition differs.')
    row.update(weighted_first_visit_straight_moves_visited=A,weighted_first_visit_turn_moves_visited=B,
        unvisited_priority_fraction=float(weights[~seen].sum()/total),
        weighted_first_visit_straight_moves=A if bool(seen.all()) else None,
        weighted_first_visit_turn_moves=B if bool(seen.all()) else None,
        straight_moves=int(ns[-1]),turn_moves=int(nt[-1]),distance_weighted_first_visit_latency_m=(A+B)*16 if bool(seen.all()) else None)
    if bool(seen.all()):
        require(abs(A*float(row['time_straight_sec'])+B*float(row['time_turn_sec'])-float(row[V.LW]))<=ATOL,'Native Lw motion decomposition mismatch.')
    return row

def evaluate_memory(runtime,rec,array):
    rt,native,model=runtime
    require(rt.utils.array_hash(array)==rec['sha256'],'Map array hash differs.')
    ic=V.initial_condition(rt,rec,array)
    for k,expected in [('start',[int(rec['start_r']),int(rec['start_c'])]),('heading',int(rec['start_heading'])),('pair_id',rec['initial_pair_id'])]:
        require(ic[k]==expected,'Initial-condition mismatch: '+k)
    raw,tr=V.evaluate_map(rt,native,model,rec,array,ic)
    raw.update(train_seed=native['seed'],job_id=native['key'],model=native['key'],B=native['B'],deterministic=True,connection_refinement=False,raw_only=True)
    E._add_fixed_cap(raw,tr);_motion_stats(raw,tr)
    import ch5_common as C
    ref,rf,audit,segments=C.common_refine(rt,raw,tr)
    ref.update(train_seed=native['seed'],job_id=native['key'],model=native['key'],B=native['B'],deterministic=True,connection_refinement=True,raw_only=False,native_config_budget_capacity=native['B'])
    E._add_fixed_cap(ref,rf);_motion_stats(ref,rf)
    for name in (E.FIXED_LW,E.FIXED_T):require(float(ref[name])<=float(raw[name])+ATOL,'Fixed-cap score increased after refinement.')
    if not V.truth(raw['is_success']):
        import numpy as np
        require(np.array_equal(tr['actions'],rf['actions']),'Failed trajectory changed during refinement.')
        for name in (E.FIXED_LW,E.FIXED_T):require(abs(float(ref[name])-float(raw[name]))<=ATOL,'Failed trajectory score changed.')
    audit.update(train_seed=native['seed'],method=native['key'],job_id=native['key'],B=native['B'],
        map_id=rec['map_id'],map_sha256=rec['sha256'],source=rec['source'],split=rec['split'],
        initial_pair_id=ic['pair_id'],checkpoint_step=native['checkpoint']['num_timesteps'],
        checkpoint_sha256=native['checkpoint']['sha256'],native_guard_patch=rt.guard['patch_version'],
        fixed_cap_latency_nonincrease=True,fixed_cap_completion_nonincrease=True)
    return dict(raw=raw,refined=ref,raw_trace=tr,refined_trace=rf,audit=audit,segments=segments)

def compare_reference(result,expected,rec):
    checks=[]
    for stage,key in [('Raw','raw'),('Refined','refined')]:
        actual=result[key];old=expected[stage]
        for name in ('map_id','map_sha256','initial_pair_id','checkpoint_sha256'):
            require(str(actual[name])==str(old[name]),'Reference identity mismatch: '+name)
        require(int(actual['checkpoint_step'])==int(float(old['checkpoint_step']))==FINAL_STEPS,'Reference checkpoint step mismatch.')
        require(V.truth(actual['is_success'])==V.truth(old['is_success']),'Existing Test success mismatch.')
        pairs=[(V.T,'T_sec' if 'T_sec' in old else V.T),(V.LW,'Lw_sec' if 'Lw_sec' in old else V.LW),('steps','steps'),('turn_count','turns' if 'turns' in old else 'turn_count')]
        if 'Tdagger_sec' in old:pairs.extend([(E.FIXED_T,'Tdagger_sec'),(E.FIXED_LW,'Ltilde_sec')])
        elif E.FIXED_T in old:pairs.extend([(E.FIXED_T,E.FIXED_T),(E.FIXED_LW,E.FIXED_LW)])
        for ak,ok in pairs:
            a,b=V.num(actual.get(ak)),V.num(old.get(ok))
            require((a is None and b is None) or (a is not None and b is not None and abs(a-b)<=ATOL),f'Existing Test native replay mismatch {stage} {ak}: {a} vs {b}')
            checks.append(dict(map_id=rec['map_id'],stage=stage,metric=ak,actual=a,expected=b,absolute_difference=abs(a-b) if a is not None else None,tolerance=ATOL))
    return checks


def expected_evaluated_map(root,key,split,rec):
    """Timing-only comparator. Reads committed target results after evaluation.

    Do not call during protocol review or CHECK. No policy rollout or write.
    """
    split={'new900':'replication','validation180':'validation'}.get(split,split)
    require(split in ('validation','replication'),'Unsupported target split.')
    base=Path(root)/OUT/'policies'/key
    receipt=read(base/'complete.json');binding=read(base/'binding.json')
    require(receipt['state']=='completed' and receipt['policy']==key and receipt['binding_sha256']==digest(binding),'Target policy completion/binding differs.')
    cp=binding['native']['checkpoint'];require(sha(cp['path'])==cp['sha256'],'Timing model weights changed.')
    target=base/split;dataset=read(target/'complete.json')
    entry=next(x for x in receipt['datasets'] if x['split']==split)
    require(sha(target/'complete.json')==entry['sha256'],'Target dataset receipt changed.')
    folder=target/'maps'/V.map_key(rec);map_receipt=read(folder/'complete.json')
    expected_id=digest(dict(dataset=dataset['identity'],map_id=rec['map_id'],sha256=rec['sha256'],initial_pair_id=rec['initial_pair_id']))
    require(map_receipt['identity']==expected_id,'Target map identity changed.')
    for n,h in map_receipt['files'].items():require(sha(beneath(folder/n,folder))==h,'Target map artifact changed: '+n)
    output={}
    for stage,key2 in [('Raw','raw'),('Refined','refined')]:
        row=read(folder/(key2+'_metrics.json'))
        require(row['checkpoint_sha256']==cp['sha256'] and row['map_sha256']==rec['sha256'] and row['initial_pair_id']==rec['initial_pair_id'],'Target score provenance differs.')
        output[stage]=dict(success=int(V.truth(row['is_success'])),T=float(row[E.FIXED_T]),L=float(row[E.FIXED_LW]))
    return output
