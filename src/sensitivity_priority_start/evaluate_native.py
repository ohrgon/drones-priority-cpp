"""CPU inference on an explicit priority array and initial condition, with frozen native replay."""
from __future__ import annotations

import csv
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys

NEW = 'newmaps_replication_cpu_v1_1_final'
ABC = 'abc_relaxed_b124_cpu_v1'
RATIO = 'ratio_controls_cpu_v1_1'
T_STRAIGHT = 16 / 11.462
T_TURN = 16 / 5.670
TOL = 2e-6
MOVES = ((-1,0),(0,1),(1,0),(0,-1))


def catalog():
    items = [('BCD','BCD',None,None), ('WLG','WLG',None,None)]
    items.extend((f'Sweep-{shape}-{corner}-{axis}', 'Sweep', None, None)
                 for shape in ('full','trimmed') for corner in ('NW','NE','SW','SE')
                 for axis in ('rows','columns'))
    items.extend((f'strict_seed{seed}','Strict',0,seed) for seed in (8,42,77))
    items.append(('straight','Strict-rule',0,None))
    items.extend((f'B{budget}_seed{seed}','Relaxed',budget,seed)
                 for budget in (1,2,4,6) for seed in (8,42,77))
    items.append(('ratio-Strict','ratio-Strict',0,None))
    return [dict(candidate_id=name,family=family,B=budget,seed=seed,stage='Refined',order=i)
            for i,(name,family,budget,seed) in enumerate(items)]


def require(test, msg):
    if not test:
        raise ValueError(msg)


def native_module(path, name):
    require((path / (name+'.py')).is_file(), 'Native source missing: '+str(path / (name+'.py')))
    require('common' not in sys.modules or Path(sys.modules['common'].__file__).resolve() == path/'common.py',
            'Candidate evaluator must run in a fresh, package-specific Python process')
    sys.path.insert(0,str(path))
    module = importlib.import_module(name)
    require(Path(module.__file__).resolve()==path/(name+'.py'), 'Wrong native module: '+name)
    return module


def file_sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(1<<20), b''):
            h.update(part)
    return h.hexdigest()


def json_file(path):
    return json.loads(path.read_bytes())


def as_bool(value):
    if str(value).lower() in ('true','1','1.0'): return True
    if str(value).lower() in ('false','0','0.0'): return False
    raise ValueError(f'Unknown completion indicator {value!r}')


def number(row, *names, required=True):
    for key in names:
        if key in row:
            v=row[key]
            if v is None or str(v).strip().lower() in ('','none','null','nan','na'): continue
            val=float(v)
            require(math.isfinite(val),'Nonfinite '+key)
            return val
    if required: raise ValueError('Missing numerical field '+str(names))
    return None


def match_metric(label, measured, reference, tolerance=TOL):
    require(abs(measured-reference)<=tolerance, f'{label} mismatch: {measured!r} vs {reference!r}')


def native_identity(array, row):
    import numpy as np
    from map_conditions import array_hash
    require(array.shape==(50,50) and array.dtype==np.uint8 and np.max(array)<=5,'Invalid priority array')
    require(array_hash(array.tobytes(order='C'))==row['priority_sha256'],'Priority SHA mismatch')
    start=[int(row['start_r']),int(row['start_c'])]
    heading=int(row['start_heading'])
    require(all(0<=v<50 for v in start) and array[tuple(start)]>0 and 0<=heading<4,'Invalid start or heading')
    require(row['split']=='test','Sensitivity maps must belong to original Test')
    require(int(row['active_cells'])==int(np.count_nonzero(array)) and int(row['max_steps'])==5*int(row['active_cells']),
            'Active-cell count or fixed action horizon differs')
    if row['condition']=='original':
        pair=row['original_initial_pair_id']
        require(row['map_sha256']==row['priority_sha256'], 'Original map SHA mismatch')
    else:
        payload=['sensitivity-explicit-start-v1',row['map_id'],row['map_sha256'],row['condition'],
                 row['priority_sha256'],start,heading]
        pair=hashlib.sha256(json.dumps(payload,separators=(',',':')).encode()).hexdigest()
    rec=dict(row,sha256=row['priority_sha256'],map_sha256=row['priority_sha256'],initial_pair_id=pair,
             time_straight_sec=T_STRAIGHT,time_turn_sec=T_TURN)
    return rec,dict(start=start,heading=heading,pair_id=pair)


def replay(array, ic, actions, H, native):
    import numpy as np
    acts=[int(a) for a in actions]
    rows,cols=np.nonzero(array)
    r0,r1=int(rows.min()),int(rows.max())
    c0,c1=int(cols.min()),int(cols.max())
    r,c=ic['start']
    heading=ic['heading']
    mass=int(array.sum())
    seen={(r,c)}
    weight_seen=int(array[r,c])
    elapsed=weighted=0.
    turns=0
    require(len(acts)<=H,'Native route exceeds H')
    for a in acts:
        require(weight_seen<mass and 0<=a<4,'Invalid action or tail after complete')
        dr,dc=MOVES[a]
        r,c=r+dr,c+dc
        require(r0<=r<=r1 and c0<=c<=c1,'Route leaves physical bounding box')
        turns+=int(a!=heading)
        elapsed+=T_TURN if a!=heading else T_STRAIGHT
        heading=a
        w=int(array[r,c])
        if w and (r,c) not in seen:
            weight_seen+=w
            weighted+=w*elapsed
            seen.add((r,c))
    done=weight_seen==mass
    cap=H*T_TURN
    latency=(weighted+(mass-weight_seen)*cap)/mass
    finish=elapsed if done else cap
    require(done or len(acts)==H,'Native route ended incomplete before H')
    require(done==as_bool(native['is_success']),'Native completion differs from route replay')
    match_metric('native steps',len(acts),number(native,'steps'),0)
    match_metric('native turns',turns,number(native,'turns','turn_count'),0)
    match_metric('native invalid actions',0,number(native,'invalid_actions','invalid_action_count'),0)
    match_metric('native prefix time',elapsed,number(native,'elapsed_prefix_sec','prefix_elapsed_time_sec','mission_time_sec'))
    if done:
        match_metric('native time',elapsed,number(native,'T_sec','mission_time_sec'))
        match_metric('native priority delay',latency,number(native,'Lw_sec','priority_weighted_first_visit_latency_sec'))
    for value,keys in [(finish,('Tdagger_sec','fixed_cap_completion_score_sec')),
                       (latency,('Ltilde_sec','fixed_cap_weighted_first_visit_latency_sec'))]:
        exp=number(native,*keys,required=False)
        if exp is not None: match_metric(keys[0],value,exp)
    return dict(success=done,T=elapsed if done else None,Lw=latency if done else None,T_prefix=elapsed,
                T_dagger=finish,L_tilde=latency,J_dagger=.5*(finish+latency),moves=len(acts),turns=turns,
                actions=acts,remaining_priority_mass=mass-weight_seen,total_priority_mass=mass)


class NativeEvaluator:
    def __init__(self,suite_root,candidate_id):
        self.root=Path(suite_root).resolve()
        self.cfg=next(x for x in catalog() if x['candidate_id']==candidate_id)
        self.name=candidate_id
        self.family=self.cfg['family']
        self.references=None
        self.binding=None
        self.model_sha=None
        os.environ['CUDA_VISIBLE_DEVICES']=''
        if self.family=='ratio-Strict':
            self.source=native_module(self.root/RATIO,'ratio_runtime')
            self.source.N.verify_sources()
        elif self.family=='Relaxed' and self.cfg['B']!=6:
            self.source=native_module(self.root/ABC,'native_bridge')
            self.binding=self.source.resolve_policy(self.root,self.name)
            deployed=self.root/'exp_SELECTION_RELAXED_B124_CPU_v1'/'policies'/self.name/'binding.json'
            if deployed.is_file():
                old=json_file(deployed)
                cp=self.binding['native']['checkpoint']
                previous=old['native']['checkpoint']
                require(old['key']==self.name and all(cp[k]==previous[k] for k in ('sha256','num_timesteps')),
                        'ABC-deployed checkpoint differs from authenticated B native model')
            self.runtime=self.source.load_runtime_model(self.binding)
            self.model_sha=self.runtime[1]['checkpoint']['sha256']
        else:
            worker=native_module(self.root/NEW,'route_worker')
            if self.family=='Strict-rule': self.source=worker.load_rules()
            elif self.family in ('BCD','WLG','Sweep'): self.source=worker.load_classical()
            else:
                self.runtime=worker.load_ppo(self.root,self.family.lower(),self.cfg['seed'])
                self.model_sha=self.runtime[4]['checkpoint']['sha256']

    def classical(self,a,rec,ic):
        v=self.source
        problem=v.problem_from_native(v.B.reset_core(a,ic,rec['map_id']))
        if self.family=='Sweep':
            from bbox_sweep import _raw_actions, _score_prefix
            _,variant,corner,axis=self.name.split('-')
            acts=_score_prefix(problem,_raw_actions(problem,corner,axis,variant),.5)[0]
        else:
            method={'BCD':'bcd','WLG':'weighted_latency_greedy'}[self.family]
            result=v.B.classical_route(a,ic,method,map_id=rec['map_id'],seed_budget_sec=900.)
            require(not result['row']['planner_error'], 'Native planner error: '+str(result['row']['planner_error']))
            acts=result['actions']
        raw,_,_=v.native_result(a,ic,acts,rec['map_id'])
        refacts=v.refine_boundary(problem,acts,complete=as_bool(raw['is_success'])).actions
        refined,_,_=v.native_result(a,ic,refacts,rec['map_id'])
        return raw,acts,refined,refacts

    def learned(self,a,rec,ic):
        if self.binding is None:
            v,refiner,rt,model,native=self.runtime
        else:
            rt,native,model=self.runtime
            v=self.source.V
            refiner=importlib.import_module('ch5_common')
        require(rt.utils.array_hash(a)==rec['sha256'],'Native input digest differs')
        raw,tr=v.evaluate_map(rt,native,model,rec,a,ic)
        if self.binding is not None:
            raw.update(train_seed=native['seed'],job_id=native['key'],model=native['key'],B=native['B'],
                       deterministic=True,connection_refinement=False,raw_only=True)
            self.source.E._add_fixed_cap(raw,tr)
            self.source._motion_stats(raw,tr)
        ref,rf,_,_=refiner.common_refine(rt,raw,tr)
        if self.binding is not None:
            ref.update(train_seed=native['seed'],job_id=native['key'],model=native['key'],B=native['B'],
                       deterministic=True,connection_refinement=True,raw_only=False,native_config_budget_capacity=native['B'])
            self.source.E._add_fixed_cap(ref,rf)
            self.source._motion_stats(ref,rf)
        return raw,tr['actions'],ref,rf['actions']

    def evaluate(self,array,identity_row):
        rec,ic=native_identity(array,identity_row)
        if self.family in ('BCD','WLG','Sweep'):
            raw,acts,ref,refacts=self.classical(array,rec,ic)
        elif self.family in ('Strict-rule','ratio-Strict'):
            if self.family=='Strict-rule':
                mod=self.source
                raw,tr=mod.native_rollout(array,rec,'straight',0,'strict')
            else:
                mod=self.source.N
                raw,tr=self.source.native_rollout(array,rec,'strict')
            ref,rf,_,_=mod.refine_route(array,raw,tr,'strict')
            acts,refacts=tr['actions'],rf['actions']
        else:
            raw,acts,ref,refacts=self.learned(array,rec,ic)
        for native_row in (raw,ref):
            if 'map_sha256' in native_row:
                require(native_row['map_sha256']==rec['sha256'] and native_row['initial_pair_id']==ic['pair_id'],
                        'Native replay used a different map or initial condition')
            if self.model_sha:
                require(native_row.get('checkpoint_sha256')==self.model_sha,'Native checkpoint identity differs')
        raw_score=replay(array,ic,acts,rec['max_steps'],raw)
        ref_score=replay(array,ic,refacts,rec['max_steps'],ref)
        require(raw_score['success']==ref_score['success'],'Refinement changed coverage completion')
        require(all(ref_score[k]<=raw_score[k]+TOL for k in ('T_dagger','L_tilde')),'Nonmonotonic native refinement')
        if not raw_score['success']:
            require(raw_score['actions']==ref_score['actions'],'Failed route changed during refinement')
        return dict(**identity_row,**self.cfg,candidate=self.name,initial_pair_id=ic['pair_id'],
                    checkpoint_sha256=self.model_sha,time_straight_sec=T_STRAIGHT,time_turn_sec=T_TURN,
                    Z_sec=rec['max_steps']*T_TURN,raw=dict(raw_score,stage='Raw'),**ref_score)

    def file_references(self,rec):
        key=hashlib.sha256(rec['map_id'].encode()).hexdigest()[:24]
        if self.family in ('BCD','WLG','Sweep'):
            folder=self.root/'exp_BASELINE_SWEEPS_STRUCTURED_v3'/'sweep-test'/'maps'/key
            receipt=json_file(folder/'complete.json')
            self.check_ids(receipt['identity'],rec)
            require(file_sha(folder/'rows.json')==receipt['files']['rows.json'],'Baseline reference row hash differs')
            rows=[row for row in json_file(folder/'rows.json') if row['method']==self.name]
            require(len(rows)==2,'Baseline candidate stage count differs')
            return {r['stage'].title():r for r in rows}
        if self.family in ('Strict-rule','ratio-Strict'):
            straight=self.family=='Strict-rule'
            folder=self.root/('exp_SELECTORS_CPU_v2' if straight else 'exp_RATIO_CONTROLS_CPU_v1_1')/'routes'/'strict'/key
            policy='straight' if straight else 'ratio'
            rows={}
            for stage in ('Raw','Refined'):
                p=folder/f'{policy}_seed0_{stage}.json'
                receipt=json_file(p)
                ident=receipt['identity']
                self.check_ids(ident,rec)
                require((ident['policy'],ident['mask_family'],ident['rule_run_seed'],ident['stage'])==(policy,'strict',0,stage),
                        'Selector receipt candidate mismatch')
                data=json.dumps(receipt['row'],sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
                require(hashlib.sha256(data).hexdigest()==receipt['row_sha256'],'Selector row hash differs')
                rows[stage]=receipt['row']
            return rows
        if self.references is None:
            self.references=self.load_ppo_refs()
        return {stage:self.references[(rec['map_id'],stage)] for stage in ('Raw','Refined')}

    def load_ppo_refs(self):
        if self.binding is None:
            files=[(self.root/NEW/'frozen_selectors/provenance/ppo_reference_all.csv',None)]
        else:
            sources=self.binding['source_files']
            files=[]
            for stage in ('Raw','Refined'):
                choices=[Path(p) for p in sources if Path(p).name==stage.lower()+'_per_map.csv']
                require(len(choices)==1,'Authenticated B reference CSV missing or ambiguous: '+stage)
                path=choices[0]
                require(file_sha(path)==sources[str(path)],'B reference CSV hash differs')
                files.append((path,stage))
        index={}
        for path,stage in files:
            with path.open(encoding='utf-8-sig',newline='') as inp:
                for row in csv.DictReader(inp):
                    if row['split']!='test': continue
                    if stage is None and (row['mask_family'].lower()!=self.family.lower() or
                                          int(row['train_seed'])!=self.cfg['seed']): continue
                    require(row['checkpoint_sha256']==self.model_sha,'Reference checkpoint hash differs')
                    key=(row['map_id'],stage or row['stage'].title())
                    require(key not in index,'Duplicate original map/phase row')
                    index[key]=row
        return index

    @staticmethod
    def check_ids(reference,rec):
        for key in ('map_id','map_sha256','initial_pair_id'):
            require(reference[key]==rec[key], 'Reference mismatches '+key)

    def check_original(self, measured, identity_row):
        require(identity_row['condition']=='original' and measured['condition']=='original','Expected original map')
        rec=dict(identity_row,initial_pair_id=identity_row['original_initial_pair_id'])
        require(measured['candidate_id']==self.name and measured['initial_pair_id']==rec['initial_pair_id'],
                'Wrong candidate or start in replay')
        require(measured['map_id']==rec['map_id'] and measured['priority_sha256']==rec['map_sha256'],
                'Original map mismatch in replay')
        refs=self.file_references(rec)
        for stage,got in [('Raw',measured['raw']),('Refined',measured)]:
            ref=refs[stage]
            self.check_ids(ref,rec)
            done=as_bool(ref['is_success'])
            require(done==got['success'],f'{stage} historical completion differs')
            match_metric(stage+' moves',got['moves'],number(ref,'steps'),0)
            match_metric(stage+' turns',got['turns'],number(ref,'turns','turn_count'),0)
            match_metric(stage+' prefix',got['T_prefix'],number(ref,'prefix_elapsed_sec','elapsed_prefix_sec','prefix_elapsed_time_sec','mission_time_sec'))
            if done:
                match_metric(stage+' time',got['T'],number(ref,'T_sec','mission_time_sec'))
                match_metric(stage+' latency',got['Lw'],number(ref,'Lw_sec','priority_weighted_first_visit_latency_sec'))
            else:
                require(got['T'] is None and got['Lw'] is None,'Incomplete route has complete-only metrics')
            for score,keys in [('T_dagger',('Tdagger_sec','fixed_cap_completion_score_sec')),
                               ('L_tilde',('Ltilde_sec','fixed_cap_weighted_first_visit_latency_sec'))]:
                historical=number(ref,*keys,required=False)
                if historical is not None: match_metric(stage+' '+score,got[score],historical)
        return dict(map_id=rec['map_id'],candidate_id=self.name,stages_verified=['Raw','Refined'],tolerance_sec=TOL)
