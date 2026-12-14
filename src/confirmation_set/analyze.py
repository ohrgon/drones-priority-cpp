"""Frozen A1-A3/H1 plus Addendum2 A2h. Seed repeats are averaged within map."""
from __future__ import annotations
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
from common import *
from selection_core import BETAS, scored_choice
from a2h import analyze_table15

PRIMARY=('classical','rules','strict_seed8','strict_seed42','strict_seed77','relaxed_seed8','relaxed_seed42','relaxed_seed77')
TRAIN_SEEDS=(8,42,77)

def load_primary(out):
    rows=[]
    for phase in PRIMARY:
        receipt=read(Path(out)/'completed_phases'/(phase+'.json'))
        file=Path(out)/'per_phase'/(phase+'.csv')
        require(receipt['state']=='completed' and receipt['maps']==900 and sha(file)==receipt['csv_sha256'],'Primary phase not fully committed: '+phase)
        rows+=csv_read(file)
    return rows

def boot(values, strata, repeats=10000):
    values=np.asarray(values,dtype=float)
    require(len(values)==len(strata)>0 and np.isfinite(values).all(),'Invalid paired bootstrap vector.')
    rng=np.random.default_rng(SEED); estimates=np.zeros(repeats)
    groups=defaultdict(list)
    for i,s in enumerate(strata):groups[s].append(i)
    for label,indices in sorted(groups.items()):
        block=values[indices]
        estimates+=block[rng.integers(0,len(block),size=(repeats,len(block)))].sum(axis=1)
    estimates/=len(values)
    lo,hi=np.percentile(estimates,[2.5,97.5])
    return float(values.mean()),float(lo),float(hi)

def prepare(rows):
    result=defaultdict(dict)
    for r in rows:
        if r['stage']!='Refined': continue
        method=r['method'];seed=r.get('seed')
        if method in ('Strict-PPO','Relaxed-PPO'): method+='-seed'+str(int(seed))
        require(method not in result[r['map_id']],'Duplicate Refined route '+r['map_id']+' '+method)
        result[r['map_id']][method]=dict(name=method,family=r['family'],T=float(r['T']),L=float(r['L']),J=float(r['J']),success=bool(int(r['success'])),tier=r['tier'],pattern=r['pattern'],coverage_pct=float(r['coverage_pct']))
    require(len(result)==900,'A1-A3/H1 require all900 maps; no completed-only subset.')
    return result

def averaged(items,name,family):
    return dict(name=name,family=family,**{k:float(np.mean([r[k] for r in items])) for k in ('T','L','J','success','coverage_pct')},tier=items[0]['tier'],pattern=items[0]['pattern'])

def build_derived(data,names):
    all_choices=[]
    for mapid,d in data.items():
        d['Strict-mean']=averaged([d['Strict-PPO-seed'+str(s)] for s in TRAIN_SEEDS],'Strict-mean','Strict')
        d['Relaxed-mean']=averaged([d['Relaxed-PPO-seed'+str(s)] for s in TRAIN_SEEDS],'Relaxed-mean','Relaxed')
        d['Random-mean']=averaged([d['random_'+str(s)] for s in (1,2,3)],'Random-mean','Strict-rule')
        for label,pool in [('Sweep-All-J',names[2:]),('Classical18',names)]:
            chosen,sel=scored_choice([d[n] for n in pool],.5)
            d[label]=dict(chosen,name=label,selected_candidate=chosen['name'],deployable=sel['deployable'])
        for seed in TRAIN_SEEDS:
            pool=[d[n] for n in names]+[d['Strict-PPO-seed'+str(seed)],d['straight'],d['Relaxed-PPO-seed'+str(seed)]]
            require(len(pool)==21,'C21 must contain exactly21 candidates for one trained seed.')
            for beta in BETAS:
                chosen,selection=scored_choice(pool,beta)
                if beta==.5:d['C21-seed'+str(seed)]=dict(chosen,name='C21-seed'+str(seed),selected_candidate=chosen['name'],deployable=selection['deployable'])
                all_choices.append(dict(map_id=mapid,pattern=chosen['pattern'],tier=chosen['tier'],train_seed=seed,selection_beta=beta,native_training_beta=.5,deployable=int(selection['deployable']),selected_candidate=selection['selected']['name'] if selection['selected'] else '',selected_family=selection['selected']['family'] if selection['selected'] else 'none',T=chosen['T'],L=chosen['L'],J_beta=(1-beta)*chosen['T']+beta*chosen['L'],J_beta05=.5*(chosen['T']+chosen['L']),frontier_names=[x['name'] for x in selection['frontier']],frontier_families=sorted({x['family'] for x in selection['frontier']}),diagnostic_fallback=chosen['name'] if not selection['deployable'] else ''))
        d['C21-mean']=averaged([d['C21-seed'+str(s)] for s in TRAIN_SEEDS],'C21-mean','Portfolio')
    return all_choices

def mean_table(data,methods):
    result=[]
    for tier in ['all']+['tier_'+str(i) for i in range(1,6)]:
        group=[d for d in data.values() if tier=='all' or d['BCD']['tier']==tier]
        for method in methods:
            labels={'original_priority_greedy':'Submitted Priority-Greedy (Strict)',
                    'original_random':'Submitted Random (Strict; map-specific seed42)',
                    'priority':'Visited-aware priority variant (Strict)',
                    'Random-mean':'Random variant (Strict; run seeds1/2/3 mean)',
                    'straight':'Keep-heading (Strict)',
                    'C21-mean':'C21: one learned seed per run; mean of seeds8/42/77'}
            result.append(dict(scope=tier,method=method,reporting_label=labels.get(method,method),n_maps=len(group),**{k:float(np.mean([d[method][k] for d in group])) for k in ('T','L','J','success','coverage_pct')}))
    return result

def differences(data):
    tests=[('A2a','straight','Strict-mean',None,('J','T','L')),('A2b','BCD','Strict-mean',None,('J','T','L')),('A2c','Classical18','Strict-mean',None,('J','T','L')),('A2d','Classical18','Relaxed-mean',None,('J','T','L')),('A2e','Classical18','BCD',None,('J','T','L'))]
    tests += [('A2f_seed'+str(s),'C21-seed'+str(s),'BCD',None,('J','T','L')) for s in TRAIN_SEEDS]
    uniform={'uniform_random','uniform_lattice','checkerboard_sparse'}
    sparse={'uniform_random','checkerboard_sparse','perlin_ridge'}
    for tier in ('tier_4','tier_5'):
        tests.append(('A2g_'+tier,'Sweep-BoundWitness','Relaxed-mean',lambda x,t=tier:x['tier']==t and x['pattern'] in uniform,('T','L')))
    pred=lambda x:x['tier'] in ('tier_1','tier_2') and x['pattern'] in sparse
    tests += [('H1_Strict','Strict-mean','Classical18',pred,('J',)),('H1_straight','straight','Classical18',pred,('J',))]
    result=[]; per_map=[]
    for label,left,right,predicate,metrics in tests:
        group=[(mapid,d) for mapid,d in sorted(data.items()) if predicate is None or predicate(d['BCD'])]
        n_expected=60 if label.startswith('H1') else 30 if label.startswith('A2g') else 900
        require(len(group)==n_expected,'Frozen subgroup count differs: '+label)
        strata=[(d['BCD']['pattern'],d['BCD']['tier']) for _,d in group]
        for metric in metrics:
            delta=np.asarray([d[left][metric]-d[right][metric] for _,d in group])
            mu,lo,hi=boot(delta,strata)
            result.append(dict(analysis=label,left=left,right=right,metric=metric,n_maps=len(group),mean_difference=mu,ci95_low=lo,ci95_high=hi,n_left_smaller=int((delta<0).sum()),n_ties=int((abs(delta)<=1e-6).sum()),bootstrap='pattern_x_tier_map_stratified_percentile',replicates=10000,bootstrap_seed=SEED,conclusion=('reproduced' if hi<0 else 'not_reproduced') if label.startswith('H1') else ''))
            per_map += [dict(analysis=label,map_id=mapid,metric=metric,left=left,right=right,difference=float(value)) for (mapid,_),value in zip(group,delta)]
    return result,per_map

def selection_summaries(choices,names):
    rows=[]; families=('BCD','WLG','Sweep','Strict','Strict-rule','Relaxed','none')
    for scope in ['all']+['tier_'+str(i) for i in range(1,6)]:
        for beta in BETAS:
            for seed in TRAIN_SEEDS:
                group=[r for r in choices if r['train_seed']==seed and r['selection_beta']==beta and (scope=='all' or r['tier']==scope)]
                for family in families:
                    rows.append(dict(scope=scope,beta=beta,seed=seed,family=family,n_maps=len(group),selected_count=sum(r['selected_family']==family for r in group),selected_fraction=np.mean([r['selected_family']==family for r in group]),frontier_fraction=np.mean([family in r['frontier_families'] for r in group])))
    combined=[]
    for scope in ['all']+['tier_'+str(i) for i in range(1,6)]:
        for beta in BETAS:
            for family in families:
                group=[r for r in rows if r['scope']==scope and r['beta']==beta and r['family']==family]
                combined.append(dict(scope=scope,beta=beta,family=family,**{k+'_'+stat:float(fun([r[k] for r in group])) for k in ('selected_fraction','frontier_fraction') for stat,fun in [('mean',np.mean),('min',np.min),('max',np.max)]}))
    return rows,combined

def selection_score_summary(choices):
    """Aggregate predeclared A3 per-map choices, keeping seed repeats separate."""
    output=[]
    for scope in ['all']+['tier_'+str(i) for i in range(1,6)]:
        for beta in BETAS:
            for metric in ('T','L','J_beta','J_beta05','deployable'):
                values={}
                for seed in TRAIN_SEEDS:
                    group=[r for r in choices if r['train_seed']==seed and r['selection_beta']==beta and (scope=='all' or r['tier']==scope)]
                    values[seed]=float(np.mean([r[metric] for r in group]))
                output.append(dict(scope=scope,selection_beta=beta,metric=metric,n_maps=900 if scope=='all' else 180,seed8=values[8],seed42=values[42],seed77=values[77],seed_mean=float(np.mean(list(values.values()))),seed_min=min(values.values()),seed_max=max(values.values())))
    return output

def analyze(out):
    out=Path(out);rows=load_primary(out);data=prepare(rows)
    first=next(iter(data)); folder=out/'routes/classical'/hashlib.sha256(first.encode()).hexdigest()[:24]
    names=read(folder/'audit.json')['candidate_names']
    choices=build_derived(data,names)
    methods=['BCD','WLG','Sweep-All-J']+['Strict-PPO-seed'+str(s) for s in TRAIN_SEEDS]+['Strict-mean']+['Relaxed-PPO-seed'+str(s) for s in TRAIN_SEEDS]+['Relaxed-mean','straight','original_priority_greedy','original_random','priority','Random-mean','Classical18','C21-mean']
    summaries=mean_table(data,methods);paired,permap=differences(data)
    selection,combined=selection_summaries(choices,names)
    scores=selection_score_summary(choices)
    a2h=analyze_table15(data)
    for name,values in [('all_candidates_raw_refined.csv',rows),('A1_method_means.csv',summaries),('A2_H1_paired_intervals.csv',paired),('A2_H1_paired_per_map.csv',permap),('A3_selection_per_map.csv',choices),('A3_selection_seedwise.csv',selection),('A3_selection_mean_range.csv',combined),('A3_selection_score_summary.csv',scores)]: csv_write(out/name,values)
    for name,values in a2h.items(): csv_write(out/('A2h_'+name+'.csv'),values)
    write(out/'PRIMARY_COMPLETE.json',dict(state='completed',completed_at=now(),maps=900,analyses=['A1','A2a-h','A3','H1'],protocol_sha256=PROTOCOL_SHA,addendum1_sha256=ADDENDUM1_SHA,addendum2_sha256=ADDENDUM2_SHA,secondary_complete=False,ratio_secondary_package='ratio_controls_cpu_v1_1',ratio_added_to_C21=False,original_selectors_added_to_C21=False,unique_primary_routes_per_map=31,selection_tie_rule='complete_then_Pareto_then_fixed_J_then_fixed_candidate_order',bootstrap_unit='map',bootstrap_strata='pattern_x_tier',bootstrap_replicates=10000,bootstrap_seed=SEED,limitations='Same generator/distribution; only Synthetic; no claim of out-of-distribution generalization.'))
    safe_upload(out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();analyze(a.out)
