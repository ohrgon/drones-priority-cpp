"""Predeclared four ratio contrasts; pointwise map bootstrap, no C21 changes."""
from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import numpy as np
from common import *

COMPARISONS=(('ratio-Strict','Strict-PPO'),('ratio-Strict','straight'),
             ('ratio-Relaxed','Relaxed-PPO'),('ratio-Relaxed','WLG'))

def bootstrap(values,strata):
    values=np.asarray(values,dtype=float);require(np.isfinite(values).all(),'Invalid paired scores')
    rng=np.random.default_rng(20261201);estimates=np.zeros(10000);groups=defaultdict(list)
    for i,key in enumerate(strata):groups[key].append(i)
    for label,indices in sorted(groups.items()):
        v=values[indices];estimates+=v[rng.integers(0,len(v),size=(10000,len(v)))].sum(axis=1)
    estimates/=len(values);lo,hi=np.percentile(estimates,[2.5,97.5])
    return float(lo),float(hi)

def normalized(r,method,T,L,success):
    return dict(map_id=r['map_id'],map_sha256=r['map_sha256'],initial_pair_id=r['initial_pair_id'],
                source=r['source'],split=r['split'],pattern=r['pattern'],tier=r['tier'],method=method,
                T=float(T),L=float(L),J=.5*(float(T)+float(L)),success=float(success),seed=r.get('train_seed',r.get('seed','')))

def references(root,new_out,issues=None):
    issues=[] if issues is None else issues
    result=[]
    for r in csv_read(PACKAGE/'frozen_selectors/provenance/ppo_reference_all.csv'):
        if r['stage']=='Refined':result.append(normalized(r,r['mask_family']+'-PPO',r['Tdagger_sec'],r['Ltilde_sec'],r['is_success']))
    path=Path(root)/'exp_SELECTORS_CPU_v2/refined_per_run.csv'
    def optional_rows(path,source):
        # Completed evaluation and available export CSV are distinct states.
        # Missing reference files suppress only the affected paired comparison.
        try:
            rows=csv_read(path)
        except OSError as exc:
            issues.append(dict(source=source,path=str(path),state='missing' if not path.exists() else 'unreadable',
                               error_type=type(exc).__name__,error=str(exc),comparison_available=False))
            return []
        issues.append(dict(source=source,path=str(path),state='available',rows=len(rows),comparison_available=True))
        return rows
    for r in optional_rows(path,'existing_selector_straight'):
        if r['mask_family']=='strict' and r['policy']=='straight':result.append(normalized(r,'straight',r['Tdagger_sec'],r['Ltilde_sec'],r['is_success']))
    for phase in ('sweep-validation','sweep-test'):
        path=Path(root)/'exp_BASELINE_SWEEPS_STRUCTURED_v3'/phase/'per_map.csv'
        for r in optional_rows(path,'existing_baseline_'+phase):
            if r['method']=='WLG' and r['stage'].lower()=='refined':
                result.append(normalized(r,'WLG',r['fixed_cap_completion_score_sec'],r['fixed_cap_weighted_first_visit_latency_sec'],r['is_success']))
    if (Path(new_out)/'PRIMARY_COMPLETE.json').is_file():
        phases=('classical','rules','strict_seed8','strict_seed42','strict_seed77',
                'relaxed_seed8','relaxed_seed42','relaxed_seed77')
        for phase in phases:
            receipt=read(Path(new_out)/'completed_phases'/(phase+'.json'))
            path=Path(new_out)/'per_phase'/(phase+'.csv')
            require(receipt.get('state')=='completed' and receipt.get('maps')==900
                    and sha(path)==receipt.get('csv_sha256'),'New900 committed reference phase differs: '+phase)
            for r in csv_read(path):
                if r['stage']=='Refined' and r['method'] in ('Strict-PPO','Relaxed-PPO','straight','WLG'):
                    result.append(normalized(r,r['method'],r['T'],r['L'],r['success']))
    return result

def summarize(root,out,rows,new_out,complete_scopes):
    refined=[normalized(r,r['method'],r['Tdagger_sec'],r['Ltilde_sec'],r['is_success']) for r in rows if r['stage']=='Refined']
    reference_sources=[];refs=references(root,new_out,issues=reference_sources);by_ref=defaultdict(list)
    for r in refs:by_ref[(r['split'],r['source'],r['map_id'],r['method'])].append(r)
    ratio={(r['split'],r['source'],r['map_id'],r['method']):r for r in refined}
    summaries=[];comparisons=[];pairs=[];coverage=[]
    for split,source,expected in [('validation','synthetic',180),('test','synthetic',720),('test','osm',500),('replication','synthetic',900)]:
        for method in ('ratio-Strict','ratio-Relaxed'):
            group=[r for r in refined if r['split']==split and r['source']==source and r['method']==method]
            if group:
                summaries.append(dict(split=split,source=source,method=method,stage='Refined',n_maps=len(group),expected_maps=expected,
                    complete=int(len(group)==expected),success_rate=float(np.mean([r['success'] for r in group])),
                    **{k+'_mean':float(np.mean([r[k] for r in group])) for k in ('T','L','J')},
                    scoring='all_maps_failure_inclusive',selection_portfolio_member=False))
        for left,right in COMPARISONS:
            group=sorted([r for r in refined if r['split']==split and r['source']==source and r['method']==left],key=lambda r:r['map_id'])
            paired=[];missing=[]
            for l in group:
                rr=by_ref[(split,source,l['map_id'],right)]
                required=3 if right.endswith('-PPO') else 1
                if len(rr)!=required or (required==3 and {int(float(r['seed'])) for r in rr}!={8,42,77}):
                    missing.append(l['map_id']);continue
                require(all((r['map_sha256'],r['initial_pair_id'])==(l['map_sha256'],l['initial_pair_id']) for r in rr),'Paired reference identity differs')
                mean={k:float(np.mean([r[k] for r in rr])) for k in ('T','L','J','success')}
                paired.append((l,mean))
            coverage.append(dict(split=split,source=source,left=left,right=right,n_ratio_maps=len(group),expected_maps=expected,
                                 paired_maps=len(paired),missing_reference_maps=missing,
                                 state='complete' if len(paired)==expected else 'incomplete',
                                 comparison_available=len(paired)==expected,
                                 note='PPO contrast requires all three seeds. Missing seed42 Validation is reported, not silently replaced by two seeds.'))
            if len(paired)!=expected:continue
            strata=[(l['pattern'],l['tier']) if source=='synthetic' else ('osm','all') for l,r in paired]
            for metric in ('J','T','L'):
                delta=np.array([l[metric]-r[metric] for l,r in paired]);lo,hi=bootstrap(delta,strata)
                comparisons.append(dict(split=split,source=source,left=left,right=right,metric=metric,n_maps=expected,
                    mean_difference=float(delta.mean()),ci95_low=lo,ci95_high=hi,n_left_smaller=int((delta<0).sum()),
                    left_completion_rate=float(np.mean([l['success'] for l,r in paired])),
                    right_completion_rate=float(np.mean([r['success'] for l,r in paired])),
                    bootstrap_replicates=10000,bootstrap_seed=20261201,bootstrap_unit='map',
                    strata='pattern_x_tier' if source=='synthetic' else 'none',interval='pointwise_unadjusted',
                    analysis_status='predeclared_secondary' if split=='replication' else 'existing_data_evaluation'))
                pairs.extend(dict(split=split,source=source,map_id=l['map_id'],left=left,right=right,metric=metric,
                                  difference=float(d),left_value=l[metric],right_value=r[metric]) for (l,r),d in zip(paired,delta))
    csv_write(Path(out)/'summary.csv',summaries);csv_write(Path(out)/'paired_comparison.csv',comparisons)
    csv_write(Path(out)/'paired_comparison_per_map.csv',pairs)
    write(Path(out)/'reference_coverage.json',dict(contrasts=coverage,reference_sources=reference_sources,
          complete_scopes=complete_scopes,at=now(),missing_references_are_not_zero=True,
          note='Missing external CSVs do not stop route evaluation. A contrast is emitted only with its complete expected reference set.'))
