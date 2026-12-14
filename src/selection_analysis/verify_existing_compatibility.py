"""Check old Test720/OSM500 choices and means without rerunning bootstrap.

This tool refuses nonhistorical splits and never accesses New900 artifacts.
"""
import csv
import hashlib
import json
from pathlib import Path
import selection_abc as S


def run(base):
    base=Path(base);source=base/'inputs/normalized_candidate_scores.csv'
    panels,_,_=S.load_normalized(source)
    if set(panels)!={('validation','synthetic'),('test','synthetic'),('test','osm')}:
        raise ValueError('Only historical Validation180, Test720 and OSM500 are allowed.')
    if {k:len(v) for k,v in panels.items()}!={('validation','synthetic'):180,('test','synthetic'):720,('test','osm'):500}:
        raise ValueError('Historical map membership counts differ.')
    prior=base/'previous_v1_existing_results'
    with (prior/'condition_summary.csv').open(encoding='utf-8-sig') as f:
        expected={(r['source'],float(r['lambda_']),r['condition']):r for r in csv.DictReader(f)
                  if r['seed']=='mean' and r['condition'] in ('A','B','C6')}
    with (prior/'selected_routes.csv').open(encoding='utf-8-sig') as f:
        selected={(r['source'],float(r['lambda_']),r['condition'],r['seed'],r['map_id']):r
                  for r in csv.DictReader(f) if r['condition'] in ('A','B','C6')}
    checks=[];n_choices=0;choices={};missing={}
    for lam in S.LAMBDAS:
        aa,_,miss=S.fixed_selection(panels[('validation','synthetic')],S.A_candidate_names('C6'),lam,allow_incomplete=True)
        choices[str(lam)]=aa;missing[str(lam)]=miss
        if miss!={'Strict_seed42':180}:raise ValueError('Unexpected provisional old Validation membership.')
        for dom in ('synthetic','osm'):
            panel=panels[('test',dom)];ids=sorted(panel)
            conditions={
                'A':{'deterministic':[S.Choice(panel[m][aa]) if panel[m][aa].success else S.Choice(None,panel[m][aa]) for m in ids]},
                'B':{'deterministic':[S.select([panel[m][n] for n in S.N18],lam) for m in ids]},
                'C6':{str(s):[S.select([panel[m][n] for n in S.candidate_names(s)],lam) for m in ids] for s in S.SEEDS}}
            for condition,ss in conditions.items():
                _,actual=S.describe(ss,lam);old=expected[(dom,lam,condition)]
                for metric in ('all_T','all_L','all_J','complete','completion_rate'):
                    difference=abs(actual[metric]-float(old[metric]))
                    checks.append(dict(domain=dom,lambda_=lam,condition=condition,metric=metric,abs_difference=difference))
                    if difference>2e-6:raise ValueError('Historical mean changed: '+str(checks[-1]))
                for seed,cc in ss.items():
                    for mid,c in zip(ids,cc):
                        before=selected[(dom,lam,condition,seed,mid)]
                        if before['selected_name']!=(c.selected.name if c.selected else '') or before['diagnostic_name']!=(c.diagnostic.name if c.diagnostic else ''):
                            raise ValueError('Historical chosen route changed.')
                        n_choices+=1
    result=dict(state='passed',version='abc_analysis_v1_1_20261202',old_data_only=True,
        actual_new900_results_read=False,bootstrap_rerun=False,n_numeric_checks=len(checks),
        n_chosen_routes_checked=n_choices,max_abs_difference=max(x['abs_difference'] for x in checks),
        A_choices=choices,provisional_missing_validation=missing,
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        implementation_sha256=hashlib.sha256((base/'selection_abc.py').read_bytes()).hexdigest(),checks=checks)
    (base/'existing_compatibility_v1_1.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    r=run(Path(__file__).resolve().parent)
    print(json.dumps({k:v for k,v in r.items() if k!='checks'},indent=2))
