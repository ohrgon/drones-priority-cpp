"""Verify independently computed outputs against the supplied old-data preview."""
import argparse,collections,csv,hashlib,json
from pathlib import Path

def verify(results,preview,out):
    results=Path(results);preview=Path(preview)
    d=json.loads((results/'analysis_report.json').read_text())
    e=json.loads((preview/'abc_preview_summary.json').read_text())
    checks=[]
    for dom in ('synthetic','osm'):
        pairs=[('B - A','B - A'),('C - A','C6 - A'),('C - B','C6 - B'),
               ("C - B'",'C6 - Bplus'),("C' - B'",'C6plus - Bplus'),("B' - B",'Bplus - B')]
        for old,new in pairs:
            ex=e[f'{dom}|{old}']
            r=next(r for r in d['domains']['test|'+dom]['lambda']['0.5']['paired'][new]['metrics']
                   if r['metric']=='J' and r['scope']=='joint_success_all_seeds')
            for a,b in [('mean','mean_difference'),('lo','ci_low'),('hi','ci_high'),('rel','relative_percent')]:
                checks.append(dict(domain=dom,comparison=new,metric=a,expected=ex[a],actual=r[b],abs_difference=abs(ex[a]-r[b])))
        changes=collections.Counter(r['switch_count'] for r in csv.DictReader(open(results/'lambda_switches.csv',encoding='utf-8-sig')) if r['source']==dom)
        for k,n in e[dom+'|lambda_changes'].items():
            checks.append(dict(domain=dom,comparison='lambda_switch_count',metric=k,expected=n,actual=changes[k],abs_difference=abs(n-changes[k])))
    orig={(r['pattern'],r['tier']):r for r in csv.DictReader(open(preview/'type_selection_synthetic_C_lambda05.csv',encoding='utf-8-sig'))}
    new={(r['pattern'],r['tier']):r for r in csv.DictReader(open(results/'type_selection_synthetic_C6_lambda05.csv',encoding='utf-8-sig'))}
    typediffs=[]
    for k,r in orig.items():
        for fam in ['BCD','WLG','Zigzag','Strict','Relaxed']:
            if int(r[fam])!=int(new[k][fam]):typediffs.append([k,fam,r[fam],new[k][fam]])
        if r['top_family']!=new[k]['top_family']:typediffs.append([k,'top_family',r['top_family'],new[k]['top_family']])
    report=dict(independent_implementation=True,new900_results_read=False,input_csv_sha256=d['input_sha256'],
        results_origin='stored_v1_historical_results_not_regenerated_by_this_checker',
        preview_summary_sha256=hashlib.sha256((preview/'abc_preview_summary.json').read_bytes()).hexdigest(),
        checker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        n_numeric_checks=len(checks),max_abs_difference=max(r['abs_difference'] for r in checks),
        numeric_pass=all(r['abs_difference']<=2e-6 for r in checks),
        type_integer_differences=[r for r in typediffs if r[1]!='top_family'],
        type_top_label_differences=[r for r in typediffs if r[1]=='top_family'],checks=checks)
    Path(out).write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--results',default='previous_v1_existing_results');p.add_argument('--preview',default='preview_reference');p.add_argument('--output',default='preview_crosscheck_v1_1.json')
    a=p.parse_args();r=verify(a.results,a.preview,a.output)
    print(json.dumps({k:v for k,v in r.items() if k!='checks'},indent=2))
