"""Sensitivity report on saved routes. Python 3.10+, standard library only."""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import tempfile
from array import array
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

SEEDS = (8, 42, 77)
BUDGETS = (1, 2, 4, 6)
CONDITIONS = ('original', 'flat', 'binary', 'relocate5', 'opposite', 'random')
LAMBDAS = (0.5, 0.0, 0.25, 0.75, 1.0)
TOL = 1e-6
SWEEPS = tuple(f'Sweep-{shape}-{corner}-{axis}' for shape in ('full', 'trimmed')
               for corner in ('NW', 'NE', 'SW', 'SE') for axis in ('rows', 'columns'))
N18 = ('BCD', 'WLG') + SWEEPS
STRICT = tuple(f'strict_seed{s}' for s in SEEDS)
RELAXED = tuple(f'B{b}_seed{s}' for b in BUDGETS for s in SEEDS)
CANDIDATES = N18 + STRICT + ('straight',) + RELAXED + ('ratio-Strict',)
NBOOT = 10000
BSEED = 20261201
DEFAULT_ROOT = Path('exp_SENSITIVITY_CPU_v1')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_text(path, text):
    with tempfile.NamedTemporaryFile('w', dir=path.parent, encoding='utf-8', delete=False) as f:
        f.write(text)
        tmp = f.name
    os.replace(tmp, path)


def write_table(path, rows, fields_if_empty):
    fields = list(dict.fromkeys(k for row in rows for k in row)) or fields_if_empty
    with tempfile.NamedTemporaryFile('w', dir=path.parent, encoding='utf-8-sig', newline='', delete=False) as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)
        tmp = f.name
    os.replace(tmp, path)


def boolean(raw):
    if str(raw).lower() in ('true', '1', '1.0'): return True
    if str(raw).lower() in ('false', '0', '0.0'): return False
    raise ValueError(f'Unrecognized boolean {raw!r}')


def number(raw):
    v = float(raw)
    if not math.isfinite(v) or v < 0: raise ValueError(f'Invalid duration {raw}')
    return v


def field(row, *keys):
    for k in keys:
        if k in row and row[k] not in ('', None): return row[k]
    raise ValueError('Missing input column/value: ' + '/'.join(keys))


def load_conditions(path):
    metadata = {}
    info = {}
    with path.open(encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            mid, cond = r['map_id'], r['condition']
            domain = field(r, 'source', 'domain').lower()
            if domain not in ('synthetic', 'osm') or cond not in CONDITIONS or (mid, cond) in info:
                raise ValueError(f'Invalid or duplicate map-condition {mid}/{cond}/{domain}')
            st = (domain, r.get('pattern', ''), r.get('tier', ''))
            if mid in metadata and st != metadata[mid]: raise ValueError(f'Map metadata changed: {mid}')
            metadata[mid] = st
            info[mid,cond] = r
    groups = Counter((v[1],v[2]) for v in metadata.values() if v[0]=='synthetic')
    if (len(metadata)!=280 or len(info)!=1680 or len(groups)!=90 or set(groups.values())!={2}
            or sum(v[0]=='osm' for v in metadata.values())!=100):
        raise ValueError('Expected all 1,680 CHECK rows, 90 Synthetic strata of 2 and 100 OSM maps')
    return metadata, info


@dataclass(frozen=True)
class Route:
    name: str
    ok: bool
    t: float
    l: float

    def j(self, lam):
        return (1-lam)*self.t + lam*self.l


def canon(s):
    if s in CANDIDATES: return s
    m = re.fullmatch(r'Strict_seed(8|42|77)', s)
    if m: return 'strict_seed'+m[1]
    m = re.fullmatch(r'Relaxed_B([1246])_seed(8|42|77)', s)
    if m: return 'B'+m[1]+'_seed'+m[2]
    raise ValueError(f'Unknown candidate {s!r}')


def load_routes(path, info):
    rows = defaultdict(dict)
    with path.open(encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            key = (r['map_id'], r['condition'])
            name = canon(field(r, 'candidate_id', 'candidate'))
            if key not in info or name in rows[key]: raise ValueError(f'Unknown map-condition or duplicate route {key}/{name}')
            if r.get('stage') and r['stage'].lower()!='refined': raise ValueError('Expected Refined routes')
            ok = boolean(r['success'])
            t = number(field(r,'T_pen','T_dagger')); l = number(field(r,'Lw_pen','L_tilde'))
            if ok and (abs(number(r['T'])-t)>2e-6 or abs(number(r['Lw'])-l)>2e-6):
                raise ValueError(f'Successful route has conflicting penalized/unpenalized times: {key}/{name}')
            rows[key][name] = Route(name, ok, t, l)
    return rows


def read_a(path):
    if path is None or not path.is_file(): return None, {}, 'formal Annex 4 analysis_report.json not available'
    with path.open(encoding='utf-8-sig') as f: r = json.load(f)
    group = r.get('primary')
    if (r.get('profile')!='confirmatory' or group not in ('C6','C23')
            or r.get('missing_validation_configurations') or r.get('schema_version',0)<2):
        return None, {}, 'Annex 4 file is provisional or lacks a complete formal A result'
    pool = set(N18+STRICT+tuple(x for x in RELAXED if group=='C23' or x.startswith('B6_')))
    allowed = {canon(x) for x in r.get('A_candidate_names',[])}
    if allowed != pool or r.get('A_candidate_count') != len(pool): raise ValueError('Annex 4 A candidate roster mismatch')
    choices = {float(k):canon(v) for k,v in r['A_choices'].items()}
    if set(LAMBDAS)!=set(choices) or not set(choices.values())<=pool: raise ValueError('Invalid Annex 4 validation A choices')
    return group, choices, ''


def mean(values):
    return math.fsum(values)/len(values) if values else None


def choose(panel, names, lam):
    """Same fixed order and successive absolute tie tests as Annex 4 select()."""
    if any(n not in panel for n in names): return None
    allrows = [panel[n] for n in names]
    valid = [r for r in allrows if r.ok]
    if not valid:
        target = min(r.j(lam) for r in allrows)
        return next(r for r in allrows if r.j(lam)<=target+TOL)  # failure-only diagnostic
    for key in (lambda r:r.j(lam), lambda r:r.t, lambda r:r.l):
        target = min(map(key, valid))
        valid = [r for r in valid if key(r)<=target+TOL]
    return valid[0]


# A cache of bootstrap multiplicities saves repeated sampling for thousands of
# paired estimates on the same maps. Columns are packed in wide integer slots.
# Each slot is one bootstrap replicate, so scalar multiplication and addition
# compute independent replicate totals. Slot width precludes carry. Inputs use
# the exact power-of-two denominators of Python floats (no time rounding).
@lru_cache(maxsize=3)
def weight_columns(group_sizes, reps, width):
    rng = random.Random(BSEED)
    n = sum(group_sizes)
    counts = [bytearray(reps) for _ in range(n)]  # n <= 180
    start = 0
    for size in group_sizes:
        if size==1:
            counts[start][:] = b'\x01'*reps
        else:
            for k in range(reps):
                for _ in range(size): counts[start+rng.randrange(size)][k] += 1
        start += size
    packed = []
    for c in counts:
        buf = bytearray(reps*width)
        buf[::width] = c
        packed.append(int.from_bytes(buf,'little'))
    return tuple(packed)


_interval_cache = {}


def interval(values, strata, reps=NBOOT):
    if not values: return (None,None)
    if min(values)==max(values): return (values[0],values[0])
    # Inputs are in stratum order, preserving map_id order within a stratum.
    if list(strata)!=sorted(strata): raise ValueError('Invalid bootstrap strata order')
    sizes = tuple(Counter(strata).values())
    signature = (sizes, reps, hashlib.sha256(array('d', values).tobytes()).digest())
    if signature in _interval_cache: return _interval_cache[signature]
    parts = [v.as_integer_ratio() for v in values]; denom=max(d for _,d in parts)
    nums = [a*(denom//d) for a,d in parts]; offset=min(nums); n=len(nums)
    width=max(10, ((n*(max(nums)-offset)).bit_length()+7)//8)
    cols = weight_columns(sizes, reps, width)
    value = sum((a-offset)*c for a,c in zip(nums,cols))
    data = value.to_bytes(width*reps,'little')
    samples = sorted(int.from_bytes(data[i:i+width],'little') for i in range(0,len(data),width))
    def quantile(q):
        pos=(reps-1)*q; k=int(pos); frac=pos-k
        low=(samples[k]+offset*n)/(n*denom)
        high=(samples[min(k+1,reps-1)]+offset*n)/(n*denom)
        return low+(high-low)*frac
    result = quantile(.025),quantile(.975)
    _interval_cache[signature] = result
    return result


def load_vector(group_routes, metric, complete_only=False):
    if any(r is None for r in group_routes): return None
    if complete_only and not all(r.ok for r in group_routes): return None
    if metric=='completion': return mean([int(r.ok) for r in group_routes])
    if metric=='T': return mean([r.t for r in group_routes])
    if metric=='Lw': return mean([r.l for r in group_routes])
    raise ValueError(metric)


def collect(values, metric, lam):
    if metric=='J': return mean([r.j(lam) for r in values])
    return load_vector(values,metric)


def complete(rows): return all(r.ok for r in rows)


def observed(rows): return all(r is not None for r in rows)


def rank(values):
    # Standard competition rank, equal means share a rank.
    return {k:1+sum(vv<v for vv in values.values()) for k,v in values.items()}


def stratum(metadata, mid):
    dom,pat,tier=metadata[mid]
    return (pat,tier) if dom=='synthetic' else ('osm','all')


def summarize(group, ids, lam):
    n_valid=sum(observed(group[m]) for m in ids)
    info={'expected_maps':len(ids),'observed_maps':n_valid,'n_complete_all_seeds':None}
    if not ids or n_valid!=len(ids):
        return dict(info,status='not_estimable_empty_domain' if not ids else 'held_missing_route')
    joint=[m for m in ids if complete(group[m])]
    info.update(status='ok',n_complete_all_seeds=len(joint),completion_rate=mean([collect(group[m],'completion',lam) for m in ids]))
    for metric in ('T','Lw','J'):
        info[metric+'_failure_inclusive_mean_sec']=mean([collect(group[m],metric,lam) for m in ids])
        info[metric+'_all_seeds_complete_mean_sec']=mean([collect(group[m],metric,lam) for m in joint])
        per_seed=[mean([collect([group[m][s]],metric,lam) for m in ids if group[m][s].ok]) for s in range(len(group[ids[0]]))]
        info[metric+'_mean_of_seed_complete_means_sec']=None if any(x is None for x in per_seed) else mean(per_seed)
    return info


def paired_table(lhs, rhs, ids, metadata, lam, include_completion=True):
    n_valid=sum(observed(lhs[m]) and observed(rhs[m]) for m in ids)
    common={'expected_maps':len(ids),'observed_maps':n_valid}
    if n_valid!=len(ids) or not ids: return [dict(common,status='held_missing_route' if ids else 'not_estimable_empty_domain')]
    joint=[m for m in ids if complete(lhs[m]) and complete(rhs[m])]
    out=[]
    for scope,mids,metrics in [('all',ids,('T','Lw','J')+(('completion',) if include_completion else ())),('common_complete',joint,('T','Lw','J'))]:
        for metric in metrics:
            x=[collect(lhs[m],metric,lam) for m in mids]; y=[collect(rhs[m],metric,lam) for m in mids]
            ds=[a-b for a,b in zip(x,y)]; strata=[stratum(metadata,m) for m in mids]
            lo,hi=interval(ds,strata); ref=mean(y); diff=mean(ds)
            out.append(dict(common,status='ok' if mids else 'no_common_completions',metric=metric,scope=scope,n_maps=len(mids),mean_difference=diff,ci95_low=lo,ci95_high=hi,reference_mean=ref,relative_percent=(100*diff/ref if ref else None)))
    return out


def set_candidates(name):
    if name in CANDIDATES: return ((name,),)
    if name=='Sweep-All-J': return (SWEEPS,)
    if name=='Strict-mean3': return tuple((x,) for x in STRICT)
    if name=='Relaxed-bestB-mean3': return tuple(tuple(f'B{b}_seed{s}' for b in BUDGETS) for s in SEEDS)
    b=int(re.fullmatch(r'Relaxed-B([1246])-mean3',name)[1]);return tuple((f'B{b}_seed{s}',) for s in SEEDS)


EXTRA_METHODS=('Sweep-All-J','Strict-mean3')+tuple(f'Relaxed-B{b}-mean3' for b in BUDGETS)+('Relaxed-bestB-mean3',)
RANK_GROUPS={'candidate_35':CANDIDATES,'settings_seed_mean':('BCD','WLG')+SWEEPS+('straight','ratio-Strict','Strict-mean3')+tuple(f'Relaxed-B{b}-mean3' for b in BUDGETS),
             'five_families_Relaxed_B6':('BCD','WLG','Sweep-All-J','Strict-mean3','Relaxed-B6-mean3'),
             'five_families_Relaxed_selectB':('BCD','WLG','Sweep-All-J','Strict-mean3','Relaxed-bestB-mean3')}


def selections(rows,mids,cond,pools,lam):
    return {m:tuple(choose(rows.get((m,cond),{}),candidates,lam) for candidates in pools) for m in mids}


def view(block,i): return {m:(rs[i],) for m,rs in block.items()}


def family(name):
    if name in SWEEPS:return 'Zigzag'
    if name in STRICT:return 'Strict PPO'
    if name in RELAXED:return 'Relaxed PPO'
    return name


def assembly(conditions,routes,abc_report,out):
    out.mkdir(parents=True,exist_ok=True)
    meta,info=load_conditions(conditions); rows=load_routes(routes,info)
    primary,a_choices,abc_message=read_a(abc_report)
    tables=defaultdict(list)
    domains={d:sorted((m for m in meta if meta[m][0]==d),key=lambda m:(stratum(meta,m),m)) for d in ('synthetic','osm')}
    # Missing/held cells must be visible even when every result for a candidate is absent.
    for cond in CONDITIONS:
        for d,allids in domains.items():
            for name in CANDIDATES:
                missing=[m for m in allids if name not in rows.get((m,cond),{})]
                tables['route_coverage'].append(dict(condition=cond,domain=d,candidate=name,n_expected=len(allids),n_observed=len(allids)-len(missing),missing_map_ids='|'.join(missing)))
    for d,allids in domains.items():
        for cond in CONDITIONS:
            ids=[m for m in allids if cond!='relocate5' or int(field(info[m,'relocate5'],'relocate_m','m','relocate5_m'))>=1]
            base={'domain':d,'condition':cond}
            tables['condition_denominators'].append(dict(base,n_all=len(allids),n_eligible=len(ids),n_no_grade5=sum(int(info[m,cond]['level5_count'])==0 for m in allids),
                n_relocate_m_zero=sum(int(field(info[m,'relocate5'],'relocate_m','m','relocate5_m'))==0 for m in allids),
                n_start_unchanged=sum(boolean(field(info[m,cond],'start_same_as_original','same_start','start_unchanged','same_start_cell','start_cell_unchanged')) for m in allids) if cond in ('opposite','random') else None))
            ranks={};baseline={}
            for name in CANDIDATES+EXTRA_METHODS:
                pools=set_candidates(name); left=selections(rows,ids,cond,pools,.5)
                summary=summarize(left,ids,.5); tables['method_summary'].append(dict(base,method=name,**summary))
                rgt=left if cond=='original' else selections(rows,ids,'original',pools,.5)
                original=summary if cond=='original' else summarize(rgt,ids,.5)
                if summary['status']=='ok': ranks[name]=summary
                if original['status']=='ok': baseline[name]=original
                if cond=='original':continue
                for rr in paired_table(left,rgt,ids,meta,.5):
                    tables['paired_vs_original'].append(dict(base,method=name,priority_weights_changed=(cond in ('flat','binary','relocate5') and rr.get('metric') in ('Lw','J')),**rr))
            for rank_type,methods in RANK_GROUPS.items():
                complete_roster=all(n in ranks and n in baseline for n in methods)
                for metric in ('T','Lw','J'):
                    k=metric+'_failure_inclusive_mean_sec'; current=rank({n:ranks[n][k] for n in methods if n in ranks}); old=rank({n:baseline[n][k] for n in methods if n in baseline})
                    for n in methods:
                        tables['method_ranks'].append(dict(base,ranking=rank_type,metric=metric,method=n,n_maps=len(ids),status='ok' if complete_roster else 'held_incomplete_rank_roster',mean_sec=ranks.get(n,{}).get(k),rank=current.get(n) if complete_roster else None,original_rank_same_maps=old.get(n) if complete_roster else None,rank_change=current[n]-old[n] if complete_roster else None))
            for lam in LAMBDAS:
                sel={'B':selections(rows,ids,cond,(N18,),lam)}
                if primary:
                    sel['A']=selections(rows,ids,cond,((a_choices[lam],),),lam)
                    budgets=BUDGETS if primary=='C23' else (6,)
                    cp=tuple(N18+(f'strict_seed{s}',)+tuple(f'B{b}_seed{s}' for b in budgets) for s in SEEDS)
                    sel['C']=selections(rows,ids,cond,cp,lam)
                for group,values in sel.items():
                    data=dict(base,lambda_=lam,selector=group)
                    streams=[('mean3',values)]+[(str(s),view(values,i)) for i,s in enumerate(SEEDS)] if group=='C' else [('single',values)]
                    for stream,rs in streams:tables['selection_summary'].append(dict(data,seed=stream,**summarize(rs,ids,lam)))
                    counts=Counter();denoms=Counter()
                    for m in ids:
                        pat,tier=meta[m][1:]; segments=[('all','','')]+([('tier','',tier),('type',pat,tier)] if d=='synthetic' else [])
                        for i,r in enumerate(values[m]):
                            s=SEEDS[i] if group=='C' else 'single'; status='held_missing_route' if r is None else 'selected' if r.ok else 'all_failed'
                            winner=r.name if r and r.ok else ''
                            tables['selections'].append(dict(data,map_id=m,seed=s,status=status,selected=winner,failed_diagnostic=r.name if r and not r.ok else '',T_pen=r.t if r else None,Lw_pen=r.l if r else None))
                            for segment in segments:
                                for ss in ((str(s),'pooled_seeds') if group=='C' else ('single',)):
                                    denom=(*segment,ss);denoms[denom]+=1
                                    for level,label in [('config',winner),('family',family(winner))]: counts[(*denom,level,label,status)]+=1
                    for (scope,pat,tier,s,level,label,status),num in sorted(counts.items()):
                        den=denoms[scope,pat,tier,s];tables['selection_frequencies'].append(dict(data,scope=scope,pattern=pat,tier=tier,seed=s,level=level,label=label,status=status,count=num,total_map_runs=den,share_of_all=num/den))
                if not primary: continue
                for x,y in [('B','A'),('C','A'),('C','B')]:
                    # C compares a separate seed's pool with the same global A/B at that map.
                    groups=[('mean3' if x=='C' else 'single',sel[x],sel[y])]
                    if x=='C': groups.extend((str(s),view(sel[x],i),sel[y]) for i,s in enumerate(SEEDS))
                    for stream,left,right in groups:
                        for rr in paired_table(left,right,ids,meta,lam):
                            tables['selection_contrasts'].append(dict(base,lambda_=lam,comparison=x+'-'+y,seed=stream,**rr))
    blanks={'paired_vs_original':['domain','condition','method','metric'],'selection_contrasts':['domain','condition','lambda_','comparison','seed','status']}
    for key in ('condition_denominators','route_coverage','method_summary','paired_vs_original','method_ranks','selection_summary','selections','selection_frequencies','selection_contrasts'):
        write_table(out/(key+'.csv'),tables[key],blanks.get(key,['domain','condition']))
    report={'status':'completed' if primary and all(not r['missing_map_ids'] for r in tables['route_coverage']) else 'partial', 'scope':'old Synthetic Test 180 + old OSM Test 100','main_lambda':.5,'ABC_primary':primary,'A_choices':a_choices,'A_status':abc_message or 'formal_report_loaded','abc_report':str(abc_report),'abc_report_sha256':sha(abc_report) if abc_report and abc_report.is_file() else None,'map_manifest_sha256':sha(conditions),'route_table_sha256':sha(routes),'checks':{'missing_expected_route_rows':sum(r['n_expected']-r['n_observed'] for r in tables['route_coverage'])},'bootstrap':{'replicates':NBOOT,'seed':BSEED,'generator':'Python random.Random/Mersenne Twister','percentile':'linear 2.5th and 97.5th percentiles','unit':'map; same-map seed mean first','Synthetic':'resample within pattern × tier','OSM':'simple resampling'},'rank_change':'current rank minus original rank on the same eligible maps','failure_diagnostic':'When every route fails, Annex 4 picks the lowest penalized score for reporting only. No candidate is selected.','paired_vs_original':'variant minus original. Priority modifications change the weights in latency, so their Lw/J contrasts are descriptive.','common_complete':'For a within-map seed mean, joint completion requires completion in both conditions for all three seeds.','sources':['PROTOCOL_ADDENDUM_5_KO.md section 5','PROTOCOL_ADDENDUM_4_KO.md sections 2–4,8','PROTOCOL_ADDENDUM_4_SUPP2_KO.md sections 1–2','abc_analysis_v1_1/selection_abc.py: select, run_analysis']}
    abc_holds = [r for r in tables['selection_contrasts'] if r.get('status') == 'held_missing_route']
    report['complete_abc'] = bool(primary and not abc_holds)
    report['hold_reasons'] = ([] if not abc_message else [abc_message]) + ([
        f"{len(abc_holds)} comparison rows withheld because a required route was absent" ] if abc_holds else [])
    if report['checks']['missing_expected_route_rows']:
        report['hold_reasons'].append('See route_coverage.csv for every missing candidate/map/condition')
    atomic_text(out/'analysis_status.json',json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--routes',type=Path,default=DEFAULT_ROOT/'per_route.csv')
    p.add_argument('--conditions',type=Path,default=DEFAULT_ROOT/'check/variant_manifest.csv')
    p.add_argument('--abc-report',type=Path,default=Path('exp_SELECTION_ANALYSIS_RESULTS_v1_1/analysis_report.json'))
    p.add_argument('--output',type=Path,default=DEFAULT_ROOT/'analysis')
    a=p.parse_args(); r=assembly(a.conditions,a.routes,a.abc_report,a.output)
    print(f"Analysis {r['status']}; primary group={r['ABC_primary']}, missing route rows={r['checks']['missing_expected_route_rows']}, A={r['A_status']}")


if __name__=='__main__': main()
