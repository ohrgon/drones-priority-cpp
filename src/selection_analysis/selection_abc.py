"""Section 3.7 / addendum 4 score-only analysis (Python >=3.10, NumPy).

This module NEVER generates a map, loads a policy, or computes a route.
The legacy C21 selector is deliberately not imported or changed.
All input T/L values are native failure-inclusive scores (Tdagger/Ltilde).
Complete-route eligibility and an all-failed diagnostic are kept separate.
"""
from __future__ import annotations
import argparse
import collections
import csv
from dataclasses import dataclass, field, replace
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any
import numpy as np

TOL = 1e-6
SEEDS = (8, 42, 77)
LAMBDAS = (0., .25, .5, .75, 1.)
BUDGETS = (1, 2, 4, 6)
SWEEPS = tuple(f'Sweep-{shape}-{corner}-{axis}' for shape in ('full','trimmed')
               for corner in ('NW','NE','SW','SE') for axis in ('rows','columns'))
N18 = ('BCD','WLG') + SWEEPS
FAMILIES = ('BCD','WLG','Zigzag','Strict','Relaxed','Keep-heading rule')
EXTRAS = tuple(f'B{b}_seed{s}' for b in (1,2,4) for s in SEEDS)
_BOOT_WEIGHTS = {}
_BOOT_CI = {}

def finite(value, name):
    x = float(value)
    if not math.isfinite(x): raise ValueError(f'{name} must be finite: {value!r}')
    return x

def as_bool(v):
    if v in (True,1,1.,'True','true','1','1.0'): return True
    if v in (False,0,0.,'False','false','0','0.0'): return False
    raise ValueError(f'Unrecognized completion value: {v!r}')

def canonical_name(name):
    if not name:return None
    if name in N18 or name == 'straight': return name
    m = re.fullmatch(r'Strict(?:-PPO@|_seed)(8|42|77)',name,re.IGNORECASE)
    if m: return 'Strict_seed'+m[1]
    m = re.fullmatch(r'Relaxed(?:-PPO@|_seed)(8|42|77)',name)
    if m: return 'Relaxed_B6_seed'+m[1]
    m = re.fullmatch(r'Relaxed_B([1246])_seed(8|42|77)',name)
    if m: return name
    m = re.fullmatch(r'B([1246])_seed(8|42|77)',name)
    if m: return f'Relaxed_B{m[1]}_seed{m[2]}'
    return None  # explicitly excluded: ratio/priority/random/aggregates/P0

def config(name):
    if name in ('BCD','WLG'): return name,None,None
    if name in SWEEPS: return 'Zigzag',None,None
    if name=='straight': return 'Keep-heading rule',None,None
    m=re.fullmatch(r'Strict_seed(8|42|77)',name)
    if m:return 'Strict',int(m[1]),None
    m=re.fullmatch(r'Relaxed_B([1246])_seed(8|42|77)',name)
    if m:return 'Relaxed',int(m[2]),int(m[1])
    raise ValueError('Unknown canonical configuration: '+name)

def order_key(name):
    fam,seed,budget=config(name)
    if name in N18:return (N18.index(name),-1)
    rank = 18 if fam=='Strict' else 19 if name=='straight' else 20+BUDGETS.index(budget)
    return rank, SEEDS.index(seed) if seed is not None else -1

def candidate_names(seed=None, *, budgets=(6,), straight=False, pooled=False):
    ss=SEEDS if pooled else (seed,)
    names=list(N18)
    if seed is not None or pooled:
        names += [f'Strict_seed{s}' for s in ss]
        names += [f'Relaxed_B{b}_seed{s}' for b in budgets for s in ss]
    if straight:names.append('straight')
    return tuple(sorted(names,key=order_key))

def A_candidate_names(primary):
    """Supplement 2: A ranges over the declared primary candidate group."""
    if primary not in ('C23','C6'):raise ValueError('Unknown primary candidate group')
    return candidate_names(budgets=BUDGETS if primary=='C23' else (6,),pooled=True)

@dataclass(frozen=True)
class Candidate:
    name: str
    T: float
    L: float
    success: bool
    evidence: str = ''
    extra: dict = field(default_factory=dict,compare=False)
    @property
    def family(self):return config(self.name)[0]
    def J(self,lam):return (1-lam)*self.T+lam*self.L

@dataclass(frozen=True)
class Choice:
    selected: Candidate|None
    diagnostic: Candidate|None = None
    @property
    def success(self):return self.selected is not None and self.selected.success
    @property
    def score_row(self):return self.selected if self.selected is not None else self.diagnostic

def select(candidates,lam=.5,tol=TOL):
    """Success -> J within tol of true min -> T -> L -> fixed order.

    Ties are successive absolute comparisons, not rounded bins. Diagnostic
    fallback when every route fails follows frozen selection_core.py's old
    minimum-penalized-J / fixed-order rule and is NEVER deployable.
    """
    if not math.isfinite(lam) or not 0<=lam<=1:raise ValueError('lambda outside [0,1]')
    cc=sorted(candidates,key=lambda x:order_key(x.name))
    if not cc:raise ValueError('Empty candidate panel')
    if len({x.name for x in cc})!=len(cc):raise ValueError('Duplicate candidate')
    for x in cc:
        finite(x.T,'Tdagger');finite(x.L,'Ltilde')
    ok=[x for x in cc if x.success]
    if not ok:
        jmin=min(x.J(lam) for x in cc)
        return Choice(None,next(x for x in cc if x.J(lam)<=jmin+tol))
    best=min(x.J(lam) for x in ok); tied=[x for x in ok if x.J(lam)<=best+tol]
    best=min(x.T for x in tied);tied=[x for x in tied if x.T<=best+tol]
    best=min(x.L for x in tied);tied=[x for x in tied if x.L<=best+tol]
    return Choice(tied[0])

def fixed_selection(validation,names,lam, *, allow_incomplete=False):
    """One global setting over all training seeds; no per-seed A choices."""
    maps=sorted(validation); stats=[]; missing={}
    for name in names:
        absent=[m for m in maps if name not in validation[m]]
        if absent:missing[name]=len(absent);continue
        cc=[validation[m][name] for m in maps if validation[m][name].success]
        stats.append(dict(name=name,completed=len(cc),n_maps=len(maps),
                          mean_J=math.fsum(x.J(lam) for x in cc)/len(cc) if cc else None))
    if missing and not allow_incomplete:raise ValueError(f'Validation panel incomplete: {missing}')
    if not stats:raise ValueError('No complete validation panels')
    best_n=max(r['completed'] for r in stats)
    if best_n==0:raise ValueError('No configuration completed any validation map')
    tied=[r for r in stats if r['completed']==best_n]
    best=min(r['mean_J'] for r in tied)
    tied=[r for r in tied if r['mean_J']<=best+TOL]
    chosen=min(tied,key=lambda x:order_key(x['name']))['name']
    return chosen,stats,missing

def require_panel(panel,names):
    miss={n:sum(n not in panel[m] for m in panel) for n in names}
    miss={k:v for k,v in miss.items() if v}
    if miss:raise ValueError(f'Candidate panel incomplete; no silent deletion allowed: {miss}')

def load_normalized(path):
    panel=collections.defaultdict(lambda:collections.defaultdict(dict));meta={};audit=collections.Counter()
    identity=('map_sha256','initial_pair_id','start_r','start_c','start_heading','max_steps',
              'active_cells','time_straight_sec','time_turn_sec','pattern','tier')
    paths=[path] if isinstance(path,(str,Path)) else path
    for input_path in paths:
      if Path(input_path).name=='raw_per_map.csv':raise ValueError('ABC uses Refined scores; raw_per_map.csv refused')
      with open(input_path,encoding='utf-8-sig',newline='') as f:
        for index,r in enumerate(csv.DictReader(f),2):
            if r.get('stage','refined').lower() not in ('refined','refined_stage2_common_fixed_heading_t'):continue
            name=next((canonical_name(r.get(k)) for k in ('name','candidate_id','job_id','method','model') if canonical_name(r.get(k)) is not None),None)
            if name is None:audit['excluded_rows']+=1;continue
            split,dom,mid=r['split'],r['source'],r['map_id']; key=(split,dom,mid)
            # Always take censored native scores, never raw truncated elapsed time.
            v=Candidate(name,finite(r.get('T',r.get('Tdagger_sec',r.get('fixed_cap_completion_score_sec'))),'T'),
                        finite(r.get('L',r.get('Ltilde_sec',r.get('fixed_cap_weighted_first_visit_latency_sec'))),'L'),
                        as_bool(r.get('success',r.get('is_success'))),r.get('evidence',''),dict(r))
            if name in panel[(split,dom)][mid]:raise ValueError(f'Duplicate row {key}/{name} at {index}')
            if key in meta:
                for fld in identity:
                    a,b=meta[key].get(fld,''),r.get(fld,'')
                    if a and b and a!=b:raise ValueError(f'Identity mismatch {key} {fld}: {a} != {b}')
            else:meta[key]=dict(r)
            panel[(split,dom)][mid][name]=v;audit['accepted_rows']+=1
            audit['evidence:'+v.evidence]+=1
    return dict(panel),meta,dict(audit)

def choose_primary(receipt_manifest):
    """Only completion/identity evidence determines C23 vs C6, never scores.

    Canonical adapter input: {policies: {B1_seed8: {state:'completed',
    identity_gate:'passed', validation_complete:180, new900_complete:900,
    checkpoint_sha256:'...'}, ...}}. Native receipt adapters must validate
    files/hash identities before constructing this manifest.
    """
    rr=receipt_manifest.get('policies',{})
    verified=[];pending=[]
    for job in EXTRAS:
        r=rr.get(job,{})
        ok=(r.get('state')=='completed' and r.get('identity_gate')=='passed'
            and r.get('validation_complete')==180 and r.get('new900_complete')==900
            and bool(re.fullmatch(r'[0-9a-fA-F]{64}',r.get('checkpoint_sha256',''))))
        (verified if ok else pending).append(job)
    return ('C23' if not pending else 'C6'),dict(verified=verified,pending=pending)

def stratified_ci(values,strata,n=10000,seed=20261201):
    x=np.asarray(values,float)
    if not len(x):return None,None
    if len(x)!=len(strata) or not np.isfinite(x).all():raise ValueError('Invalid bootstrap vector')
    st=tuple(str(s) for s in strata);key=(st,n,seed)
    ckey=(key,hashlib.sha256(x.tobytes()).digest())
    if ckey in _BOOT_CI:return _BOOT_CI[ckey]
    if key not in _BOOT_WEIGHTS:
        groups=collections.defaultdict(list)
        for i,s in enumerate(st):groups[s].append(i)
        rng=np.random.default_rng(seed);weights=np.zeros((n,len(x)))
        for ids in groups.values():
            ii=np.asarray(ids)
            for start in range(0,n,1000):
                stop=min(n,start+1000)
                draws=ii[rng.integers(0,len(ii),size=(stop-start,len(ii)))]
                np.add.at(weights,(np.arange(start,stop)[:,None],draws),1.)
        if len(_BOOT_WEIGHTS)>=4:_BOOT_WEIGHTS.pop(next(iter(_BOOT_WEIGHTS)))
        _BOOT_WEIGHTS[key]=weights/len(x)
    means=_BOOT_WEIGHTS[key]@x
    lo,hi=np.percentile(means,(2.5,97.5));result=float(lo),float(hi)
    _BOOT_CI[ckey]=result
    return result

def mean(v):
    vv=list(v);return math.fsum(vv)/len(vv) if vv else None

def value(choice,metric,lam):
    x=choice.score_row
    if x is None:raise ValueError('Unscored selection failure')
    return x.J(lam) if metric=='J' else getattr(x,metric)

def describe(choices,lam):
    """choices: seed -> ordered list of choices (one seed for A/B)."""
    per=[]
    for seed,cc in choices.items():
        ok=[c for c in cc if c.success]
        row=dict(seed=seed,n_maps=len(cc),complete=len(ok),completion_rate=len(ok)/len(cc))
        for metric in ('T','L','J'):
            row['all_'+metric]=mean(value(c,metric,lam) for c in cc)
            row['complete_'+metric]=mean(value(c,metric,lam) for c in ok)
        per.append(row)
    avg={'seed':'mean','n_maps':per[0]['n_maps']}
    for k in per[0]:
        if k not in ('seed','n_maps'):
            vals=[r[k] for r in per if r[k] is not None]
            avg[k]=mean(vals);avg[k+'_seed_min']=min(vals) if vals else None;avg[k+'_seed_max']=max(vals) if vals else None
    return per,avg

def align_seeds(x,y):
    ss=[str(s) for s in SEEDS] if len(x)==3 or len(y)==3 else ['deterministic']
    def expand(d,s):return d[s] if len(d)>1 else next(iter(d.values()))
    return ss,{s:expand(x,s) for s in ss},{s:expand(y,s) for s in ss}

def paired(x,y,lam,strata, *, n_boot=10000):
    """X-Y; bootstrap units are maps after within-map seed averaging.

    Joint-success primary uses maps complete under BOTH conditions for ALL
    three seeds. Per-seed joint-success counts/differences are reported too.
    """
    seeds,xx,yy=align_seeds(x,y);n=len(next(iter(xx.values())))
    if any(len(v)!=n for v in list(xx.values())+list(yy.values())):raise ValueError('Unaligned maps')
    all_complete=np.array([[xx[s][i].success and yy[s][i].success for i in range(n)] for s in seeds])
    mask=all_complete.all(axis=0); result=[]
    for metric in ('T','L','J'):
        xv=np.array([[value(v,metric,lam) for v in xx[s]] for s in seeds])
        yv=np.array([[value(v,metric,lam) for v in yy[s]] for s in seeds])
        delta=xv.mean(axis=0)-yv.mean(axis=0);ref=yv.mean(axis=0)
        for scope,keep in [('all_maps',np.ones(n,bool)),('joint_success_all_seeds',mask)]:
            ids=np.flatnonzero(keep);d=delta[ids];b=ref[ids]
            lo,hi=stratified_ci(d,[strata[i] for i in ids],n_boot)
            md=mean(d);base=mean(b)
            result.append(dict(metric=metric,scope=scope,n_maps=len(ids),mean_difference=md,
                ci_low=lo,ci_high=hi,reference_mean=base,relative_percent=100*md/base if base else None,
                n_total_maps=n,n_seed_replicates=len(seeds),
                X_failure_count=sum(not c.success for ss in xx.values() for c in ss),
                Y_failure_count=sum(not c.success for ss in yy.values() for c in ss)))
        for si,s in enumerate(seeds):
            for scope,keep in [('all_maps',np.ones(n,bool)),('joint_success',all_complete[si])]:
                ids=np.flatnonzero(keep);d=(xv[si]-yv[si])[ids];b=yv[si,ids]
                lo,hi=stratified_ci(d,[strata[i] for i in ids],n_boot)
                md=mean(d);base=mean(b)
                result.append(dict(metric=metric,scope=scope+'_seed'+s,n_maps=len(ids),mean_difference=md,
                    ci_low=lo,ci_high=hi,reference_mean=base,relative_percent=100*md/base if base else None,
                    n_total_maps=n,n_seed_replicates=1,
                    X_failure_count=sum(not c.success for c in xx[s]),Y_failure_count=sum(not c.success for c in yy[s])))
    winrows=[]
    for seed in seeds:
        counts=collections.Counter();joint=0;better=same=worse=0
        for a,b in zip(xx[seed],yy[seed]):
            if a.success and not b.success:counts['win']+=1
            elif b.success and not a.success:counts['loss']+=1
            elif not a.success and not b.success:counts['tie']+=1;counts['both_failed']+=1
            else:
                joint+=1;d=value(a,'J',lam)-value(b,'J',lam)
                if d < -TOL:counts['win']+=1;better+=1
                elif d>TOL:counts['loss']+=1;worse+=1
                else:counts['tie']+=1;same+=1
        winrows.append(dict(seed=seed,n_maps=n,joint_complete=joint,score_better=better,score_same=same,
            score_worse=worse,better_percent=100*better/joint if joint else None,
            same_percent=100*same/joint if joint else None,worse_percent=100*worse/joint if joint else None,
            win=counts['win'],tie=counts['tie'],loss=counts['loss'],both_failed=counts['both_failed'],
            n_map_seed_pairs=n,n_seed_replicates=1,score_rate_denominator=joint,win_rate_denominator=n,
            win_percent=100*counts['win']/n,tie_percent=100*counts['tie']/n,loss_percent=100*counts['loss']/n))
    if len(seeds)>1:
        counts={k:sum(row[k] for row in winrows) for k in
                ('joint_complete','score_better','score_same','score_worse','win','tie','loss','both_failed')}
        joint=counts['joint_complete'];total=n*len(seeds)
        winrows.append(dict(seed='pooled_map_seed_pairs',n_maps=n,n_map_seed_pairs=total,
            n_seed_replicates=len(seeds),score_rate_denominator=joint,win_rate_denominator=total,
            better_percent=100*counts['score_better']/joint if joint else None,
            same_percent=100*counts['score_same']/joint if joint else None,
            worse_percent=100*counts['score_worse']/joint if joint else None,
            win_percent=100*counts['win']/total,tie_percent=100*counts['tie']/total,
            loss_percent=100*counts['loss']/total,**counts))
    return result,winrows

def cost_point_equal(a,b):return abs(a.T-b.T)<=TOL and abs(a.L-b.L)<=TOL

def lambda_segments(candidates):
    """Exact partition of affine scores, including +/-tol tie-band edges.

    Intersections lambda_ij are separately returned from the effective
    tolerance-based switch boundaries. Main count ignores isolated endpoint
    choices; endpoint choices and their family difference are explicit.
    """
    cc=[c for c in candidates if c.success]
    if not cc:return dict(status='no_complete_candidate',segments=[],switch_count=None,
                           equality_breakpoints=[],endpoint_family_changed=None)
    pts={0.,1.};equalities=set()
    for i,a in enumerate(cc):
        for b in cc[i+1:]:
            den=(a.L-a.T)-(b.L-b.T)
            if abs(den)<1e-14:continue
            intercept=a.T-b.T
            root=-intercept/den
            if 0<root<1:equalities.add(root)
            for off in (-TOL,0.,TOL):
                z=(off-intercept)/den
                if 0<z<1:pts.add(z)
    pp=sorted(pts);segments=[];prior=None
    for a,b in zip(pp[:-1],pp[1:]):
        mid=(a+b)/2
        if mid==a or mid==b:continue
        row=select(cc,mid).selected
        if prior is not None and cost_point_equal(prior,row):segments[-1]['lambda_end']=b
        else:
            segments.append(dict(lambda_start=a,lambda_end=b,name=row.name,family=row.family,T=row.T,L=row.L))
            prior=row
    c0=select(cc,0.).selected;c1=select(cc,1.).selected
    return dict(status='complete',segments=segments,switch_count=max(0,len(segments)-1),
        equality_breakpoints=sorted(equalities),endpoint_0=c0.name,endpoint_1=c1.name,
        endpoint_family_changed=c0.family!=c1.family,
        endpoint_0_only=(abs(c0.T-segments[0]['T'])>TOL or abs(c0.L-segments[0]['L'])>TOL),
        endpoint_1_only=(abs(c1.T-segments[-1]['T'])>TOL or abs(c1.L-segments[-1]['L'])>TOL))

def rescore_fixed(row,r):
    """Requires true motion sufficient statistics; never infer from T/L alone.

    latency_straight_count / latency_turn_count must be weighted first-visit
    cumulative counts with the same all-target weight denominator as Ltilde.
    On failed routes the latter may include the horizon penalty for unvisited
    targets, OR a separate unvisited_weight_fraction must be supplied.
    """
    e=row.extra
    def get(*names):
        for k in names:
            if e.get(k,'')!='':return finite(e[k],k)
        raise ValueError('Missing motion statistic: '+ '/'.join(names))
    ts=get('time_straight_sec','ts');tr0=get('time_turn_sec','tr')
    ns=get('n_straight','straight_moves','straight_move_count','move_straight_count')
    nt=get('n_turn','turn_moves','turn_move_count','move_turn_count')
    if not row.success and e.get('weighted_first_visit_straight_moves_visited','')!='':
        A=get('weighted_first_visit_straight_moves_visited')
        B=get('weighted_first_visit_turn_moves_visited')
    else:
        A=get('latency_straight_count','weighted_first_visit_straight','weighted_first_visit_straight_moves')
        B=get('latency_turn_count','weighted_first_visit_turn','weighted_first_visit_turn_moves')
    unvisited=float(e.get('unvisited_weight_fraction') or e.get('unvisited_priority_fraction') or 0.)
    H=get('max_steps','horizon')
    L0=A*ts+B*tr0+unvisited*H*tr0
    T0=ns*ts+nt*tr0 if row.success else H*tr0
    if abs(L0-row.L)>2e-6 or abs(T0-row.T)>2e-6:raise ValueError('Motion statistics do not reproduce native T/L')
    tr=r*ts;T=ns*ts+nt*tr if row.success else H*tr
    L=A*ts+B*tr+unvisited*H*tr
    return replace(row,T=T,L=L)

def rescore_candidates(panel,names,r,fixed_name):
    """Keep the Validation-selected A even when it is outside a sensitivity pool."""
    required=set(names)|{fixed_name}
    require_panel(panel,required)
    return {m:{name:rescore_fixed(cs[name],r) for name in required} for m,cs in panel.items()}

def write_csv(path,rows):
    rows=list(rows)
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with open(path,'w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def file_sha(path):
    if isinstance(path,(str,Path)):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return {str(p):file_sha(p) for p in path}

def run_analysis(path,out, *, development_preview=False,receipts=None,n_boot=10000,make_plots=True):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    panels,meta,load_audit=load_normalized(path)
    if development_preview and any(k[0] not in ('test','validation') for k in panels):
        raise ValueError('Development preview refuses non-existing-map split')
    if development_preview and any(k[0]=='test' and len(v) not in (720,500) for k,v in panels.items()):
        raise ValueError('Development preview requires old Test720/OSM500 cardinalities')
    if development_preview:primary='C6';readiness={'reason':'explicit existing-data preview; no new900 read'}
    else:
        if receipts is None:raise ValueError('Formal analysis requires verified policy completion manifest')
        primary,readiness=choose_primary(receipts)
    budgets=BUDGETS if primary=='C23' else (6,)
    val=panels.get(('validation','synthetic'))
    if val is None or len(val)!=180:raise ValueError('Validation180 required for A')
    # Supplement 2: C23 primary -> 33 settings; C6 primary -> 24 settings.
    # The C6 sensitivity under a C23 primary retains this same A33 selection.
    A_names=A_candidate_names(primary)
    Achoices={};astats=[];missing={}
    for lam in LAMBDAS:
        aa,ss,miss=fixed_selection(val,A_names,lam,allow_incomplete=development_preview)
        Achoices[str(lam)]=aa;missing=miss
        astats += [dict(lambda_=lam,**r) for r in ss]
    write_csv(out/'validation_fixed_configuration.csv',astats)
    report=dict(schema_version=2,analysis_version='abc_analysis_v1_1_20261202',input_sha256=file_sha(path),profile='development_preview' if development_preview else 'confirmatory',
        bootstrap_resamples=n_boot,bootstrap_seed=20261201,tie_tolerance_sec=TOL,lambda_grid=list(LAMBDAS),
        new900_results_read=not development_preview,primary=primary,readiness=readiness,
        A_choices=Achoices,A_candidate_count=len(A_names),A_candidate_names=list(A_names),
        C6_sensitivity_A='same_A33_as_primary' if primary=='C23' else 'primary_A24',
        missing_validation_configurations=missing,input_audit=load_audit,
        notes=['A is one global configuration, not one per seed.',
        'Failure diagnostics never represent a deployable selected route.',
        'C comparisons bootstrap maps after within-map seed averaging.',
        'Joint-success pooled comparison requires both conditions complete for all seeds.',
        'Legacy C21 is unchanged and is not recomputed by this script.'],domains={})
    summaryrows=[];pairedrows=[];winrows=[];selectedrows=[];frequencyrows=[];switchrows=[];typerows=[];rescorerows=[];rescorewinrows=[]
    for (split,dom),panel in sorted(panels.items()):
        if split=='validation':continue
        ids=sorted(panel);n=len(ids);mmeta=[meta[(split,dom,m)] for m in ids]
        strata=[(m.get('pattern',''),m.get('tier','')) if dom=='synthetic' else 'all' for m in mmeta]
        base_names=candidate_names(budgets=budgets,pooled=True)
        require_panel(panel,base_names)
        has_rule=all('straight' in panel[m] for m in ids)
        dkey=split+'|'+dom;report['domains'][dkey]={'n_maps':n,'straight_available':has_rule,'lambda':{},'rescore':{}}
        for lam in LAMBDAS:
            aa=Achoices[str(lam)];require_panel(panel,(aa,))
            conditions={
                'A':{'deterministic':[Choice(panel[m][aa]) if panel[m][aa].success else Choice(None,panel[m][aa]) for m in ids]},
                'B':{'deterministic':[select([panel[m][x] for x in N18],lam) for m in ids]},
                primary:{str(s):[select([panel[m][x] for x in candidate_names(s,budgets=budgets)],lam) for m in ids] for s in SEEDS}}
            if primary=='C23':conditions['C6']={str(s):[select([panel[m][x] for x in candidate_names(s)],lam) for m in ids] for s in SEEDS}
            if has_rule:
                conditions['Bplus']={'deterministic':[select([panel[m][x] for x in (*N18,'straight')],lam) for m in ids]}
                conditions[primary+'plus']={str(s):[select([panel[m][x] for x in candidate_names(s,budgets=budgets,straight=True)],lam) for m in ids] for s in SEEDS}
            # s3 is the preregistered 33-candidate pool. Do not silently replace
            # it with an unregistered pooled-24 sensitivity in a C6 preview.
            if primary=='C23':
                conditions['Pooled33']={'pooled':[select([panel[m][x] for x in base_names],lam) for m in ids]}
            rr={}
            for condition,choices in conditions.items():
                per,avg=describe(choices,lam);rr[condition]=dict(per_seed=per,average=avg)
                summaryrows += [dict(split=split,source=dom,lambda_=lam,condition=condition,**r) for r in per+[avg]]
                for seed,cc in choices.items():
                    for mid,c in zip(ids,cc):
                        r=c.score_row;md=meta[(split,dom,mid)]
                        selectedrows.append(dict(split=split,source=dom,map_id=mid,lambda_=lam,condition=condition,seed=seed,
                            selected_name=c.selected.name if c.selected else '',diagnostic_name=c.diagnostic.name if c.diagnostic else '',
                            deployable=c.success,family=c.selected.family if c.selected else 'Planning failure',
                            Tdagger=r.T,Ltilde=r.L,Jdagger=r.J(lam),evidence=r.evidence,pattern=md.get('pattern',''),tier=md.get('tier','')))
            pairs=[('B','A'),(primary,'A'),(primary,'B')]
            if primary=='C23':pairs += [('C6','A'),('C6','B'),('C23','C6')]
            if has_rule:pairs += [(primary,'Bplus'),(primary+'plus','Bplus'),('Bplus','B')]
            if primary=='C23':pairs += [('Pooled33','A'),('Pooled33','B')]
            rr['paired']={}
            for x,y in pairs:
                stats,wins=paired(conditions[x],conditions[y],lam,strata,n_boot=n_boot)
                label=x+' - '+y
                pairedrows += [dict(split=split,source=dom,lambda_=lam,comparison=label,**r) for r in stats]
                winrows += [dict(split=split,source=dom,lambda_=lam,comparison=label,**r) for r in wins]
                rr['paired'][label]={'metrics':stats,'wins':wins}
            report['domains'][dkey]['lambda'][str(lam)]=rr
            if lam==.5:
                # Type-level standalone scores and family summaries include all
                # maps, not just complete routes, and preserve each seed row.
                for mid in ids:
                    md=meta[(split,dom,mid)];cs=panel[mid]
                    methods={name:Choice(cs[name]) if cs[name].success else Choice(None,cs[name]) for name in base_names}
                    methods['Zigzag-best-J']=select([cs[x] for x in SWEEPS],.5)
                    if primary=='C23':
                        for s in SEEDS:methods[f'Relaxed-best-B_seed{s}']=select([cs[f'Relaxed_B{b}_seed{s}'] for b in BUDGETS],.5)
                    for name,c in methods.items():
                        v=c.score_row
                        typerows.append(dict(split=split,source=dom,map_id=mid,pattern=md.get('pattern',''),tier=md.get('tier',''),
                            configuration=name,success=int(c.success),Tdagger=v.T,Ltilde=v.L,Jdagger=v.J(.5),evidence=v.evidence))
                for seed in SEEDS:
                    for mid in ids:
                        env=lambda_segments([panel[mid][x] for x in candidate_names(seed,budgets=budgets)])
                        switchrows.append(dict(split=split,source=dom,map_id=mid,seed=seed,condition=primary,
                            switch_count=env['switch_count'],endpoint_family_changed=env['endpoint_family_changed'],
                            endpoint_0=env.get('endpoint_0',''),endpoint_1=env.get('endpoint_1',''),
                            endpoint_0_only=env.get('endpoint_0_only',False),endpoint_1_only=env.get('endpoint_1_only',False),
                            segments_json=json.dumps(env['segments']),equality_breakpoints_json=json.dumps(env['equality_breakpoints'])))
                # r re-score, always retaining original choices. Missing source
                # statistics cause an explicit unavailable receipt, never guess.
                try:
                    local_scores=[];local_wins=[]
                    for r in (1.,1.5,3.,4.):
                        rescored=rescore_candidates(panel,base_names,r,aa)
                        modified={}
                        for cond in ('A','B',primary):
                            modified[cond]={}
                            for s,cc in conditions[cond].items():
                                modified[cond][s]=[Choice(rescored[m][c.selected.name]) if c.selected else Choice(None,rescored[m][c.diagnostic.name]) for m,c in zip(ids,cc)]
                        for x,y in [('B','A'),(primary,'A'),(primary,'B')]:
                            ss,ww=paired(modified[x],modified[y],.5,strata,n_boot=n_boot)
                            local_scores += [dict(split=split,source=dom,turn_ratio=r,comparison=x+' - '+y,**row) for row in ss]
                            local_wins += [dict(split=split,source=dom,turn_ratio=r,comparison=x+' - '+y,**row) for row in ww]
                        for cond in ('B',primary):
                            for s,cc in modified[cond].items():
                                names=N18 if cond=='B' else candidate_names(int(s),budgets=budgets)
                                oracle=[select([rescored[m][name] for name in names],.5) for m in ids]
                                rg=[value(a,'J',.5)-value(b,'J',.5) for a,b in zip(cc,oracle)]
                                report['domains'][dkey]['rescore'][f'{r}|{cond}|{s}']={'mean_model_mismatch_regret':mean(rg),'max_regret':max(rg)}
                    rescorerows.extend(local_scores);rescorewinrows.extend(local_wins)
                    report['domains'][dkey]['rescore']['state']='completed'
                except ValueError as ex:
                    report['domains'][dkey]['rescore']={'state':'unavailable','reason':str(ex)}
    write_csv(out/'condition_summary.csv',summaryrows);write_csv(out/'paired_statistics.csv',pairedrows)
    write_csv(out/'paired_wins.csv',winrows);write_csv(out/'selected_routes.csv',selectedrows)
    write_csv(out/'lambda_switches.csv',switchrows);write_csv(out/'type_configuration_per_map.csv',typerows)
    write_csv(out/'motion_model_rescoring.csv',rescorerows)
    write_csv(out/'motion_model_rescoring_wins.csv',rescorewinrows)
    # Grouped frequencies use integer actual selections, not fractional ties.
    groups=collections.defaultdict(list)
    for r in selectedrows:
        for scope,key in [('all','all'),('tier',r['tier']),('type',r['pattern']+'|'+r['tier'])]:
            groups[(r['split'],r['source'],r['lambda_'],r['condition'],scope,key)].append(r)
    for key,rows in groups.items():
        for level,col in [('family','family'),('configuration','selected_name')]:
            counts=collections.Counter(r[col] or 'Planning failure' for r in rows)
            for name,count in counts.items():frequencyrows.append(dict(zip(('split','source','lambda_','condition','scope','group'),key),
                level=level,name=name,count=count,total_selections=len(rows),share_percent=100*count/len(rows)))
    write_csv(out/'selection_frequencies.csv',frequencyrows)
    # Configuration summaries for all 90 types, failure-inclusive.
    gg=collections.defaultdict(list)
    for r in typerows:gg[(r['split'],r['source'],r['pattern'],r['tier'],r['configuration'])].append(r)
    tt=[]
    for key,rows in sorted(gg.items()):tt.append(dict(zip(('split','source','pattern','tier','configuration'),key),
        n_maps=len(rows),completed=sum(r['success'] for r in rows),completion_rate=mean(r['success'] for r in rows),
        Tdagger=mean(r['Tdagger'] for r in rows),Ltilde=mean(r['Ltilde'] for r in rows),Jdagger=mean(r['Jdagger'] for r in rows)))
    write_csv(out/'type_configuration_summary.csv',tt)
    ff=collections.defaultdict(list)
    for r in typerows:
        name=r['configuration']
        if name in ('BCD','WLG'):label=name
        elif name=='Zigzag-best-J':label='Zigzag-best-J'
        elif name.startswith('Strict_seed'):label='Strict-three-seed-mean'
        elif re.fullmatch(r'Relaxed_B[1246]_seed(8|42|77)',name):
            label='Relaxed-B'+re.fullmatch(r'Relaxed_B([1246])_seed(8|42|77)',name)[1]+'-three-seed-mean'
        elif name.startswith('Relaxed-best-B_seed'):label='Relaxed-best-B-three-seed-mean'
        else:continue
        ff[(r['split'],r['source'],r['pattern'],r['tier'],label)].append(r)
    ffrows=[]
    for key,rows in sorted(ff.items()):
        ffrows.append(dict(zip(('split','source','pattern','tier','method_summary'),key),
            n_maps=len({r['map_id'] for r in rows}),n_map_policy_evaluations=len(rows),
            completed_evaluations=sum(r['success'] for r in rows),completion_rate=mean(r['success'] for r in rows),
            Tdagger=mean(r['Tdagger'] for r in rows),Ltilde=mean(r['Ltilde'] for r in rows),Jdagger=mean(r['Jdagger'] for r in rows)))
    write_csv(out/'type_five_family_summary.csv',ffrows)
    report['pooled33_sensitivity']='available' if primary=='C23' else 'unavailable_without_all_verified_B123'
    report['motion_model_rescoring_available']=all(d['rescore'].get('state')=='completed' for d in report['domains'].values())
    (out/'analysis_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    if make_plots:
        from plot_abc import plot_existing
        plot_existing(out,primary=primary)
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',required=True,nargs='+',help='One normalized CSV, or verified Refined native CSVs with consistent map identity fields')
    p.add_argument('--output',required=True)
    p.add_argument('--development-preview',action='store_true',help='Old Test720/OSM500 only; missing validation panels explicitly provisional')
    p.add_argument('--completion-manifest',help='Verified nine-policy receipt adapter manifest (required for formal use)')
    p.add_argument('--resamples',type=int,default=10000);p.add_argument('--no-plots',action='store_true')
    a=p.parse_args();receipts=json.loads(Path(a.completion_manifest).read_text()) if a.completion_manifest else None
    report=run_analysis(a.input,a.output,development_preview=a.development_preview,receipts=receipts,n_boot=a.resamples,make_plots=not a.no_plots)
    print(json.dumps({'primary':report['primary'],'A_choices':report['A_choices'],
                      'profile':report['profile'],'output':str(Path(a.output).resolve())},indent=2))

if __name__=='__main__':main()
