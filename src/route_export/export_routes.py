#!/usr/bin/env python3
"""Read committed route artifacts; never plan, train, or mutate source runs."""
from __future__ import annotations
import argparse, contextlib, csv, fcntl, gzip, hashlib, io, json, math, os
from pathlib import Path
import re, sys, time, zipfile
from datetime import datetime, timezone

os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['PYTHONDONTWRITEBYTECODE']='1'
for _k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_k]='1'
sys.dont_write_bytecode=True
import numpy as np
from sharded_output import CsvParts, archive_groups, route_group, MAX_BYTES

PACKAGE=Path(__file__).resolve().parent
OUT='exp_ROUTE_EXPORT_CPU_v1_1'
ABC_OUT='exp_SELECTION_RELAXED_B124_CPU_v1'
VERSION='route_export_final_cpu_v1_1_20261202'
TOL=2e-6
MOVES=np.array([[-1,0],[0,1],[1,0],[0,-1]],dtype=np.int64)
STANDARD_ROOTS=(
 'chapter4_MAIN_COST11_40M_seed8_77',
 'exp_B124_MATCHED_40M_seed8_77_gpu23_v1',
 'chapter5_B6_40M_COMMON_REFINEMENT_VAL180_TEST1220_v1',
 'chapter5_B124_40M_COMMON_REFINEMENT_VAL180_TEST1220_v1',
)
ALL_ROOTS=('exp_BASELINE_SWEEPS_STRUCTURED_v3','exp_SELECTORS_CPU_v2',
 'chapter5_COMMON_REFINEMENT_TEST1220_v1',ABC_OUT)+STANDARD_ROOTS
PRUNE={'runs','stages','source_snapshot','source_snapshots','runtime','resume','tensorboard',
       'checkpoints','__pycache__','logs','training','maps_source','models'}
FIELDS=['split','source','map_id','map_sha256','method','stage','train_seed','rule_run_seed',
 'start_r','start_c','start_heading','is_success','n_actions','actions','T_sec','Lw_sec',
 'elapsed_prefix_sec','Tdagger_sec','Ltilde_sec','n_turns','max_steps','initial_pair_id',
 'time_straight_sec','time_turn_sec','straight_moves','turn_moves',
 'weighted_first_visit_straight_moves_visited','weighted_first_visit_turn_moves_visited',
 'unvisited_priority_fraction','weighted_first_visit_straight_moves','weighted_first_visit_turn_moves',
 'distance_weighted_first_visit_latency_m','receipt_artifact_id','trace_artifact_id','verification']

def require(ok,message):
    if not ok: raise RuntimeError(message)
def now(): return datetime.now(timezone.utc).isoformat()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def digest(x): return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def safe(x):
    if isinstance(x,dict): return {k:safe(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)): return [safe(v) for v in x]
    if hasattr(x,'item'): return safe(x.item())
    if isinstance(x,float) and not math.isfinite(x): return None
    return x
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    require(not p.is_symlink(),'Output symlink refused.')
    t=p.with_name(p.name+'.writing.'+str(os.getpid()))
    t.write_text(json.dumps(safe(x),sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    os.replace(t,p)
def flag(v):
    if isinstance(v,str):
        if v.lower() in ('true','1','1.0'): return True
        if v.lower() in ('false','0','0.0'): return False
        raise ValueError('Unknown boolean: '+v)
    return bool(v)
def number(v):
    if v in ('',None): return None
    x=float(v);return x if math.isfinite(x) else None
def firstnum(row,*keys):
    for k in keys:
        x=number(row.get(k))
        if x is not None:return x
    return None
def intfield(row,*keys):
    x=firstnum(row,*keys);require(x is not None,'Missing integer field: '+repr(keys))
    require(x==int(x),'Non-integer field: '+repr(keys));return int(x)
def array_hash(a):
    a=np.ascontiguousarray(a,dtype=np.uint8)
    return hashlib.sha256(np.asarray(a.shape,dtype='<i8').tobytes()+a.tobytes()).hexdigest()
def csv_read(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def csv_write(p,rows,fields):
    t=Path(p).with_suffix(Path(p).suffix+'.writing')
    with t.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    os.replace(t,p)
def verified_package():
    expected=read(PACKAGE/'PACKAGE_SHA256.json')['files']
    actual={p.relative_to(PACKAGE).as_posix():sha(p) for p in PACKAGE.rglob('*') if p.is_file()
            and p.name!='PACKAGE_SHA256.json' and '__pycache__' not in p.parts
            and p.relative_to(PACKAGE).parts[0]!='verification' and p.suffix!='.pyc'}
    require(expected==actual,'Export package changed after review.')
    return digest(expected)

@contextlib.contextmanager
def shared_cpu(root,out):
    d=root/'exp_DEC01_CPU_COORDINATION_v1';require(not d.is_symlink(),'Coordination directory symlink.')
    d.mkdir(exist_ok=True);p=d/'.cpu.lock';require(not p.is_symlink(),'CPU lock symlink.')
    with p.open('a+b') as f:
        while True:
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);break
            except BlockingIOError:
                write(out/'status.json',dict(state='waiting_cpu',reason='Another Dec1 evaluator holds map-level lock.',updated_at=now()))
                time.sleep(5)
        try:yield
        finally:fcntl.flock(f,fcntl.LOCK_UN)

def source_roots(root):
    result=[root/x for x in ALL_ROOTS]
    # Only package-owned prefixes: no unrestricted search of training folders.
    for p in sorted(root.iterdir()):
        if p.is_dir() and not p.is_symlink() and p.name.startswith('exp_NEWMAPS900_CPU_v'):
            result.append(p)
    return result

def records(root):
    ids={r['map_id']:r for r in csv_read(PACKAGE/'provenance/original_identity1400.csv')}
    for r in csv_read(PACKAGE/'provenance/evaluation_manifest1400.csv'):
        ids[r['map_id']]['path']=r['path']
    for base in source_roots(root):
        p=base/'evaluation_manifest900.csv'
        if base.name.startswith('exp_NEWMAPS900_CPU_v') and p.is_file():
            for r in csv_read(p):
                if r['map_id'] in ids:
                    old=ids[r['map_id']]
                    require(old['map_sha256']==r['map_sha256'] and old['initial_pair_id']==r['initial_pair_id'],
                            'Two new-map manifests conflict.')
                ids[r['map_id']]=r
    frozen={r['name']:r for r in csv_read(PACKAGE/'provenance/newmaps_seed20261201_manifest.csv')}
    for r in ids.values():
        if r['split']!='replication':continue
        name=r['map_id'].removeprefix('replication/')
        require(name in frozen and r['map_sha256']==frozen[name]['sha256'], 'New900 map differs from frozen manifest.')
    abc=root/ABC_OUT
    for name in ('validation180_manifest.csv','new900_manifest.csv'):
        path=abc/name
        if not path.is_file():continue
        for r in csv_read(path):
            mid=r['map_id'];require(mid in ids,'ABC manifest map is outside historical/new900 scope.')
            for k in ('map_sha256','initial_pair_id','start_r','start_c','start_heading','source','split','max_steps'):
                require(str(r[k])==str(ids[mid][k]),'ABC input identity differs: '+k+' '+mid)
    return ids

def under_root(root,p):
    p=Path(p);p=p if p.is_absolute() else root/p
    require(p.resolve().is_relative_to(root.resolve()),'Source escapes suite root: '+str(p))
    require(not p.is_symlink(),'Source symlink refused: '+str(p));return p

def enumerate_receipts(root):
    """Metadata inventory only. Concurrent uncommitted writes are not accepted."""
    for base in source_roots(root):
        if not base.is_dir() or base.is_symlink():continue
        for folder,dirs,files in os.walk(base,followlinks=False,onerror=lambda _:None):
            d=Path(folder)
            dirs[:]=sorted(x for x in dirs if x not in PRUNE and not (d/x).is_symlink())
            if 'raw_metrics.json' in files and 'raw_trace.npz' in files:
                if 'complete.json' in files:yield ('native',d/'complete.json',base)
                elif 'raw_complete.json' in files:yield ('native_raw',d/'raw_complete.json',base)
            elif 'rows.json' in files and 'traces.npz' in files and 'complete.json' in files:
                yield ('multi',d/'complete.json',base)
            elif 'result.json' in files and 'refined_trace.npz' in files:
                yield ('legacy_refined',d/'result.json',base)
            if base.name=='exp_SELECTORS_CPU_v2' and 'routes' in d.relative_to(base).parts:
                for n in sorted(files):
                    if n.endswith('.json') and not n.endswith('.audit.json') and (d/(n[:-5]+'.npz')).is_file():
                        yield ('selector',d/n,base)

def inventory(root,out):
    roots=[dict(path=str(p),exists=p.is_dir()) for p in source_roots(root)]
    counts={};receipts=[]
    for kind,p,base in enumerate_receipts(root):
        key=base.name+'|'+kind;counts[key]=counts.get(key,0)+1
        receipts.append(dict(kind=kind,path=str(p),root=str(base)))
    receipts.sort(key=lambda r:(r['root'],r['path'],r['kind']))
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    parts=CsvParts(out/('inventory_'+stamp),'receipts',['kind','path','root'])
    for record in receipts:parts.write(record)
    files=parts.close(create_empty=True)
    result=dict(version=VERSION,created_at=now(),mode='metadata_only_no_route_inference',
                roots=roots,receipt_counts=counts,receipt_total=len(receipts),receipt_parts=files,
                note='Receipt presence is not yet metric/hash verification; unfinished routes are omitted. No missing paths are regenerated.')
    write(out/'inventory.json',result)
    print('[INVENTORY]',len(receipts),'committed route containers found.',flush=True)
    return dict(result,receipts=receipts)

def check_files(folder,receipt):
    expected=receipt.get('files',{})
    require(isinstance(expected,dict) and expected,'Missing receipt checksums.')
    for n,h in expected.items():
        require(Path(n).name==n,'Nested receipt member refused.')
        p=folder/n;require(p.is_file() and not p.is_symlink(),'Missing committed file: '+str(p))
        require(sha(p)==h,'Changed committed artifact: '+str(p))
    return expected

def labels(row,source_base):
    method=str(row.get('method',row.get('model','')))
    policy=row.get('policy');family=str(row.get('mask_family',row.get('family',''))).lower()
    seed=firstnum(row,'train_seed');rule=firstnum(row,'rule_run_seed','seed')
    if policy:
        # Selector caches use strict/relaxed; the new900 normalized rows use
        # Strict-rule and put the rule repetition in seed, not rule_run_seed.
        rule_family=family.removesuffix('-rule')
        require(rule_family in ('strict','relaxed'),'Unknown rule family: '+family)
        return rule_family.title()+'-rule:'+str(policy),'',int(rule or 0)
    if method in ('BCD','WLG') or re.fullmatch(r'Sweep-(full|trimmed)-(NW|NE|SW|SE)-(rows|columns)',method):
        return method,'',''
    if family=='strict-rule':
        if method.startswith('random_'):return 'Strict-rule:random','',int(method.rsplit('_',1)[1])
        return 'Strict-rule:'+method,'',int(firstnum(row,'seed') or 0)
    if method in ('Strict-PPO','Relaxed-PPO'):
        return method,int(seed if seed is not None else intfield(row,'seed')),''
    if re.fullmatch(r'(strict|relaxed)_seed(8|42|77)',method):
        f,s=method.split('_seed');return f.title()+'-PPO',int(s),''
    match=re.fullmatch(r'B([1246])(?:_seed(8|42|77))?',method)
    if match:
        b=int(match[1]);s=int(match[2] or seed or 42)
        return ('Relaxed-PPO' if b==6 else f'Relaxed-B{b}-PPO'),s,''
    if method=='ppo_b0_beta05_40m': return 'Strict-PPO',42,''
    if method in ('ppo_b6_beta05_40m','B6_final40M'): return 'Relaxed-PPO',42,''
    return None

def load_npz(p):
    require(p.is_file() and not p.is_symlink(),'Missing trace: '+str(p))
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}

def container_routes(root,kind,p,base):
    d=p.parent;receipt=read(p);receipt_sha=sha(p)
    if kind in ('native','native_raw'):
        check_files(d,receipt)
        stages=('Raw','Refined') if kind=='native' else ('Raw',)
        for stage in stages:
            trace=d/(stage.lower()+'_trace.npz');row=read(d/(stage.lower()+'_metrics.json'))
            yield row,stage,load_npz(trace),p,receipt_sha,trace,sha(trace)
    elif kind=='selector':
        row=receipt['row'];require(digest(row)==receipt['row_sha256'],'Selector row checksum differs.')
        trace=p.with_suffix('.npz');require(sha(trace)==receipt['trace_sha256'],'Selector trace checksum differs.')
        if str(row.get('stage','')).lower()=='refined':
            audit=p.with_suffix('.audit.json');require(sha(audit)==receipt['audit_sha256'],'Selector audit checksum differs.')
        yield row,str(row['stage']).title(),load_npz(trace),p,receipt_sha,trace,sha(trace)
    elif kind=='legacy_refined':
        if 'raw' not in receipt or 'refined' not in receipt:return
        raw=receipt['raw'];ref=receipt['refined']
        require(digest(raw)==receipt['raw_sha256'] and digest(ref)==receipt['refined_sha256'],'Legacy result changed.')
        trace=d/'refined_trace.npz';require(sha(trace)==receipt['refined_trace_sha256'],'Legacy refined trace changed.')
        yield ref,'Refined',load_npz(trace),p,receipt_sha,trace,sha(trace)
        source=receipt.get('input_raw',{});rawpath=source.get('trace_path')
        if rawpath:
            rp=under_root(root,rawpath);require(sha(rp)==source['trace_sha256'],'Legacy source raw trace changed.')
            yield raw,'Raw',load_npz(rp),p,receipt_sha,rp,sha(rp)
        elif (d/'raw_trace.npz').is_file():
            rp=d/'raw_trace.npz';rc=read(d/'raw_result.json')
            require(sha(rp)==rc['trace_sha256'] and digest(raw)==rc['row_sha256'],'Legacy generated raw differs.')
            yield raw,'Raw',load_npz(rp),p,receipt_sha,rp,sha(rp)
    elif kind=='multi':
        check_files(d,receipt);trace=d/'traces.npz';arrays=load_npz(trace);trace_sha=sha(trace)
        for row in read(d/'rows.json'):
            method=str(row.get('method',''));stage=str(row.get('stage','')).title()
            keys=[method+'__'+stage.lower()+'_actions',method+'__'+stage+'__actions',stage+'__actions']
            actionkey=next((k for k in keys if k in arrays),None)
            if actionkey is None:continue # outer new900 classical wrapper has no arrays; inner cache is enumerated.
            prefix=actionkey[:-len('actions')]
            a={'actions':arrays[actionkey]}
            for f in ('priority_map','first_visit_time_sec','positions','time_sec'):
                if prefix+f in arrays:a[f]=arrays[prefix+f]
                elif f in arrays:a[f]=arrays[f]
            yield row,stage,a,p,receipt_sha,trace,trace_sha
    require(sha(p)==receipt_sha,'Receipt changed during read; retry snapshot: '+str(p))

def compare(actual,expected,name):
    require(expected is not None and abs(float(actual)-float(expected))<=TOL,
            name+' mismatch: actual='+str(actual)+' expected='+str(expected))

def audit_route(root,row,stage,trace,rec,source_base,map_sink=None):
    """Independent exact action/time/first-visit accounting, no policy calls."""
    label=labels(row,source_base)
    if label is None:return None
    a=np.asarray(trace['actions']);require(a.ndim==1 and np.issubdtype(a.dtype,np.integer),'Actions must be integer vector.')
    require(np.all((a>=0)&(a<4)),'Unknown action ID; canonical U/R/D/L is required.')
    n=intfield(row,'steps','n_actions');require(len(a)==n,'Stored route action count differs.')
    require(intfield(row,'start_r')==int(rec['start_r']) and intfield(row,'start_c')==int(rec['start_c']) and intfield(row,'start_heading')==int(rec['start_heading']),'Initial condition differs from frozen map identity.')
    require(row['map_sha256']==rec['map_sha256'],'Map hash differs from frozen identity.')
    require(row.get('initial_pair_id')==rec['initial_pair_id'],'Initial-pair hash differs.')
    require(row['split']==rec['split'] and row['source']==rec['source'],'Dataset split differs.')
    if 'priority_map' in trace:weights=np.asarray(trace['priority_map'])
    else:
        path=Path(rec['path']);require(path.is_file() and not path.is_symlink(),'Original map needed for trace validation: '+str(path))
        weights=np.load(path,allow_pickle=False)
    require(weights.ndim==2 and np.all((weights>=0)&(weights<=5)) and
            np.array_equal(weights,weights.astype(np.uint8)) and array_hash(weights)==rec['map_sha256'],
            'Saved/input map array differs or is not integer priority 0..5.')
    H=intfield(row,'max_steps');require(H==int(rec['max_steps']) and n<=H,'Horizon mismatch.')
    h=intfield(row,'start_heading');ts=firstnum(row,'time_straight_sec');tr=firstnum(row,'time_turn_sec')
    if ts is None:ts=float(rec['time_straight_sec'])
    if tr is None:tr=float(rec['time_turn_sec'])
    compare(ts,float(rec['time_straight_sec']),'Straight time');compare(tr,float(rec['time_turn_sec']),'Turn time')
    start=np.array([int(rec['start_r']),int(rec['start_c'])]);pos=np.vstack([start,start+np.cumsum(MOVES[a],axis=0)])
    require(np.all((pos[:,0]>=0)&(pos[:,0]<weights.shape[0])&(pos[:,1]>=0)&(pos[:,1]<weights.shape[1])),'Route leaves grid.')
    target=weights>0;ys,xs=np.nonzero(target);require(len(ys)>0,'Map has no mandatory cells.')
    require(np.all((pos[:,0]>=ys.min())&(pos[:,0]<=ys.max())&(pos[:,1]>=xs.min())&(pos[:,1]<=xs.max())),'Route leaves physical active bbox.')
    previous=np.concatenate([[h],a[:-1]]) if n else np.array([],dtype=int)
    turns=int(np.count_nonzero(a!=previous));dt=np.where(a==previous,ts,tr)
    times=np.concatenate([[0.],np.cumsum(dt)])
    elapsed=float(times[-1]);first=np.full(weights.shape,np.inf)
    np.minimum.at(first,(pos[:,0],pos[:,1]),times)
    seen=target & np.isfinite(first);success=bool(seen[target].all());Z=H*tr
    L=(float(np.sum(weights[seen]*first[seen]))+Z*float(weights[target & ~seen].sum()))/float(weights[target].sum())
    T=elapsed if success else Z
    require(success==flag(row.get('is_success',row.get('success'))),'Completion differs from actions.')
    require(intfield(row,'invalid_action_count','invalid_actions')==0 if ('invalid_action_count' in row or 'invalid_actions' in row) else True,'Invalid actions cannot be silently exported as moves.')
    elapsed_expected=firstnum(row,'elapsed_prefix_sec','prefix_elapsed_time_sec','mission_time_sec','T_sec')
    # New900 normalized row T is the failure-inclusive score, not observed prefix time.
    if elapsed_expected is None and success:elapsed_expected=firstnum(row,'T')
    if elapsed_expected is not None:compare(elapsed,elapsed_expected,'Elapsed prefix')
    if success:
        compare(elapsed,firstnum(row,'T_sec','mission_time_sec','T'),'Completed T')
        compare(L,firstnum(row,'Lw_sec','priority_weighted_first_visit_latency_sec','L'),'Completed Lw')
    if 'first_visit_time_sec' in trace:
        saved=np.asarray(trace['first_visit_time_sec']);require(saved.shape==first.shape,'First-visit array shape differs.')
        require(np.array_equal(np.isfinite(saved[target]),np.isfinite(first[target])),'First-visit coverage differs.')
        require(np.all(np.abs(saved[seen]-first[seen])<=TOL),'First-visit time differs from actions.')
    if 'positions' in trace:require(np.array_equal(trace['positions'],pos),'Position trace disagrees with action convention.')
    if 'time_sec' in trace:require(np.asarray(trace['time_sec']).shape==times.shape and np.all(np.abs(trace['time_sec']-times)<=TOL),'Time trace differs.')
    oldturn=firstnum(row,'turns','turn_count','move_turn_count')
    if oldturn is not None:require(turns==int(oldturn),'Turn count differs.')
    td=firstnum(row,'Tdagger_sec','fixed_cap_completion_score_sec','T')
    ld=firstnum(row,'Ltilde_sec','fixed_cap_weighted_first_visit_latency_sec','L')
    if td is not None:compare(T,td,'Failure-inclusive Tdagger')
    if ld is not None:compare(L,ld,'Failure-inclusive Ltilde')
    if map_sink is not None:
        packed=dict(split=rec['split'],source=rec['source'],map_id=rec['map_id'],map_sha256=rec['map_sha256'],
                    height=int(weights.shape[0]),width=int(weights.shape[1]),
                    priority_values=''.join(str(int(v)) for v in weights.ravel(order='C')))
        # Verify the serialized payload itself, rather than only its input array.
        reconstructed=np.fromiter((int(v) for v in packed['priority_values']),dtype=np.uint8).reshape(weights.shape)
        require(array_hash(reconstructed)==packed['map_sha256'],'Serialized map hash differs.')
        if rec['map_id'] in map_sink:
            require(map_sink[rec['map_id']]==packed,'Duplicate map ID has unequal serialized priorities.')
        else:map_sink[rec['map_id']]=packed
    # Route-only decomposition supports fixed-path timing-model rescoring.
    first_step=np.full(weights.shape, n+1, dtype=np.int64)
    np.minimum.at(first_step,(pos[:,0],pos[:,1]),np.arange(n+1,dtype=np.int64))
    ns=np.r_[0,np.cumsum(a==previous,dtype=np.int64)]
    nt=np.r_[0,np.cumsum(a!=previous,dtype=np.int64)]
    ww=weights.astype(float); total=float(ww[target].sum())
    visit_steps=first_step[seen]
    coeff_s=float(np.dot(ww[seen],ns[visit_steps])/total)
    coeff_t=float(np.dot(ww[seen],nt[visit_steps])/total)
    unvisited=float(ww[target & ~seen].sum()/total)
    coeff=dict(straight_moves=int(ns[-1]),turn_moves=int(nt[-1]),
        weighted_first_visit_straight_moves_visited=coeff_s,
        weighted_first_visit_turn_moves_visited=coeff_t,unvisited_priority_fraction=unvisited,
        weighted_first_visit_straight_moves=coeff_s if success else '',
        weighted_first_visit_turn_moves=coeff_t if success else '',
        distance_weighted_first_visit_latency_m=(coeff_s+coeff_t)*16 if success else '')
    compare(coeff_s*ts+coeff_t*tr+unvisited*Z,L,'Fixed-route Lw coefficient reconstruction')
    for name,value in coeff.items():
        if name in row:
            original=number(row[name])
            if value=='':require(original is None,'Failure coefficient must be missing: '+name)
            else:compare(value,original,'Stored native coefficient '+name)
    method,seed,rseed=label
    return dict(split=rec['split'],source=rec['source'],map_id=rec['map_id'],map_sha256=rec['map_sha256'],method=method,stage=stage,
      train_seed=seed,rule_run_seed=rseed,start_r=int(rec['start_r']),start_c=int(rec['start_c']),start_heading=h,
      is_success=int(success),n_actions=n,actions=''.join(str(int(x)) for x in a),T_sec=elapsed if success else '',Lw_sec=L if success else '',
      elapsed_prefix_sec=elapsed,Tdagger_sec=T,Ltilde_sec=L,n_turns=turns,max_steps=H,initial_pair_id=rec['initial_pair_id'],
      time_straight_sec=ts,time_turn_sec=tr,**coeff,verification='committed_trace_sha256_and_independent_action_metric_replay')

def route_key(row):return tuple(str(row[k]) for k in ('split','source','map_id','method','stage','train_seed','rule_run_seed'))
def expected_keys(recs):
    sweeps=['Sweep-'+v+'-'+c+'-'+a for v in ('full','trimmed') for c in ('NW','NE','SW','SE') for a in ('rows','columns')]
    for rec in recs.values():
        methods=[(x,'','') for x in ['BCD','WLG']+sweeps]
        methods += [(m,s,'') for m in ('Strict-PPO','Relaxed-PPO') for s in (8,42,77)]
        methods += [('Strict-rule:'+p,'',0) for p in ('straight','straight_rev','straight_right','straight_left','first','priority')]
        methods += [('Strict-rule:random','',s) for s in (1,2,3)]
        methods += [('Strict-rule:straight_rand','',s) for s in (11,12,13)]
        methods += [('Relaxed-rule:'+p,'',0) for p in ('priority_visited','unvisited_first_heading')]
        methods += [('Relaxed-B'+str(b)+'-PPO',s,'') for b in (1,2,4) for s in (8,42,77)]
        if rec['split']=='replication':
            # Keep the original 31 routes and add exactly the nine registered ABC B policies.
            methods=[(x,'','') for x in ['BCD','WLG']+sweeps]
            methods += [(m,s,'') for m in ('Strict-PPO','Relaxed-PPO') for s in (8,42,77)]
            methods += [('Strict-rule:'+p,'',0) for p in ('straight','priority')]+[('Strict-rule:random','',s) for s in (1,2,3)]
            methods += [('Strict-rule:'+p,'',42) for p in ('original_priority_greedy','original_random')]
            methods += [('Relaxed-B'+str(b)+'-PPO',s,'') for b in (1,2,4) for s in (8,42,77)]
        for method,seed,rseed in methods:
            for stage in ('Raw','Refined'):
                yield tuple(map(str,(rec['split'],rec['source'],rec['map_id'],method,stage,seed,rseed)))

def snapshot(root,out):
    inv=inventory(root,out);recs=records(root)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    snap=out/('snapshot_'+stamp);snap.mkdir()
    seen={};counts={};errors=[];skipped=[];exported_maps={};map_route_counts={}
    route_writers={};artifact_ids={};n=0
    beg=time.monotonic();cpu=time.process_time()
    artifact_writer=CsvParts(snap/'00_common','artifacts',
                            ['artifact_id','kind','path','sha256'])

    def register_artifact(kind,path,hash_value):
        key=(kind,str(path),hash_value)
        if key not in artifact_ids:
            identifier='a%09d' % (len(artifact_ids)+1)
            artifact_ids[key]=identifier
            value=dict(artifact_id=identifier,kind=kind,path=str(path),sha256=hash_value)
            artifact_writer.write(value)
        return artifact_ids[key]

    for i,entry in enumerate(inv['receipts'],1):
        p=Path(entry['path']);base=Path(entry['root'])
        try:
            with shared_cpu(root,out):
                # Consume the entire generator first: its final receipt recheck
                # must pass before any route from this container is committed.
                container=list(container_routes(root,entry['kind'],p,base))
                validated=[];container_maps={}
                for row,stage,trace,rp,rsha,tp,tsha in container:
                    if labels(row,base) is None:continue
                    rec=recs.get(row.get('map_id'))
                    if rec is None:
                        skipped.append(dict(receipt=str(p),reason='Map outside requested Test/Validation/new900 manifests',map_id=row.get('map_id')));continue
                    value=audit_route(root,row,stage,trace,rec,base,container_maps)
                    if value is None:continue
                    key=route_key(value);identity=digest(value)
                    if key in seen:
                        require(seen[key]==identity,'Two committed caches disagree on the same route identity: '+str(key));continue
                    validated.append((key,identity,value,rp,rsha,tp,tsha))
                require(sha(p)==entry_hash(container,p),'Receipt changed during route verification; retry snapshot: '+str(p))
                for map_id,packed in container_maps.items():
                    if map_id in exported_maps:
                        require(exported_maps[map_id]==packed,'Duplicate map ID has unequal serialized priorities.')
                for key,identity,value,rp,rsha,tp,tsha in validated:
                    # Some containers contain duplicated aliases; they remain
                    # one route only when the full audited identity is equal.
                    if key in seen:
                        require(seen[key]==identity,'Duplicate route within container differs.');continue
                    group=route_group(value)
                    if group not in route_writers:
                        route_writers[group]=CsvParts(snap.joinpath(*group),'routes',FIELDS)
                    value.update(receipt_artifact_id=register_artifact('receipt',rp,rsha),
                                 trace_artifact_id=register_artifact('trace',tp,tsha))
                    route_writers[group].write(value)
                    seen[key]=identity;n+=1
                    exported_maps[value['map_id']]=container_maps[value['map_id']]
                    map_route_counts[value['map_id']]=map_route_counts.get(value['map_id'],0)+1
                    countkey='|'.join(map(str,(value['split'],value['source'],value['method'],value['stage'],value['train_seed'],value['rule_run_seed'])))
                    counts[countkey]=counts.get(countkey,0)+1
            if i==1 or i%100==0:
                write(out/'status.json',dict(state='exporting',snapshot=snap.name,containers=i,total_containers=len(inv['receipts']),routes=n,updated_at=now(),errors=len(errors)))
                print('[EXPORT]',i,'/',len(inv['receipts']),'containers;',n,'verified routes',flush=True)
        except (OSError,ValueError,RuntimeError,KeyError,TypeError) as e:
            errors.append(dict(receipt=str(p),kind=entry['kind'],error_type=type(e).__name__,error=str(e)))
            # Concurrently changing/inconsistent sources are not downgraded to
            # success. Other verified containers are retained in this snapshot.

    files=[]
    def add_parts(writer,role,group):
        for part in writer.close(create_empty=True):
            rel=Path(part['path']).relative_to(snap).as_posix()
            files.append(dict(path=rel,role=role,group=group,rows=part['rows'],
                              bytes=part['bytes'],sha256=part['sha256']))
    add_parts(artifact_writer,'artifact_dictionary','00_common')
    for group,writer in sorted(route_writers.items()):
        add_parts(writer,'routes','_'.join(group))

    map_fields=['split','source','map_id','map_sha256','height','width','priority_values','exported_route_count']
    map_writers={}
    for map_id in sorted(map_route_counts):
        value=dict(exported_maps[map_id],exported_route_count=map_route_counts[map_id])
        group=(value['split'],value['source'])
        if group not in map_writers:
            map_writers[group]=CsvParts(snap/'00_common'/('maps_'+'_'.join(group)),'maps',map_fields)
        map_writers[group].write(value)
    for group,writer in sorted(map_writers.items()):
        add_parts(writer,'maps','00_common')

    keys=['split','source','map_id','method','stage','train_seed','rule_run_seed']
    missing_writer=CsvParts(snap/'04_diagnostics','missing_routes',keys+['reason'])
    missing_count=0
    for key in expected_keys(recs):
        if key not in seen:
            missing_writer.write(dict(zip(keys,key),reason='No verified committed trace in snapshot; not regenerated'))
            missing_count+=1
    add_parts(missing_writer,'missing_routes','04_diagnostics')
    error_writer=CsvParts(snap/'04_diagnostics','source_errors',['receipt','kind','error_type','error'])
    for error in errors:error_writer.write(error)
    add_parts(error_writer,'source_errors','04_diagnostics')
    skipped_writer=CsvParts(snap/'04_diagnostics','ignored_unrequested',['receipt','reason','map_id'])
    for entry in skipped:skipped_writer.write(entry)
    add_parts(skipped_writer,'ignored_unrequested','04_diagnostics')

    # Metadata-only inventory is compressed and sharded separately as well.
    inventory_writer=CsvParts(snap/'04_diagnostics','inventory',['kind','path','root'])
    for entry in inv['receipts']:inventory_writer.write(entry)
    add_parts(inventory_writer,'inventory','04_diagnostics')
    archive_files={}
    for entry in files:
        archive_files.setdefault(entry['group'],[]).append((snap/entry['path'],entry['path']))
    archives=archive_groups(snap/'uploads',list(archive_files.items()))
    for entry in archives:entry['path']=Path(entry['path']).relative_to(out).as_posix()
    index=dict(version=VERSION,created_at=now(),snapshot=snap.name,
               max_part_bytes=MAX_BYTES,max_archive_bytes=MAX_BYTES,
               route_fields=FIELDS,files=files,archives=archives,
               reference_keys=['receipt_artifact_id','trace_artifact_id'],
               artifact_join='Join both route reference fields to artifact_dictionary.artifact_id.',
               upload_order='NEXT_UPLOAD.zip, then 00_common, 01_test_refined, 02_test_ppo_raw, 03_remaining, 04_diagnostics.',
               priorities='01 and 02 prioritize transfer after snapshot verification; this exporter does not recompute or interrupt live evaluations.')
    write(snap/'EXPORT_INDEX.json',index)
    require((snap/'EXPORT_INDEX.json').stat().st_size<=MAX_BYTES,'Index file exceeds size cap.')
    result=dict(version=VERSION,state='verification_failed' if errors else 'snapshot_exported',created_at=now(),
                snapshot=snap.name,coverage_complete=not missing_count and not errors,
                exported_routes=n,missing_routes=missing_count,error_count=len(errors),
                errors=errors[:20],errors_truncated=len(errors)>20,counts=counts,
                index=str((snap/'EXPORT_INDEX.json').relative_to(out)),
                index_sha256=sha(snap/'EXPORT_INDEX.json'),part_files=len(files),upload_archives=archives,
                source_containers=len(inv['receipts']),exported_maps=len(map_route_counts),known_manifest_maps=len(recs),
                dictionary_artifacts=len(artifact_ids),all_parts_within_20MB=all(x['bytes']<=MAX_BYTES for x in files),
                all_archives_within_20MB=all(x['bytes']<=MAX_BYTES for x in archives),
                map_scope='Only maps referenced by verified exported routes; not all input maps by default.',
                elapsed_wall_sec=time.monotonic()-beg,used_cpu_sec=time.process_time()-cpu,
                new_policy_inference=0,new_refinement=0,training_steps=0,gpu_use='none',
                note='Final frozen-scope snapshot after baseline, selectors, B, new900, and ABC completion gates. Missing/corrupt artifacts prevent FINAL_EXPORT_COMPLETE. No planning or inference.')
    write(out/'export_report.json',result);write(out/'status.json',result)
    write(snap/'export_report.json',result)
    tmp=out/'NEXT_UPLOAD.writing.zip'
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for path,name in ((snap/'EXPORT_INDEX.json','EXPORT_INDEX.json'),
                          (out/'export_report.json','export_report.json'),
                          (out/'status.json','status.json'),
                          (PACKAGE/'PACKAGE_SHA256.json','PACKAGE_SHA256.json'),
                          (PACKAGE/'README_KO.md','README_KO.md')):
            z.write(path,name)
    require(tmp.stat().st_size<=MAX_BYTES,'Index archive exceeds size cap; no oversized NEXT_UPLOAD emitted.')
    os.replace(tmp,out/'NEXT_UPLOAD.zip')
    print('[SNAPSHOT]',n,'exported;',missing_count,'missing;',len(errors),'errors;',len(archives),'split archives',flush=True)
    print('Upload index:',out/'NEXT_UPLOAD.zip',flush=True)
    print('Upload data (00_common -> 01_test_refined -> 02_test_ppo_raw first):',snap/'uploads',flush=True)
    return result


def entry_hash(container,path):
    # Empty/unsupported containers have no exported rows. Their current hash
    # is irrelevant to scored routes; a nonempty container carries original SHA.
    return container[0][4] if container else sha(path)


def refresh_upload_metadata(out):
    """Replace small metadata members atomically, including final/failed state."""
    current=Path(out)/'NEXT_UPLOAD.zip'
    if not current.is_file():return
    names=('status.json','FINAL_EXPORT_COMPLETE.json','DEPENDENCIES_READY.json','HANDOFF_COMPLETE.json')
    temp=Path(out)/('NEXT_UPLOAD.final-writing.'+str(os.getpid())+'.zip')
    with zipfile.ZipFile(current) as src, zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as dst:
        for member in src.infolist():
            if member.filename not in names:dst.writestr(member,src.read(member.filename))
        for name in names:
            path=Path(out)/name
            if path.is_file():dst.write(path,name)
    require(temp.stat().st_size<=MAX_BYTES,'Final metadata archive exceeds size cap.')
    os.replace(temp,current)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=PACKAGE.parent)
    p.add_argument('--phase',choices=('inventory','check','export'),default='inventory')
    p.add_argument('--lock-fd',type=int)
    args=p.parse_args();root=args.root.resolve();require(root.is_dir(),'Suite root missing.')
    verified_package();out=root/OUT;require(not out.is_symlink(),'Output directory symlink.');out.mkdir(exist_ok=True)
    if args.phase=='inventory':inventory(root,out);return
    from final_gate import inspect_dependencies,wait_for_dependencies,TerminalDependencyIncomplete
    if args.phase=='check':
        value=inspect_dependencies(root,deep=False)
        write(out/'preflight.json',dict(state='passed',version=VERSION,at=now(),gate=value,route_arrays_read=0,route_evaluations=0))
        print('[CHECK PASS] Package verified; completion metadata only; no route arrays or evaluation.')
        print(json.dumps(value,ensure_ascii=False,indent=2))
        from handoff_v1 import run_check
        run_check(root);return
    try:
        nice=os.nice(0)
        if nice<10:os.nice(10-nice)
    except OSError:pass
    fd=args.lock_fd
    if fd is None:fd=os.open(out/'.queue.lock',os.O_RDWR|os.O_CREAT|getattr(os,'O_NOFOLLOW',0),0o600)
    with os.fdopen(fd,'a+b') as queue:
        expected=os.stat(out/'.queue.lock',follow_symlinks=False);actual=os.fstat(queue.fileno())
        require((expected.st_dev,expected.st_ino)==(actual.st_dev,actual.st_ino),'Final-export lock mismatch.')
        try:fcntl.flock(queue.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Final export already registered; no duplicate started.')
        with (out/'.export.lock').open('a+b') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            receipt_created=False
            try:
                before=wait_for_dependencies(root,out)
                write(out/'DEPENDENCIES_READY.json',before)
                from collections import Counter
                scope=records(root)
                require(len(scope)==2300 and Counter((r['source'],r['split']) for r in scope.values())==
                    {('synthetic','validation'):180,('synthetic','test'):720,('osm','test'):500,('synthetic','replication'):900},
                    'Final export requires exactly historical1400 plus frozen New900 identities.')
                result=snapshot(root,out)
                after=inspect_dependencies(root,deep=True)
                require(after['state']=='ready','Dependency changed during snapshot; final receipt withheld.')
                require(after['fingerprint']==before['fingerprint'],'Dependency receipts changed during snapshot; final receipt withheld.')
                require(result['error_count']==0 and result['coverage_complete'],'Final snapshot has missing/corrupt routes; inspect diagnostics.')
                receipt=dict(state='completed',version=VERSION,completed_at=now(),export_report_sha256=sha(out/'export_report.json'),
                    index=result['index'],index_sha256=result['index_sha256'],snapshot=result['snapshot'],
                    exported_routes=result['exported_routes'],known_manifest_maps=result['known_manifest_maps'],
                    dependencies_fingerprint=before['fingerprint'],coverage_complete=True,error_count=0,
                    no_new_policy_inference=True,shard_limit_bytes=MAX_BYTES)
                write(out/'FINAL_EXPORT_COMPLETE.json',receipt)
                receipt_created=True
                refresh_upload_metadata(out)
                print('[FINAL EXPORT DONE] All registered route identities exported and verified.',flush=True)
            except TerminalDependencyIncomplete as exc:
                write(out/'status.json',dict(state='stopped',version=VERSION,updated_at=now(),
                    reason='terminal_dependency_incomplete',error=str(exc),dependencies=exc.gate,
                    queue_pid=os.getpid(),route_arrays_read=0,final_receipt_created=False))
                refresh_upload_metadata(out)
                print('[FINAL EXPORT STOPPED] Required dependency ended incomplete; no snapshot or success receipt was created. Retry START after upstream recovery.',flush=True)
            except BaseException as exc:
                if isinstance(exc,KeyboardInterrupt):raise
                if receipt_created:(out/'FINAL_EXPORT_COMPLETE.json').unlink()
                write(out/'status.json',dict(state='verification_failed',version=VERSION,at=now(),error_type=type(exc).__name__,error=str(exc),queue_pid=os.getpid()))
                refresh_upload_metadata(out)
                raise

if __name__=='__main__':main()
