"""Shared on-disk record format, run identity, and timing gate."""
import contextlib
import csv
import fcntl
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

PKG = Path(__file__).resolve().parent
OUT = 'exp_SENSITIVITY_CPU_v1'
TIMING = 'exp_SELECTION_PLANNING_TIME_CPU_v1_2'
TIMING_CODE = 'abc_planning_time_cpu_v1_2'
VARIANTS = ('flat','binary','relocate5','opposite','random')
ALL = ('original',)+VARIANTS
THREAD_KEYS = ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS','NUMBA_NUM_THREADS')

def worker_env():
    values=os.environ.copy()
    values.update({k:'1' for k in THREAD_KEYS})
    values.update(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',MKL_DYNAMIC='FALSE',OMP_DYNAMIC='FALSE')
    return values

def now():
    return datetime.now(timezone.utc).isoformat()

def digest(data):
    return hashlib.sha256(data).hexdigest()

def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as src:
        for block in iter(lambda:src.read(1<<20),b''): h.update(block)
    return h.hexdigest()

def json_bytes(value):
    return json.dumps(value, separators=(',',':'), sort_keys=True, ensure_ascii=False,allow_nan=False).encode('utf-8')

def read(path):
    return json.loads(Path(path).read_bytes())

@contextlib.contextmanager
def replacing(path,mode='wb',**kwargs):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=tempfile.NamedTemporaryFile(mode,dir=path.parent,prefix='.inprogress-',delete=False,**kwargs)
    try:
        with tmp: yield tmp
        os.replace(tmp.name,path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)

def save(path,obj):
    with replacing(path) as f: f.write(json_bytes(obj))

def rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))

def route_path(out,candidate,condition,map_id):
    return out/'routes'/candidate/condition/(digest(map_id.encode('utf-8'))[:32]+'.json')

def store_route(path,row):
    save(path,dict(sha256=digest(json_bytes(row)),row=row))

def load_route(path,run_id,candidate,condition,map_id):
    wrapper=read(path)
    row=wrapper['row']
    if wrapper['sha256']!=digest(json_bytes(row)) or (row['run_id'],row['candidate_id'],row['condition'],row['map_id'])!=(run_id,candidate,condition,map_id):
        raise ValueError('Route record identity or checksum differs: '+str(path))
    return row

def source_differences(base,pins):
    problems={}
    for name,expected in pins.items():
        path=base/name
        try:
            if not path.is_file(): problems[name]='missing'
            elif file_sha(path)!=expected: problems[name]='hash differs'
        except OSError as exc:
            problems[name]=str(exc)
    return problems

def check_release():
    problems=source_differences(PKG,read(PKG/'PACKAGE_SHA256.json'))
    if problems:
        raise ValueError('Sensitivity release differs: '+json.dumps(problems,sort_keys=True))

def candidate_depends_on(candidate,relpath):
    from evaluate_native import ABC, NEW, RATIO, catalog
    cfg=next(row for row in catalog() if row['candidate_id']==candidate)
    package,_,local=relpath.partition('/')
    family=cfg['family']
    if family=='ratio-Strict':
        return package==RATIO
    if family=='Relaxed' and cfg['B']!=6:
        return package==ABC
    if package!=NEW: return False
    if local in {'common.py','cpu_coordination.py','route_worker.py','PACKAGE_SHA256.json'}:
        return True
    if family in {'BCD','WLG','Sweep'}: return local.startswith('frozen_baseline/')
    if family=='Strict-rule': return local.startswith('frozen_selectors/')
    return (local.startswith('frozen_main/') or local in
            {'provenance/models.json','frozen_selectors/provenance/ppo_reference_all.csv'})

def verify_sources(suite,candidate=None):
    """Release changes stop the run. Upstream differences hold only dependent workers."""
    check_release()
    pins=read(PKG/'provenance/dependency_pins.json')
    if candidate is not None:
        pins={n:h for n,h in pins.items() if candidate_depends_on(candidate,n)}
        if not pins:
            raise ValueError('No authenticated native dependencies for '+candidate)
    problems=source_differences(suite,pins)
    if problems and candidate is not None:
        raise ValueError('Native dependencies differ for '+candidate+': '+json.dumps(problems,sort_keys=True))
    return problems

def timing_gate(suite):
    folder=suite/TIMING
    receipt=folder/'COMPLETE.json'
    status=folder/'status.json'
    # Read the deployed timer's own terminal labels. The token check uses the actual
    # Python/script file path to avoid treating an inspection command as a worker.
    def terminal(s):
        return (s in {'completed','failed','stopped','cancelled','verification_failed','supervisor_stopped'} or isinstance(s,str) and s.startswith('completed_with_'))
    d=read(status) if status.exists() else {}
    r=read(receipt) if receipt.exists() else {}
    ended=terminal(r.get('state')) or terminal(d.get('state'))
    pids=[]
    for p in Path('/proc').glob('[0-9]*'):
        try:
            args=[os.fsdecode(x) for x in (p/'cmdline').read_bytes().split(b'\0') if x]
            if not args: continue
            scripts=[Path(a) for a in args if a.endswith(('/timing.py','/timing_worker.py')) or a in ('timing.py','timing_worker.py')]
            for script in scripts:
                actual=script if script.is_absolute() else Path(os.readlink(p/'cwd'))/script
                if actual.resolve().parent==(suite/TIMING_CODE).resolve():
                    pids.append(int(p.name));break
        except (ProcessLookupError,FileNotFoundError): continue
        except PermissionError:
            try:
                if p.stat().st_uid==os.getuid(): raise
            except FileNotFoundError: pass
    lock=folder/'.queue.lock'
    free=True
    if lock.exists():
        with lock.open('rb') as fp:
            try: fcntl.flock(fp,fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError: free=False
    return dict(ready=bool(ended and not pids and free),status=d.get('state'),receipt=r.get('state'),active_pids=pids,lock_free=free)
