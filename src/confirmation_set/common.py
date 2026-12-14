"""Atomic, fail-closed helpers for a new CPU-only experiment output."""
from __future__ import annotations
import csv, hashlib, json, math, os, sys, time, zipfile
from pathlib import Path
from datetime import datetime, timezone

os.environ['CUDA_VISIBLE_DEVICES'] = ''
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
sys.dont_write_bytecode = True
PACKAGE = Path(__file__).resolve().parent
OUT = 'exp_CONFIRMATION900_CPU_v1_1'
VERSION = 'newmaps_replication_cpu_v1_1_final_20261201'
SEED = 20261201
PROTOCOL_SHA = '6a7ddb25d819b7f9c621c15a1c6aea522c3376ee73fe6440de1d5cf123618ebe'
MANIFEST_SHA = '54ba0231a4418b4ffba7c903a4780d98f5e9360b256467b024400ebe6027cd2a'
GENERATOR_SHA = '0ce1c1177a36430362fadbda80e5274c74e133f24162921af0af60f448cac011'
ADDENDUM1_SHA = '6b72cc1110d679ed84438a4e91e7443df16a27d6a1194381f46d3938687208a2'
ADDENDUM2_SHA = 'b3fcf351a0fb84af39b11c2cd69a8df4c9849562749dcfeea7a5a983e7c67ea1'

def require(ok, message):
    if not ok: raise RuntimeError(message)
def now(): return datetime.now(timezone.utc).isoformat()
def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20), b''): h.update(block)
    return h.hexdigest()
def digest(value): return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def safe(v):
    if isinstance(v,dict): return {str(k):safe(x) for k,x in v.items()}
    if isinstance(v,(tuple,list)): return [safe(x) for x in v]
    if hasattr(v,'tolist'): return safe(v.tolist())
    if isinstance(v,float) and not math.isfinite(v): return None
    return v
def write(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    require(not path.is_symlink(), 'Symlink output refused: '+str(path))
    tmp=path.with_name(path.name+'.writing.'+str(os.getpid()))
    tmp.write_text(json.dumps(safe(value),sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(tmp,path)
def csv_read(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def csv_write(path, rows):
    rows=list(rows); path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    keys=list(dict.fromkeys(k for r in rows for k in r))
    tmp=path.with_name(path.name+'.writing.'+str(os.getpid()))
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader()
        for r in rows: w.writerow({k:json.dumps(v,sort_keys=True) if isinstance(v,(list,dict)) else v for k,v in safe(r).items()})
    os.replace(tmp,path)
def save_npz(path, arrays):
    import numpy as np
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.writing.'+str(os.getpid()))
    with tmp.open('wb') as f: np.savez_compressed(f,**arrays)
    os.replace(tmp,path)
def array_hash(a):
    import numpy as np
    a=np.ascontiguousarray(a,dtype=np.uint8)
    return hashlib.sha256(np.asarray(a.shape,dtype='<i8').tobytes()+a.tobytes()).hexdigest()
def package_files():
    return {p.relative_to(PACKAGE).as_posix():sha(p) for p in sorted(PACKAGE.rglob('*'))
        if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc'
        and p.relative_to(PACKAGE).parts[0] != 'verification' and p!=PACKAGE/'PACKAGE_SHA256.json'}
def verify_package():
    expected=read(PACKAGE/'PACKAGE_SHA256.json')['files']
    require(package_files()==expected,'Package changed after freeze; do not edit a launched experiment.')
    for name,value in [('PROTOCOL_KO.md',PROTOCOL_SHA),('newmaps_seed20261201_manifest.csv',MANIFEST_SHA),('generate_synthetic_50x50_best_patterns.py',GENERATOR_SHA)]:
        require(sha(PACKAGE/'provenance'/name)==value,'Frozen user input changed: '+name)
    require(sha(PACKAGE/'provenance/PROTOCOL_ADDENDUM_2_KO.md')==ADDENDUM2_SHA,'Addendum2 changed.')
    require(sha(PACKAGE/'provenance/PROTOCOL_ADDENDUM_1_KO.md')==ADDENDUM1_SHA,'Addendum1 changed.')
    pending=read(PACKAGE/'REVIEW_BLOCKERS.json')
    require(not pending.get('blocking_items'),'Unresolved release blocker.')
    return digest(expected)
def status(out, **fields):
    """Explicit merge avoids duplicate updated_at keyword expansion."""
    payload=dict(fields); payload['updated_at']=now(); write(Path(out)/'status.json',payload)
def compact_upload(out):
    out=Path(out); tmp=out/('NEXT_UPLOAD.writing.'+str(os.getpid())+'.zip')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for folder,dirs,files in os.walk(out,onerror=lambda _:None):
            dirs[:]=[d for d in dirs if d not in ('maps','routes','classical','secondary','__pycache__','resume','tensorboard')]
            for name in sorted(files):
                if name.startswith('.') or name.startswith('NEXT_UPLOAD') or '.writing.' in name: continue
                path=Path(folder)/name
                if path.suffix not in ('.json','.csv','.log','.txt','.md') or path.is_symlink(): continue
                try: z.write(path,path.relative_to(out).as_posix())
                except OSError: continue
        for name in ('PROTOCOL_KO.md','PROTOCOL_ADDENDUM_1_KO.md','PROTOCOL_ADDENDUM_2_KO.md','newmaps_seed20261201_manifest.csv','models.json'):
            z.write(PACKAGE/'provenance'/name,'provenance/'+name)
        z.write(PACKAGE/'REVIEW_BLOCKERS.json','provenance/REVIEW_BLOCKERS.json')
        z.write(PACKAGE/'PACKAGE_SHA256.json','provenance/PACKAGE_SHA256.json')
        z.writestr('TRACE_LOCATION.txt','All arrays, actions and first-visit traces remain in '+str(out)+'. Compact upload excludes NPZ traces.\n')
    os.replace(tmp,out/'NEXT_UPLOAD.zip')
def safe_upload(out):
    try: compact_upload(out)
    except Exception as e: print('[UPLOAD SKIPPED]',type(e).__name__,str(e),flush=True)
