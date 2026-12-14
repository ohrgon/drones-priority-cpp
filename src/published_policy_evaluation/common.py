"""Only this package's outputs may be written. No GPU or training imports."""
from __future__ import annotations
import csv, hashlib, json, math, os, stat, sys, zipfile
from pathlib import Path
from datetime import datetime, timezone
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['PYTHONDONTWRITEBYTECODE']='1'
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
sys.dont_write_bytecode=True
PACKAGE=Path(__file__).resolve().parent
OUT='exp_PUBLISHED_POLICY_CPU_v1'
VERSION='kjrs13_published_cpu_v1_20261201'
NEW_OUT='exp_CONFIRMATION900_CPU_v1_1'
ADDENDUM_SHA='b3fcf351a0fb84af39b11c2cd69a8df4c9849562749dcfeea7a5a983e7c67ea1'
ADDENDUM1_SHA='6b72cc1110d679ed84438a4e91e7443df16a27d6a1194381f46d3938687208a2'
NEW_MANIFEST_SHA='54ba0231a4418b4ffba7c903a4780d98f5e9360b256467b024400ebe6027cd2a'
PROTOCOL_SHA='6a7ddb25d819b7f9c621c15a1c6aea522c3376ee73fe6440de1d5cf123618ebe'

def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def now():return datetime.now(timezone.utc).isoformat()
def read(path):
    path=Path(path);require(not path.is_symlink(),'Symlink metadata refused: '+str(path))
    return json.loads(path.read_text(encoding='utf-8-sig'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def safe(v):
    if isinstance(v,dict):return {str(k):safe(x) for k,x in v.items()}
    if isinstance(v,(tuple,list)):return [safe(x) for x in v]
    if hasattr(v,'tolist'):return safe(v.tolist())
    if isinstance(v,float) and not math.isfinite(v):return None
    return v
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    require(not path.is_symlink(),'Symlink output refused: '+str(path))
    tmp=path.with_name(path.name+'.writing.'+str(os.getpid()))
    with tmp.open('w',encoding='utf-8') as f:json.dump(safe(value),f,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False);f.write('\n')
    os.replace(tmp,path)
def csv_read(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def csv_write(path,rows):
    rows=list(rows);path=Path(path);require(not path.is_symlink(),'Symlink CSV refused')
    fields=list(dict.fromkeys(k for r in rows for k in r))
    tmp=path.with_name(path.name+'.writing.'+str(os.getpid()))
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for row in rows:w.writerow({k:json.dumps(v,sort_keys=True) if isinstance(v,(dict,list)) else v for k,v in safe(row).items()})
    os.replace(tmp,path)
def array_hash(a):
    import numpy as np
    a=np.ascontiguousarray(a,dtype=np.uint8)
    return hashlib.sha256(np.asarray(a.shape,dtype='<i8').tobytes()+a.tobytes()).hexdigest()
def package_files():
    return {p.relative_to(PACKAGE).as_posix():sha(p) for p in sorted(PACKAGE.rglob('*')) if p.is_file()
            and '__pycache__' not in p.parts and p.suffix!='.pyc' and p!=PACKAGE/'PACKAGE_SHA256.json'
            and p.relative_to(PACKAGE).parts[0]!='verification'}
MODEL_SHA='ef88d12484fa6aca5841d1ec8b5f9f0df084552c3a9f8033f6d6889063400030'
ADDENDUM3_SHA='e1760bb0aab05b2e2f1cbdee3912cad7b2e151f50033cb24f5b3edc8b7e836f7'

def verify_package():
    expected=read(PACKAGE/'PACKAGE_SHA256.json')['files']
    require(package_files()==expected,'Frozen package differs. Do not edit a launched package.')
    require(sha(PACKAGE/'provenance/PROTOCOL_ADDENDUM_2_KO.md')==ADDENDUM_SHA,'Addendum 2 differs')
    require(sha(PACKAGE/'provenance/PROTOCOL_ADDENDUM_1_KO.md')==ADDENDUM1_SHA,'Addendum 1 differs')
    require(sha(PACKAGE/'provenance/newmaps_seed20261201_manifest.csv')==NEW_MANIFEST_SHA,'New900 manifest differs')
    require(sha(PACKAGE/'provenance/PROTOCOL_ADDENDUM_3_KO.md')==ADDENDUM3_SHA,'Addendum 3 differs')
    require(sha(PACKAGE/'models/ppo_grid_model.zip')==MODEL_SHA,'Published model hash differs')
    return digest(expected)
def lock_open(path):
    fd=os.open(path,os.O_CREAT|os.O_RDWR|getattr(os,'O_NOFOLLOW',0),0o600)
    if not stat.S_ISREG(os.fstat(fd).st_mode):os.close(fd);raise RuntimeError('Lock is not regular')
    return fd
def upload_safely(out):
    try:
        out=Path(out);tmp=out/('NEXT_UPLOAD.writing.'+str(os.getpid())+'.zip')
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
            names=['status.json','plan.json','launch.json','preflight.json','error.json','reference_gate.json',
                   'reference_gate_checks.csv','reference_gate_per_run.csv','published_reference_checks.csv',
                   'raw_per_run.csv','refined_per_run.csv','summary.csv','existing_complete.json',
                   'new900_complete.json','test_complete.json','published_routes.csv.gz','published_routes_manifest.json']
            for name in names:
                try:
                    f=out/name
                    if f.is_file() and not f.is_symlink():z.writestr(name,f.read_bytes())
                except OSError:continue
            for phase in ('strict_synthetic_test','strict_osm_test','strict_validation','strict_replication'):
                for relative in ('per_phase/'+phase+'.csv','completed_phases/'+phase+'.json'):
                    f=out/relative
                    if f.is_file() and not f.is_symlink():z.write(f,relative)
            for name in ('PROTOCOL_ADDENDUM_1_KO.md','PROTOCOL_ADDENDUM_2_KO.md','PROTOCOL_ADDENDUM_3_KO.md','newmaps_seed20261201_manifest.csv'):
                z.write(PACKAGE/'provenance'/name,'provenance/'+name)
            z.write(PACKAGE/'PACKAGE_SHA256.json','package/PACKAGE_SHA256.json')
            z.writestr('TRACE_LOCATION.txt','Full native traces and segment audits: '+str(out/'routes')+'\nCanonical actions: 0 U, 1 R, 2 D, 3 L.\n')
        os.replace(tmp,out/'NEXT_UPLOAD.zip')
    except Exception as exc:print('[UPLOAD SKIPPED]',type(exc).__name__,str(exc),flush=True)
