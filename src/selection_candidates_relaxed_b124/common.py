"""Isolated ABC supplement I/O; no writes to any existing experiment."""
from __future__ import annotations
import csv, hashlib, json, math, os, tempfile, zipfile
from datetime import datetime, timezone
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES']=''
for _thread_name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_thread_name]='1'

PACKAGE=Path(__file__).resolve().parent
VERSION='abc_relaxed_b124_new900_val180_cpu_v1_20261202'
OUT='exp_SELECTION_RELAXED_B124_CPU_v1'
NEW_OUT='exp_CONFIRMATION900_CPU_v1_1'
B_OUT='exp_B124_MATCHED_40M_seed8_77_gpu23_v1'
POLICIES=tuple(f'B{b}_seed{s}' for b in (1,2,4) for s in (8,42,77))+('strict_seed42',)
FINAL_STEPS=40_001_536
ATOL=2e-6

def require(ok,message):
    if not ok: raise RuntimeError(message)
def now():return datetime.now(timezone.utc).isoformat()
def read(path):
    p=Path(path);require(not p.is_symlink(),'Symlink metadata refused: '+str(p))
    return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def safe(x):
    if isinstance(x,dict):return {str(k):safe(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [safe(v) for v in x]
    if isinstance(x,Path):return str(x)
    if isinstance(x,float) and not math.isfinite(x):return None
    if hasattr(x,'item'):return safe(x.item())
    return x
def write(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    require(not p.is_symlink(),'Symlink output refused: '+str(p))
    tmp=p.with_name(p.name+'.writing.'+str(os.getpid()))
    with tmp.open('w',encoding='utf-8') as f:
        json.dump(safe(value),f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
def freeze(path,value):
    p=Path(path)
    if p.exists():require(read(p)==safe(value),'Frozen identity changed: '+str(p))
    else:write(p,value)
def csv_read(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def csv_write(path,rows):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.writing.'+str(os.getpid()))
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with tmp.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(safe(rows));f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
def status(out,**fields):
    # Avoid duplicate updated_at from a merged worker status.
    value=dict(fields);value['updated_at']=now();write(Path(out)/'status.json',value)
def package_files():
    return {str(p.relative_to(PACKAGE)):sha(p) for p in sorted(PACKAGE.rglob('*'))
            if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc'
            and p.name!='PACKAGE_SHA256.json' and 'verification' not in p.relative_to(PACKAGE).parts}
def verify_package():
    expected=read(PACKAGE/'PACKAGE_SHA256.json')['files'];actual=package_files()
    require(actual==expected,'Package files changed; use the reviewed immutable package.')
    return digest(expected)
def beneath(path,root):
    p=Path(path).resolve();r=Path(root).resolve();require(p==r or r in p.parents,'Path escapes owned directory: '+str(p));return p

def upload(out):
    out=Path(out);target=out/'NEXT_UPLOAD.zip';tmp=out/('NEXT_UPLOAD.writing.'+str(os.getpid())+'.zip')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob('*')):
            if not f.is_file() or f.name.startswith('.') or f.name.endswith('.zip') or '.writing.' in f.name:continue
            rel=f.relative_to(out)
            if 'maps' in rel.parts:continue
            if f.suffix not in ('.json','.csv','.txt','.log'):continue
            if f.suffix=='.log':
                z.writestr(str(rel),f.read_bytes()[-100000:])
            else:z.write(f,str(rel))
        for f in sorted((PACKAGE/'protocol').glob('*.md')):z.write(f,'protocol/'+f.name)
        z.write(PACKAGE/'PACKAGE_SHA256.json','package/PACKAGE_SHA256.json')
        z.writestr('ROUTE_DATA_NOTE.txt','Native per-map traces remain under policies/<policy>/<validation|replication>/maps/<maphash>/{raw_trace,refined_trace}.npz. route_index.csv lists exact paths and SHA256. NEXT_UPLOAD contains metrics and receipts, not bulky route arrays.\n')
    os.replace(tmp,target)
def safe_upload(out):
    try:upload(out)
    except (OSError,ValueError,RuntimeError) as e:print('[UPLOAD WARNING]',str(e),flush=True)
