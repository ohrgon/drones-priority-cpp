#!/usr/bin/env python3
"""Register exactly one final-export waiter; leave existing processes untouched."""
from __future__ import annotations
import argparse,fcntl,os,subprocess,sys
from pathlib import Path
from datetime import datetime,timezone
import export_routes as E


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=E.PACKAGE.parent)
    a=p.parse_args();root=a.root.resolve();E.verified_package();out=root/E.OUT
    E.require(root.is_dir() and not out.is_symlink(),'Invalid suite/output path.');out.mkdir(exist_ok=True)
    from handoff_v1 import require_start_allowed
    if not require_start_allowed(root):return
    fd=os.open(out/'.queue.lock',os.O_RDWR|os.O_CREAT|getattr(os,'O_NOFOLLOW',0),0o600)
    try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd);print('[ALREADY RUNNING] Existing final-export waiter preserved.');return
    try:
        receipt=out/'FINAL_EXPORT_COMPLETE.json'
        if receipt.is_file():
            r=E.read(receipt)
            E.require(r.get('state')=='completed' and E.sha(out/'export_report.json')==r['export_report_sha256'], 'Final receipt/report changed; no overwrite.')
            print('[ALREADY COMPLETED] Final snapshot retained:',r['snapshot']);return
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        log=out/('console_'+stamp+'_'+str(os.getpid())+'.log')
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
        with log.open('xb') as h:
            child=subprocess.Popen([sys.executable,'-B','-u',str(E.PACKAGE/'export_routes.py'),'--root',str(root),
                '--phase','export','--lock-fd',str(fd)],cwd=str(root),env=env,stdout=h,stderr=subprocess.STDOUT,
                start_new_session=True,pass_fds=(fd,))
        E.write(out/'launch.json',dict(pid=child.pid,started_at=E.now(),console=str(log),version=E.VERSION))
        print('[FINAL EXPORT QUEUED] PID:',child.pid,'; CPU only, 1 thread; completion gates then saved routes only.')
        print('Console:',log);print('Status:',out/'status.json');print('Upload index:',out/'NEXT_UPLOAD.zip')
        print('Data ZIPs remain capped at 20,000,000 bytes; this queue never starts training or evaluation.')
    finally:os.close(fd)

if __name__=='__main__':main()
