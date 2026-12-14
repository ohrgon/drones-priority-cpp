"""CPU-only queue for the protocol of 3 December 2026."""
import argparse
import csv
import fcntl
import os
import subprocess
import sys
import time
import traceback
import zipfile
from pathlib import Path
from queue_io import ALL, OUT, PKG, digest, file_sha, json_bytes, load_route, now, read, replacing, route_path, rows, save, timing_gate, verify_sources, worker_env

def run_plan(suite,reviewed):
    from check_inputs import verify_check
    from evaluate_native import catalog
    check=suite/OUT/'check'
    receipt=verify_check(check)
    if reviewed!=receipt['variant_manifest_sha256']:
        raise ValueError('Use the full SHA-256 of the variant manifest that passed independent review.')
    differences=verify_sources(suite)
    if differences:
        print("[UPSTREAM] Candidates will verify their own inputs; differences:",differences,flush=True)
    ids=[r['candidate_id'] for r in catalog()]
    if len(ids)!=35 or len(set(ids))!=35:
        raise ValueError('Expected exactly 35 different candidates')
    identity=dict(variant_manifest_sha256=reviewed,
                  check_receipt_sha256=file_sha(check/'CHECK_COMPLETE.json'),
                  release_sha256=file_sha(PKG/'PACKAGE_SHA256.json'),candidates=ids)
    return dict(**identity,run_id=digest(json_bytes(identity)))

def start(args,suite):
    out=suite/OUT
    plan=run_plan(suite,args.reviewed_manifest)
    # Nonblocking lock persists across the supervisor and each worker. An orphaned
    # worker keeps a second invocation from interleaving output on a restart.
    with (out/'.queue.lock').open('a+b') as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print('[ALREADY REGISTERED]',out/'status.json');return
        old=out/'plan.json'
        if old.exists() and read(old)!=plan: raise ValueError('Existing run has different review/release identity')
        if (out/'COMPLETE.json').exists():
            receipt=read(out/'COMPLETE.json')
            if not args.retry_held or receipt.get('state')=='completed':
                ensure_archive(out,receipt)
                print('[ALREADY FINISHED]',out/'COMPLETE.json');return
            (out/'COMPLETE.json').rename(out/('prior_complete_'+str(time.time_ns())+'.json'))
        save(old,plan)
        stamp=str(time.time_ns())
        log=out/('console_'+stamp+'.log')
        with log.open('a') as stream:
            proc=subprocess.Popen([sys.executable,'-B',str(PKG/'run_queue.py'),'supervise','--suite-root',str(suite),
                                   '--workers',str(args.workers),'--lock-fd',str(lock.fileno()),'--abc-report',str(args.abc_report)],
                                  cwd=suite,stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                                  env=worker_env(),pass_fds=(lock.fileno(),),start_new_session=True)
        print('[QUEUED] supervisor',proc.pid,'workers',args.workers,'log',log)
        print('Status:',out/'status.json')

def launch(suite,candidate,run_id,fd):
    work=suite/OUT/'candidates'/candidate;work.mkdir(parents=True,exist_ok=True)
    with (work/'console.log').open('a') as stream:
        return subprocess.Popen([sys.executable,'-B',str(PKG/'sensitivity_worker.py'),str(suite),candidate,run_id],
                                cwd=suite,stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,env=worker_env(),
                                pass_fds=(fd,))

def assemble(suite,plan):
    out=suite/OUT
    maps=[r['map_id'] for r in rows(out/'check'/'selected_280.csv')]
    cols=['map_id','domain','pattern','tier','condition','candidate_id','stage','seed','B','success','T','Lw','T_pen','Lw_pen','relocate_m','moves','turns','start_r','start_c','start_heading','priority_sha256','family','run_id']
    count,excluded=0,{}
    with replacing(out/'per_route.csv','w',encoding='utf-8',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=cols,extrasaction='ignore');writer.writeheader()
        for candidate in plan['candidates']:
            work=out/'candidates'/candidate
            ref=work/'REFERENCE_PASS.json'
            cres=read(work/'status.json') if (work/'status.json').exists() else {}
            if cres.get('state') not in {'completed','completed_with_holds'} or not ref.exists() or read(ref).get('run_id')!=plan['run_id']:
                excluded[candidate]=cres.get('reason','Reference or worker completion missing')
                continue
            errors=read(work/'failures.json') if (work/'failures.json').exists() else []
            held={(e['condition'],e['map_id']) for e in errors}
            new_errors=[]
            def summary_row(condition,mid):
                row=load_route(route_path(out,candidate,condition,mid),plan['run_id'],candidate,condition,mid)
                return dict(row,domain=row['source'],success=int(row['success']),
                            T_pen=row['T_dagger'],Lw_pen=row['L_tilde'])
            def read_row(condition,mid):
                try:
                    return summary_row(condition,mid)
                except (OSError,ValueError,KeyError,TypeError) as exc:
                    new_errors.append(dict(candidate_id=candidate,condition=condition,map_id=mid,
                        error_type=type(exc).__name__,error='Assembly route check: '+str(exc)))
                    return None
            # An original reference must exist for every map before *any*
            # result from this candidate can enter the joined table.
            originals=[read_row('original',mid) for mid in maps]
            if any(row is None for row in originals) or any(c=='original' for c,_ in held):
                problem='Missing or damaged original route; candidate held'
                save(work/'failures.json',errors+new_errors)
                save(work/'status.json',dict(cres,state='held_reference',reason=problem,updated_at=now()))
                excluded[candidate]=problem
                continue
            writer.writerows(originals)
            count+=len(originals)
            for condition in ALL[1:]:
                for mid in maps:
                    if (condition,mid) in held: continue
                    row=read_row(condition,mid)
                    if row is not None:
                        writer.writerow(row)
                        count+=1
            if new_errors:
                save(work/'failures.json',errors+new_errors)
                save(work/'status.json',dict(cres,state='completed_with_holds',updated_at=now()))
            if held or new_errors:
                excluded[candidate]=len(held)+len(new_errors)
    return count,excluded

ARCHIVE_INPUTS=('plan.json','per_route.csv','check/variant_manifest.csv','check/selected_280.csv','check/CHECK_COMPLETE.json')

def archive(out,receipt=None):
    if receipt is None: receipt=read(out/'COMPLETE.json')
    paths=[out/x for x in ARCHIVE_INPUTS]
    missing=[str(path) for path in paths if not path.is_file()]
    if missing: raise FileNotFoundError('Missing archive input: '+', '.join(missing))
    paths+=sorted((out/'analysis').glob('*'))
    for candidate in read(out/'plan.json')['candidates']:
        paths.extend(out/'candidates'/candidate/name for name in ['status.json','REFERENCE_PASS.json','failures.json'])
    with replacing(out/'NEXT_UPLOAD.zip') as fp, zipfile.ZipFile(fp,'w',compression=zipfile.ZIP_DEFLATED,allowZip64=True) as z:
        z.writestr('COMPLETE.json',json_bytes(receipt))
        for p in paths:
            if p.is_file(): z.write(p,str(p.relative_to(out)))
    print('Summary archive:',out/'NEXT_UPLOAD.zip',flush=True)

def ensure_archive(out,receipt):
    try:
        with zipfile.ZipFile(out/'NEXT_UPLOAD.zip') as z:
            if (set(ARCHIVE_INPUTS).issubset(z.namelist()) and
                    z.read('COMPLETE.json')==json_bytes(receipt) and z.testzip() is None):
                return
    except (OSError,KeyError,zipfile.BadZipFile,EOFError):
        pass
    archive(out,receipt)

def publish(out,receipt):
    # A completion receipt is an assurance that its summary archive already exists.
    archive(out,receipt)
    save(out/'COMPLETE.json',receipt)

def supervise(args,suite):
    out=suite/OUT;plan=read(out/'plan.json')
    def status(state,**fields):
        save(out/'status.json',dict(state=state,queue_pid=os.getpid(),updated_at=now(),**fields))
    while True:
        try: gate=timing_gate(suite)
        except (OSError,ValueError) as exc: gate={'ready':False,'error':str(exc)}
        if gate['ready']: break
        status('waiting_timing',reason='Waiting for planning-time v1.2 to finish and release its processes and queue lock.',timing=gate)
        time.sleep(30)
    # Confirm actual runtime dependencies at the transition from waiting to work.
    if run_plan(suite,plan['variant_manifest_sha256'])!=plan: raise RuntimeError('Run inputs changed while queued')
    ids=sorted(plan['candidates'],key=lambda c:(0 if '_seed' in c else 1,plan['candidates'].index(c)))
    active={};ended={}
    pending=list(ids)
    while pending or active:
        while pending and len(active)<args.workers:
            cand=pending.pop(0)
            st=out/'candidates'/cand/'status.json'
            if st.exists() and read(st).get('state')=='completed':
                ended[cand]=0;continue
            active[cand]=launch(suite,cand,plan['run_id'],args.lock_fd)
        for cand,proc in list(active.items()):
            rc=proc.poll()
            if rc is None: continue
            ended[cand]=rc;del active[cand]
            st=out/'candidates'/cand/'status.json'
            s=read(st) if st.exists() else {}
            if rc and s.get('state') not in {'held_reference','held_error','completed_with_holds'}:
                save(st,dict(state='held_error',reason='Worker exit '+str(rc),updated_at=now()))
        progress={}
        for cand in active:
            p=out/'candidates'/cand/'status.json'
            if p.exists():
                v=read(p);progress[cand]={k:v[k] for k in ('phase','saved','elapsed_sec','updated_at') if k in v}
        status('running',active=[dict(job_id=c,phase='evaluate',pid=p.pid) for c,p in active.items()],progress=progress,
               completed_candidates=len(ended),held_candidates=[c for c,rc in ended.items() if rc])
        if active:time.sleep(5)
    status('assembling')
    count,excluded=assemble(suite,plan)
    status('analyzing',completed_routes=count)
    abc=args.abc_report if args.abc_report.is_absolute() else suite/args.abc_report
    analysis=subprocess.run([sys.executable,'-B',str(PKG/'analyze.py'),'--routes',str(out/'per_route.csv'),
                             '--conditions',str(out/'check'/'variant_manifest.csv'),'--abc-report',str(abc),
                             '--output',str(out/'analysis')],cwd=suite,env=worker_env())
    is_full=(count==35*280*6 and not excluded)
    report=out/'analysis'/'analysis_status.json'
    sig=read(report) if report.exists() else {}
    stats_full=analysis.returncode==0 and bool(sig.get('complete_abc',False))
    state='completed' if is_full and stats_full else 'completed_with_holds'
    summary=dict(state=state,finished_at=now(),run_id=plan['run_id'],routes=count,expected=58800,
                 held=excluded,route_evaluation_complete=is_full,analysis_returncode=analysis.returncode,
                 analysis_complete=stats_full,action_storage='routes/<candidate>/<condition>/<map-key>.json')
    publish(out,summary)
    status(state,**{k:v for k,v in summary.items() if k!='state'})

def main():
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['start','supervise','status','archive','integrity'])
    p.add_argument('--suite-root',type=Path,default=PKG.parent)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--reviewed-manifest');p.add_argument('--lock-fd',type=int)
    p.add_argument('--retry-held',action='store_true')
    p.add_argument('--abc-report',type=Path,default=Path('exp_SELECTION_ANALYSIS_RESULTS_v1_1/analysis_report.json'))
    a=p.parse_args();suite=a.suite_root.resolve()
    if a.workers<1: p.error('workers must be positive')
    if a.command=='integrity':
        differences=verify_sources(suite)
        for name,reason in differences.items(): print('[UPSTREAM]',reason,name)
        print('[CHECK PASS] sensitivity package verified; upstream differences:',len(differences),
              '(each affected candidate is checked before evaluation).')
    elif a.command=='status':
        for n in ['status.json','COMPLETE.json']:
            f=suite/OUT/n
            if f.exists(): print(f.name,f.read_text())
        if not (suite/OUT/'status.json').exists(): print('No sensitivity queue status yet.')
    elif a.command=='archive': archive(suite/OUT)
    elif a.command=='start': start(a,suite)
    else:
        try: supervise(a,suite)
        except Exception as e:
            save(suite/OUT/'status.json',dict(state='stopped',error=type(e).__name__+': '+str(e),updated_at=now()))
            traceback.print_exc();raise

if __name__=='__main__': main()
