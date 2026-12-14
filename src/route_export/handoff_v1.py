#!/usr/bin/env python3
"""Explicit, identity-checked handoff of one inactive final-export v1 waiter.

CHECK never signals a process. Only the explicit --handoff action may briefly
freeze and terminate the verified inactive waiter. Old files are never written.
"""
from __future__ import annotations
import argparse,fcntl,json,os,select,signal,subprocess,sys,time
from pathlib import Path
import export_routes as E
from final_gate import lock_free
from process_identity import process_info,same_instance,package_processes,owned_flock_files

OLD_PACKAGE='route_export_final_cpu_v1'
OLD_OUT='exp_ROUTE_EXPORT_FINAL_CPU_v1'
OLD_VERSION='route_export_final_cpu_v1_20261202'
LOCKS=('.queue.lock','.export.lock')


def safe_path(root,path):
    root=Path(root).resolve();path=Path(path)
    E.require(path.is_relative_to(root),'Path is outside the suite.')
    for p in (path,*path.parents):
        if p==root:break
        E.require(not p.is_symlink(),'Symlink refused: '+str(p))
    return path


def installed_v1(root):
    package=safe_path(root,root/OLD_PACKAGE)
    if not package.exists():return dict(state='absent')
    expected=E.read(package/'PACKAGE_SHA256.json')
    E.require(expected.get('version')==OLD_VERSION,'Unknown v1 manifest version.')
    files=expected.get('files');E.require(isinstance(files,dict),'Invalid old manifest.')
    allow=E.read(E.PACKAGE/'provenance/v1_runtime_allowlist.json')
    E.require(sorted(files)==allow['expected_manifest_paths'],'Old manifest file membership is not a known v1 release.')
    actual={p.relative_to(package).as_posix():E.sha(safe_path(root,p)) for p in package.rglob('*') if p.is_file()
        and p.name!='PACKAGE_SHA256.json' and '__pycache__' not in p.parts
        and p.relative_to(package).parts[0]!='verification' and p.suffix!='.pyc'}
    E.require(files==actual,'Installed old package does not match its own manifest.')
    for name,hashes in allow['runtime_sha256'].items():
        E.require(actual.get(name) in hashes,'Old runtime file is not an allowed v1 version: '+name)
    return dict(state='verified',manifest_sha256=E.sha(package/'PACKAGE_SHA256.json'),
        export_sha256=actual['export_routes.py'],runtime_sha256={k:actual[k] for k in allow['runtime_sha256']},
        labels_fixed=actual['export_routes.py']==allow['corrected_export_sha256'],terminal_wait_fix=False,
        verification_basis='installed_manifest_self_consistency_and_runtime_allowlist',
        old_archive_sha256_verified=False)


def no_snapshot(out):
    E.require(not (out/'FINAL_EXPORT_COMPLETE.json').exists(),'Old export already has a final receipt; no handoff.')
    E.require(not (out/'DEPENDENCIES_READY.json').exists(),'Old exporter has passed its wait gate; no handoff.')
    E.require(not (out/'export_report.json').exists(),'Old export has a report; preserve it and review separately.')
    E.require(not list(out.glob('snapshot_*')),'Old snapshot has begun or exists; no handoff.')


def inspect_old(root):
    """All inspection is metadata/process/lock only; no route data is read."""
    root=Path(root).resolve();out=safe_path(root,root/OLD_OUT)
    evidence=dict(old_package=OLD_PACKAGE,old_output=OLD_OUT,new_output=E.OUT,new_version=E.VERSION,
        inspected_at=E.now(),route_arrays_read=0,process_signals_sent=0)
    try:
        evidence['installed']=installed_v1(root)
        procs=package_processes(root,(OLD_PACKAGE,),(OLD_OUT,))
        evidence['old_processes']=procs
        locks={n:lock_free(out/n) for n in LOCKS};evidence['old_locks_released']=locks
        if not out.exists():
            E.require(not procs,'Old package process exists without its output.')
            return dict(evidence,state='no_old_queue',handoff_eligible=False,reason='No old final-export queue/output exists.')
        for n in ('status.json','launch.json'):
            p=safe_path(root,out/n)
            if p.is_file():evidence['old_'+n[:-5]+'_sha256']=E.sha(p)
        status=E.read(out/'status.json') if (out/'status.json').is_file() else {}
        launch=E.read(out/'launch.json') if (out/'launch.json').is_file() else {}
        evidence['old_state']=status.get('state');evidence['old_launch']=launch
        if (out/'FINAL_EXPORT_COMPLETE.json').is_file():
            r=E.read(out/'FINAL_EXPORT_COMPLETE.json')
            E.require(r.get('state')=='completed' and r.get('coverage_complete') is True and r.get('error_count')==0,
                'Old final receipt is not a complete snapshot.')
            E.require(E.sha(out/'export_report.json')==r['export_report_sha256'],'Old final report hash differs.')
            E.require(not procs and all(locks.values()),'Old completed exporter has not yet exited.')
            return dict(evidence,state='old_completed',handoff_eligible=False,reason='Existing complete snapshot is preserved; replacement is unnecessary.')
        if not procs and all(locks.values()):
            return dict(evidence,state='old_inactive',handoff_eligible=False,
                reason='Old process is already absent and locks are free. Explicit handoff is needed only if its status is stale waiting.')
        E.require(evidence['installed']['state']=='verified','Active old package could not be verified.')
        pid=launch.get('pid');E.require(isinstance(pid,int) and pid>1,'Old launch PID is missing.')
        E.require(len(procs)==1 and procs[0]['pid']==pid,'Old process membership differs; no signals permitted.')
        info=procs[0]
        E.require(info['uid']==os.getuid(),'Old process belongs to another account.')
        E.require(info['cwd']==str(root),'Old process cwd is not this suite.')
        argv=info['cmdline'];script=str(root/OLD_PACKAGE/'export_routes.py')
        E.require(len(argv)==10 and argv[1:4]==['-B','-u',script] and argv[4:8]==['--root',str(root),'--phase','export']
            and argv[8]=='--lock-fd' and argv[9].isdigit(),'Old process command is not the known export launcher command.')
        # argv is python -B -u script --root ROOT --phase export --lock-fd FD (10 entries).
        E.require(not info['children'],'Old export unexpectedly has child processes.')
        E.require(status.get('version')==OLD_VERSION and status.get('queue_pid')==pid,'Old status/PID/version differs.')
        E.require(status.get('state')=='waiting_dependencies' and status.get('route_arrays_read')==0,
            'Only an inactive waiting_dependencies exporter can be handed off.')
        no_snapshot(out)
        E.require(not any(locks.values()),'Expected old queue/export lock is not held.')
        owned=owned_flock_files(info,[out/n for n in LOCKS]);E.require(all(owned.values()),'Old PID does not own both export locks.')
        evidence.update(old_identity=info,old_pid=pid,old_pid_start_ticks=info['start_ticks'],old_cmdline=argv,
            old_cwd=info['cwd'],old_lock_ownership=owned)
        labels='already fixed' if evidence['installed']['labels_fixed'] else 'old labels and rule-seed bug present'
        return dict(evidence,state='handoff_available',handoff_eligible=True,
            reason=labels+'; v1.1 also terminates cleanly when a required upstream job has terminally incomplete results.')
    except (OSError,ValueError,TypeError,KeyError,RuntimeError) as exc:
        return dict(evidence,state='blocked',handoff_eligible=False,reason=str(exc))


def run_check(root):
    root=Path(root).resolve();out=root/E.OUT
    result=inspect_old(root);E.write(out/'HANDOFF_CHECK.json',result)
    print('[V1 INSPECTION] '+result['state']+': '+result['reason'])
    if result['handoff_eligible']:
        print('Only this explicit command stops the verified inactive old export and starts v1.1:')
        print('bash route_export_final_cpu_v1_1/HANDOFF_FROM_V1.sh --pid '+str(result['old_pid'])
            +' --check-sha256 '+E.sha(out/'HANDOFF_CHECK.json'))
    else:print('No process was signalled. Existing experiment files were not changed.')
    return result


def verify_handoff_receipt(root):
    out=root/E.OUT;p=out/'HANDOFF_COMPLETE.json'
    if not p.is_file():return False
    r=E.read(p)
    E.require(r.get('state')=='completed' and r.get('old_output')==OLD_OUT and r.get('old_package')==OLD_PACKAGE
        and r.get('new_output')==E.OUT and r.get('new_version')==E.VERSION,'Handoff receipt scope differs.')
    E.require(r.get('old_exit_verified') is True and all(r.get('old_locks_released',{}).get(n) is True for n in LOCKS),
        'Handoff receipt did not verify exit and locks.')
    E.require(E.sha(root/OLD_PACKAGE/'PACKAGE_SHA256.json')==r['old_package_manifest_sha256'],'Old manifest changed after handoff.')
    E.require(E.sha(root/OLD_OUT/'status.json')==r['old_status_sha256'],'Old status changed after handoff.')
    E.require(E.sha(root/OLD_OUT/'launch.json')==r['old_launch_sha256'],'Old launch changed after handoff.')
    E.require(not package_processes(root,(OLD_PACKAGE,),(OLD_OUT,)),'Old export process is active again.')
    E.require(all(lock_free(root/OLD_OUT/n) for n in LOCKS),'Old export lock is held again.')
    return True


def require_start_allowed(root):
    root=Path(root).resolve()
    if verify_handoff_receipt(root):return True
    result=inspect_old(root)
    if result['state']=='no_old_queue':return True
    if result['state']=='old_inactive' and result.get('old_state') not in ('waiting_dependencies','waiting_cpu','exporting','running'):
        return True
    if result['state']=='old_completed':
        print('[ALREADY COMPLETED V1] Complete existing snapshot preserved; no replacement queue started.');return False
    raise RuntimeError('Old final export must not be duplicated. Run CHECK and its explicit HANDOFF command first: '+result['reason'])


def handoff(root,pid,check_sha256,start=True):
    root=Path(root).resolve();out=root/E.OUT;E.verified_package();out.mkdir(exist_ok=True)
    report=out/'HANDOFF_CHECK.json';E.require(report.is_file() and E.sha(report)==check_sha256,'CHECK report changed or missing; rerun CHECK.')
    checked=E.read(report);E.require(checked.get('handoff_eligible') is True and checked.get('old_pid')==pid,'CHECK did not authorize this PID.')
    E.require(hasattr(os,'pidfd_open') and hasattr(signal,'pidfd_send_signal'),'Linux pidfd support is required; no process was signalled.')
    fd=os.open(out/'.handoff.lock',os.O_RDWR|os.O_CREAT|getattr(os,'O_NOFOLLOW',0),0o600)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        E.require(not (out/'launch.json').exists(),'New queue has already been registered; no handoff.')
        current=inspect_old(root);E.require(current.get('handoff_eligible') is True,current['reason'])
        expected=checked['old_identity'];E.require(same_instance(current.get('old_identity'),expected),'Old process generation changed after CHECK.')
        E.require(current['installed']['manifest_sha256']==checked['installed']['manifest_sha256']
            and current['old_launch_sha256']==checked['old_launch_sha256'],'Old package/launch changed after CHECK.')
        pfd=os.pidfd_open(pid,0);paused=False;termination_sent=False
        try:
            E.require(same_instance(process_info(pid),expected),'PID changed before handoff.')
            signal.pidfd_send_signal(pfd,signal.SIGSTOP);paused=True
            deadline=time.monotonic()+3
            while time.monotonic()<deadline:
                info=process_info(pid)
                if info and info['state'] in ('T','t'):break
                time.sleep(.02)
            E.require(info and info['state'] in ('T','t'),'Could not freeze the one exporter; no termination sent.')
            frozen=inspect_old(root);E.require(frozen.get('handoff_eligible') is True,frozen['reason'])
            E.require(same_instance(frozen.get('old_identity'),expected),'Frozen process identity differs.')
            old_status_sha=frozen['old_status_sha256'];old_launch_sha=frozen['old_launch_sha256']
            signal.pidfd_send_signal(pfd,signal.SIGTERM);termination_sent=True
            signal.pidfd_send_signal(pfd,signal.SIGCONT);paused=False
            E.require(bool(select.select([pfd],[],[],15)[0]),'Old export did not exit after SIGTERM; no new queue started.')
            E.require(not package_processes(root,(OLD_PACKAGE,),(OLD_OUT,)),'An old exporter is still active; new queue not started.')
            locks={n:lock_free(root/OLD_OUT/n) for n in LOCKS};E.require(all(locks.values()),'Old export locks were not released.')
            E.require(E.sha(root/OLD_OUT/'status.json')==old_status_sha and E.sha(root/OLD_OUT/'launch.json')==old_launch_sha,
                'Old metadata changed after freeze; new queue not started.')
            receipt=dict(state='completed',schema='final_export_handoff_v1',completed_at=E.now(),stopped_at=E.now(),
                old_package=OLD_PACKAGE,old_output=OLD_OUT,new_output=E.OUT,new_version=E.VERSION,
                old_package_manifest_sha256=frozen['installed']['manifest_sha256'],old_runtime_sha256=frozen['installed']['runtime_sha256'],
                old_status_sha256=old_status_sha,old_launch_sha256=old_launch_sha,old_pid=pid,
                old_pid_start_ticks=expected['start_ticks'],old_cmdline=expected['cmdline'],old_cwd=expected['cwd'],
                old_uid=expected['uid'],old_exit_verified=True,old_locks_released=locks,
                labels_were_fixed=frozen['installed']['labels_fixed'],old_archive_sha256_verified=False,
                verification_basis=frozen['installed']['verification_basis'],signals=['SIGSTOP','SIGTERM','SIGCONT'],
                other_processes_signalled=0,old_files_written=0,route_arrays_read=0,check_sha256=check_sha256)
            E.write(out/'HANDOFF_COMPLETE.json',receipt)
            E.write(out/'status.json',dict(state='handoff_complete',version=E.VERSION,updated_at=E.now(),
                reason='Old inactive exporter exited; v1.1 registration follows.',handoff_sha256=E.sha(out/'HANDOFF_COMPLETE.json')))
            print('[HANDOFF COMPLETE] Old inactive export PID '+str(pid)+' exited; old files preserved.')
        finally:
            if paused:
                try:signal.pidfd_send_signal(pfd,signal.SIGCONT)
                except ProcessLookupError:pass
            os.close(pfd)
    finally:os.close(fd)
    if start:
        subprocess.run([sys.executable,'-B',str(E.PACKAGE/'launch_export.py'),'--root',str(root)],check=True,cwd=root)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=E.PACKAGE.parent)
    p.add_argument('--pid',type=int,required=True);p.add_argument('--check-sha256',required=True)
    a=p.parse_args();handoff(a.root,a.pid,a.check_sha256)


if __name__=='__main__':main()
