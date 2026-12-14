"""CPU benchmark coordination. This module never imports a planner or opens maps."""
from __future__ import annotations
import contextlib, csv, fcntl, hashlib, json, os, sys
from datetime import datetime, timezone
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
OUT = 'exp_SELECTION_PLANNING_TIME_CPU_v1_2'
NEW_PACKAGE = 'newmaps_replication_cpu_v1_1_final'
NEW_OUT = 'exp_CONFIRMATION900_CPU_v1_1'
B_PACKAGE = 'abc_relaxed_b124_cpu_v1'
B_OUT = 'exp_SELECTION_RELAXED_B124_CPU_v1'
VERSION = 'abc_planning_time_cpu_v1_2_20261202'
SUPPLEMENT2_SHA256 = '20b595846c68f42c30c3b4ff6e1bd33f583ef8b2cb22fb34528dc16fa1c850e4'
SEEDS = (8, 42, 77)
CANDIDATES = (['BCD', 'WLG'] +
    ['Sweep-'+v+'-'+c+'-'+a for v in ('full','trimmed')
     for c in ('NW','NE','SW','SE') for a in ('rows','columns')] +
    ['strict_seed'+str(s) for s in SEEDS] +
    ['B'+str(b)+'_seed'+str(s) for b in (1,2,4,6) for s in SEEDS] + ['straight'])
# CPU idleness is distinct from scientific completeness. Each candidate still
# authenticates its own route receipts before any measurement. Cancelled L0/S0
# are deliberately absent; no dependency is started, modified or signalled.
CONTROLS_OUT = 'exp_MASKS_MATCHED_40M_seed8_42_77_gpu23_v1'
FINAL_EXPORT_V1_OUT = 'exp_ROUTE_EXPORT_FINAL_CPU_v1'
FINAL_EXPORT_V1_1_OUT = 'exp_ROUTE_EXPORT_CPU_v1_1'
PRIOR_TIMING_OUT = 'exp_ABC_PLANNING_TIME_CPU_v1'
PRIOR_TIMERS = (
    ('prior_timing_v1',PRIOR_TIMING_OUT),
    ('prior_timing_v1_1','exp_ABC_PLANNING_TIME_CPU_v1_1'),
)
STATUS_DEPENDENCIES = (
 ('beta','exp_BETA_CPU_40M_seed42_v1/status.json'),
 ('B','exp_B124_MATCHED_40M_seed8_77_gpu23_v1/status.json'),
 ('baseline','exp_BASELINE_SWEEPS_STRUCTURED_v3/auto_status.json'),
 ('selectors','exp_SELECTORS_CPU_v2/status.json'),
 ('JLS','exp_LOCAL_SEARCH_CPU_v2_1/auto_status.json'),
 ('new900',NEW_OUT+'/status.json'),
 ('ratio','exp_RATIO_CONTROLS_CPU_v1_1/status.json'),
 ('P0','exp_PUBLISHED_POLICY_CPU_v1/status.json'),
 ('table19','exp_REWARD_COMPONENTS_40M_seed8_77_gpu23_v1_1/status.json'),
 ('B_new900',B_OUT+'/status.json'),
 ('route_export','exp_ROUTE_EXPORT_CPU_v1_1/status.json'),
 ('final_route_export','exp_ROUTE_EXPORT_FINAL_CPU_v1/status.json'),
)
LOCK_NAMES = ('.run.lock', '.queue.lock', '.auto_queue.lock', '.launcher.lock',
              '.export.lock', '.launch.lock', '.auto_launch.lock', '.handoff.lock')
# Exact package directory names and entry points, rather than arbitrary command
# substrings, prevent a read-only Python -c query from looking like a worker.
PROCESS_PACKAGES = {
 'controls': ('controls_same_schedule_v1',),
 'beta': ('beta_cpu_eval_v1',),
 'B': ('b124_same_schedule_v1', 'b124_same_schedule_v2', 'b124_manager_compat_v2_1'),
 'baseline': ('baseline_validation_v3',),
 'selectors': ('selector_controls_cpu_v2',),
 'JLS': ('jls_portfolio_cpu_v2_1',),
 'new900': (NEW_PACKAGE,),
 'ratio': ('ratio_controls_cpu_v1_1',),
 'P0': ('kjrs13_published_cpu_v1',),
 'table19': ('table19_same_schedule_v1_1',),
 'B_new900': (B_PACKAGE,),
 'route_export': ('route_export_cpu_v1_1',),
 'final_route_export': ('route_export_final_cpu_v1',),
 'final_route_export_v1_1': ('route_export_final_cpu_v1_1',),
 'prior_timing_v1': ('abc_planning_time_cpu_v1',),
 'prior_timing_v1_1': ('abc_planning_time_cpu_v1_1',),
}
UNIQUE_SCRIPTS = {
 'controls': ('run_controls_gpu23.py',), 'beta': ('run_beta_cpu_eval.py',),
 'B': ('run_b124_gpu23.py',), 'table19': ('run_table19_gpu23.py',),
 'selectors': ('run_mask_only.py', 'launch_mask_only.py'),
 'JLS': ('run_local_search.py', 'launch_local_search.py'),
 'new900': ('run_replication.py', 'route_worker.py'),
 'ratio': ('run_ratio.py',), 'P0': ('run_published.py',),
}

def require(test, message):
    if not test: raise RuntimeError(message)

def now(): return datetime.now(timezone.utc).isoformat()

def read(path):
    p=Path(path); require(not p.is_symlink(),'Symlink refused: '+str(p))
    return json.loads(p.read_text(encoding='utf-8-sig'))

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''): h.update(block)
    return h.hexdigest()

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def write(path, value):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    require(not p.is_symlink(),'Output symlink refused.')
    t=p.with_name(p.name+'.writing.'+str(os.getpid()))
    t.write_text(json.dumps(value,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
    os.replace(t,p)

def status(out, **fields):
    payload=dict(fields);payload['updated_at']=now();write(Path(out)/'status.json',payload)

def rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def csv_write(path, values):
    values=list(values);p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    keys=list(dict.fromkeys(k for x in values for k in x)) or ['state']
    t=p.with_name(p.name+'.writing.'+str(os.getpid()))
    with t.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(values)
    os.replace(t,p)

def lock_free(path):
    p=Path(path)
    if not p.exists():return True
    require(not p.is_symlink(),'Lock symlink refused.')
    with p.open('rb') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return False
        fcntl.flock(f,fcntl.LOCK_UN)
    return True

def terminal_state(state):
    return isinstance(state,str) and (state in {
        'completed','stopped','failed','snapshot_exported','verification_failed',
        'supervisor_stopped','cancelled'
    } or state.startswith('completed_with_'))

def process_snapshot(proc_root=None):
    """Read process identity only; never signal and never inspect environments."""
    proc_root=Path('/proc') if proc_root is None else Path(proc_root)
    found=[];errors=[]
    for folder in proc_root.iterdir():
        if not folder.name.isdigit() or int(folder.name)==os.getpid():continue
        try:
            args=tuple(x for x in (folder/'cmdline').read_bytes().decode(errors='replace').split('\0') if x)
            if not args:continue  # zombies and kernel threads perform no CPU work
            stat=(folder/'stat').read_text()
            rest=stat[stat.rfind(')')+2:].split()
            ppid=int(rest[1]);ticks=int(rest[19])
            try:cwd=os.readlink(folder/'cwd')
            except FileNotFoundError:continue
            except PermissionError:cwd=None
            found.append(dict(pid=int(folder.name),args=args,cwd=cwd,ppid=ppid,start_ticks=ticks))
        except FileNotFoundError:continue  # process exited during the snapshot
        except (PermissionError,ValueError,OSError) as exc:
            # Other users can have private /proc entries. Our own inaccessible
            # process identity is a real inability to verify this queue's idle.
            try:owned=folder.stat().st_uid==os.geteuid()
            except OSError:owned=False
            if owned:errors.append(dict(pid=int(folder.name),error=type(exc).__name__))
    return found,errors

def _under(path,root):
    try:return Path(path).is_absolute() and Path(path).is_relative_to(root)
    except (TypeError,ValueError):return False

def dependency_processes(root,name,output,processes):
    root=Path(root).resolve();output=Path(output).resolve()
    packages=[root/p for p in PROCESS_PACKAGES[name]]
    scripts=UNIQUE_SCRIPTS.get(name,())
    matched=set()
    for rec in processes:
        args=rec['args'];cwd=rec.get('cwd')
        paths=[]
        for arg in args:
            if not arg or arg.startswith('-') or '\n' in arg:continue
            # Only path-like argv tokens, not arbitrary -c source substrings.
            if Path(arg).is_absolute():paths.append(Path(arg))
            elif cwd and (arg.endswith(('.py','.sh','.json')) or '/' in arg):paths.append(Path(cwd)/arg)
        package_scope=any(_under(p,pkg) for p in paths for pkg in packages)
        package_cwd=any(_under(cwd,pkg) for pkg in packages)
        output_scope=any(_under(p,output) for p in paths)
        root_scope=_under(cwd,root) or any(_under(p,root) for p in paths)
        script_scope=any(Path(arg).name in scripts for arg in args if '\n' not in arg)
        if package_scope or package_cwd or output_scope or (script_scope and root_scope):
            matched.add(rec['pid'])
    # Include multiprocessing descendants even when their argv is generic.
    while True:
        extra={rec['pid'] for rec in processes if rec.get('ppid') in matched}
        if extra.issubset(matched):break
        matched.update(extra)
    return sorted(matched)

def inspect_controls_idle(root,processes):
    """Actual controls schema: launcher queues + experiment report, no status.json."""
    folder=Path(root)/CONTROLS_OUT
    launcher=read(folder/'launcher_progress.json');report=read(folder/'experiment_status.json')
    require(isinstance(launcher,dict) and isinstance(report,dict),'Controls reports must be objects.')
    require(isinstance(launcher.get('active'),list) and isinstance(launcher.get('pending'),list),
            'Controls launcher active/pending lists are required.')
    jobs=report.get('jobs')
    require(isinstance(jobs,list),'Controls experiment_status jobs list is required.')
    names=[j.get('job_id') for j in jobs if isinstance(j,dict)]
    require(len(names)==6 and set(names)=={f'{m}_seed{s}' for m in ('none','boundary') for s in SEEDS},
            'Controls job membership differs from the six registered jobs.')
    # Failures remain in the upstream report. They are not evidence that a CPU
    # process is still alive and must not prevent independent timing candidates.
    queued=bool(launcher['active'] or launcher['pending'] or report.get('active') or report.get('pending'))
    probes={n:lock_free(folder/n) for n in LOCK_NAMES}
    pids=dependency_processes(root,'controls',folder,processes)
    return dict(name='controls',path=str(folder.relative_to(root)),
        state='queues_empty' if not queued else 'active_or_pending',
        ready=not queued and not pids and all(probes.values()),
        active=launcher['active'],pending=launcher['pending'],process_pids=pids,
        locks_released=probes,recorded_failures=len(launcher.get('failures',[])))

def prior_timing_guard(root,processes=None,process_errors=None):
    """A copied package must not silently register a second timing experiment."""
    root=Path(root).resolve()
    if processes is None:processes,process_errors=process_snapshot()
    details=[]
    for name,relative in PRIOR_TIMERS:
        folder=root/relative
        registered=[n for n in ('launch.json','status.json','COMPLETE.json') if (folder/n).exists()]
        probes={n:lock_free(folder/n) for n in LOCK_NAMES}
        pids=dependency_processes(root,name,folder,processes)
        details.append(dict(name=name,path=relative,
            ready=not registered and not pids and all(probes.values()),
            registration_files=registered,process_pids=pids,locks_released=probes))
    return dict(name='prior_timing_versions',ready=all(d['ready'] for d in details) and not process_errors,
        details=details,
        reason='v1.2 accepts empty or CHECK-only v1/v1.1 folders, but never duplicates a prior timing registration.')

def verified_export_handoff(root,processes):
    """Only a hash-bound explicit handoff can supersede stale v1 waiting state."""
    root=Path(root).resolve();old=root/FINAL_EXPORT_V1_OUT;new=root/FINAL_EXPORT_V1_1_OUT
    handoff=read(new/'HANDOFF_COMPLETE.json')
    def exact_path(value,expected):
        p=Path(value);p=p if p.is_absolute() else root/p
        return p.resolve()==expected.resolve()
    require(handoff.get('state')=='completed' and handoff.get('old_exit_verified') is True,
            'Exporter handoff is not verified complete.')
    require(exact_path(handoff['old_output'],old) and
            exact_path(handoff['old_package'],root/'route_export_final_cpu_v1') and
            exact_path(handoff['new_output'],new),'Exporter handoff paths differ.')
    require(handoff.get('new_version')=='route_export_final_cpu_v1_1_20261202','Exporter handoff version differs.')
    for path,key in ((old/'status.json','old_status_sha256'),(old/'launch.json','old_launch_sha256'),
                     (root/'route_export_final_cpu_v1/PACKAGE_SHA256.json','old_package_manifest_sha256')):
        require(sha(path)==handoff[key],'Exporter handoff source hash changed: '+key)
    launch=read(old/'launch.json')
    require(int(launch['pid'])==int(handoff['old_pid']),'Exporter handoff PID differs from launch.')
    old_cmd=handoff['old_cmdline']
    if isinstance(old_cmd,str):old_cmd=old_cmd.split('\0') if '\0' in old_cmd else old_cmd.split()
    require(isinstance(old_cmd,list) and any(exact_path(a,root/'route_export_final_cpu_v1/export_routes.py')
            for a in old_cmd if isinstance(a,str) and a.endswith('export_routes.py')),
            'Exporter handoff command is not the old exporter.')
    require(int(handoff['old_pid_start_ticks'])>0,'Exporter handoff process identity missing.')
    require(exact_path(handoff['old_cwd'],root),'Exporter handoff cwd is not this suite.')
    still_same=[p for p in processes if p['pid']==int(handoff['old_pid']) and
                p.get('start_ticks')==int(handoff['old_pid_start_ticks'])]
    require(not still_same,'Superseded exporter process is still alive.')
    require(all(handoff.get('old_locks_released',{}).get(n) is True for n in ('.queue.lock','.export.lock')),
            'Exporter handoff did not verify old locks.')
    require(all(lock_free(old/n) for n in LOCK_NAMES),'Superseded exporter lock is held.')
    require(not dependency_processes(root,'final_route_export',old,processes),'Old exporter process still present.')
    return dict(path=str((new/'HANDOFF_COMPLETE.json').relative_to(root)),
                sha256=sha(new/'HANDOFF_COMPLETE.json'),old_pid=int(handoff['old_pid']))

def completion_gate(root,processes=None,process_errors=None):
    root=Path(root).resolve();details=[]
    if processes is None:processes,process_errors=process_snapshot()
    process_errors=process_errors or []
    try:details.append(inspect_controls_idle(root,processes))
    except (OSError,ValueError,TypeError,KeyError,RuntimeError) as exc:
        details.append(dict(name='controls',path=CONTROLS_OUT,ready=False,error=str(exc)))
    try:details.append(prior_timing_guard(root,processes,process_errors))
    except (OSError,ValueError,TypeError,KeyError,RuntimeError) as exc:
        details.append(dict(name='prior_timing_versions',ready=False,error=str(exc)))
    dependencies=list(STATUS_DEPENDENCIES)
    if any((root/FINAL_EXPORT_V1_1_OUT/n).exists() for n in ('launch.json','status.json','HANDOFF_COMPLETE.json')):
        dependencies.append(('final_route_export_v1_1',FINAL_EXPORT_V1_1_OUT+'/status.json'))
        old=root/FINAL_EXPORT_V1_OUT
        # A first registration directly as exporter v1.1 is supported too.
        # Absence is accepted only with a registered replacement, no old launch
        # or state/receipt, no old process, and no old lock. Stale waiting v1
        # remains a real dependency and needs the explicit verified handoff.
        if not any((old/n).exists() for n in ('launch.json','status.json','FINAL_EXPORT_COMPLETE.json')):
            try:
                probes={n:lock_free(old/n) for n in LOCK_NAMES}
                pids=dependency_processes(root,'final_route_export',old,processes)
                if all(probes.values()) and not pids:
                    dependencies=[x for x in dependencies if x[0]!='final_route_export']
                    details.append(dict(name='final_route_export',path=FINAL_EXPORT_V1_OUT,
                        ready=True,state='not_registered',process_pids=pids,locks_released=probes))
            except (OSError,ValueError,RuntimeError):pass  # normal status check below remains closed
    for name,relative in dependencies:
        p=root/relative
        try:
            value=read(p);require(isinstance(value,dict),'Status is not an object.')
            done=terminal_state(value.get('state'))
            extra={}
            if name=='final_route_export' and not done and (root/FINAL_EXPORT_V1_1_OUT/'HANDOFF_COMPLETE.json').is_file():
                require(value.get('state') in ('waiting_dependencies','waiting_cpu'),
                        'Handoff can supersede only the old waiting exporter.')
                extra['superseded_by']=verified_export_handoff(root,processes);done=True
            probes={n:lock_free(p.parent/n) for n in LOCK_NAMES}
            pids=dependency_processes(root,name,p.parent,processes)
            details.append(dict(name=name,path=relative,ready=done and all(probes.values()) and not pids,
                state=value.get('state'),terminal=done,locks_released=probes,process_pids=pids,**extra))
        except (OSError,ValueError,TypeError,KeyError,RuntimeError) as exc:
            details.append(dict(name=name,path=relative,ready=False,error=str(exc)))
    if process_errors:details.append(dict(name='process_snapshot',ready=False,errors=process_errors))
    return dict(state='ready' if all(x['ready'] for x in details) else 'waiting',details=details,
        reason='Wait for other registered work to terminate and release processes/locks, including Table19; scientific receipts are checked per candidate.')

@contextlib.contextmanager
def shared_lock(root):
    folder=Path(root)/'exp_DEC01_CPU_COORDINATION_v1'
    require(not folder.is_symlink(),'Coordination directory symlink.')
    folder.mkdir(exist_ok=True);p=folder/'.cpu.lock'
    require(not p.is_symlink(),'Shared lock symlink.')
    with p.open('a+b') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:yield
        finally:fcntl.flock(f,fcntl.LOCK_UN)

def verify_package(root):
    root=Path(root);expected=read(PACKAGE/'PACKAGE_SHA256.json')['files']
    require(sha(PACKAGE/'provenance/PROTOCOL_ADDENDUM_4_SUPP2_KO.md')==SUPPLEMENT2_SHA256,
            'Frozen addendum 4 supplement 2 changed.')
    for rel,h in expected.items():
        p=PACKAGE/rel
        require(p.is_file() and not p.is_symlink() and sha(p)==h,'Benchmark package changed: '+rel)
    dependencies=read(PACKAGE/'DEPENDENCIES.json')
    for pkg, files in dependencies.items():
        for rel,h in files.items():
            p=root/pkg/rel
            require(p.is_file() and not p.is_symlink() and sha(p)==h,
                    'Missing/changed reviewed dependency: '+str(p))
    return digest(dict(package=expected,dependencies=dependencies))

def selected_records(root):
    """Metadata only. No performance values or numpy arrays are opened."""
    p=Path(root)/NEW_OUT/'evaluation_manifest900.csv'
    values=rows(p); require(len(values)==900,'New900 manifest must contain900 rows.')
    groups={}
    for rec in values:
        group=(rec['pattern'],rec['tier']);groups.setdefault(group,[]).append(rec)
    require(len(groups)==90 and all(len(x)==10 for x in groups.values()),'Manifest is not90 types x10 maps.')
    selected=[]
    for key, items in sorted(groups.items()):
        matches=[r for r in items if '_000_' in Path(r['map_id']).name]
        require(len(matches)==1,'Exactly one registered index000 map is required in '+str(key))
        selected.append(matches[0])
    return selected

def frozen_records(root,plan):
    require(sha(Path(root)/NEW_OUT/'evaluation_manifest900.csv')==plan['manifest_sha256'],
            'Timing manifest changed after CHECK.')
    selected=selected_records(root)
    projection=[{k:r[k] for k in ('map_id','map_sha256','initial_pair_id','pattern','tier')} for r in selected]
    require(projection==plan['maps'],'Timing map membership changed after CHECK.')
    return selected

def hardware():
    model='unknown'
    try:
        lines=Path('/proc/cpuinfo').read_text().splitlines()
        model=next(x.split(':',1)[1].strip() for x in lines if x.startswith('model name'))
    except (OSError,StopIteration):pass
    return dict(cpu_model=model,logical_cpu_count=os.cpu_count(),
        affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,
        python=sys.version,platform=sys.platform)

def environment():
    env=dict(os.environ);env['CUDA_VISIBLE_DEVICES']='';env['PYTHONDONTWRITEBYTECODE']='1'
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        env[k]='1'
    return env
