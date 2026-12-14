#!/usr/bin/env python3
"""Frozen objective-directed local search from verified v3 warm-start walks.

One CPU thread; no GPU, learning, process signalling, or writes to dependencies.
Existing Test is a post-development diagnostic, never held-out confirmation.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
import zipfile

os.environ['CUDA_VISIBLE_DEVICES'] = ''
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
sys.dont_write_bytecode = True
PACKAGE = Path(__file__).resolve().parent
sys.path.insert(0,str(PACKAGE/'frozen_v3'))
sys.path.insert(0,str(PACKAGE/'frozen_v3/vendor'))
import numpy as np
import validation_base as B
import run_validation as V
from structured_search import improve_structured
from route_local_search import problem_from_native
from boundary_refinement import refine_boundary
import prior_cpu_gate as G

VERSION = 'jls_portfolio_cpu_v2_1_20261201'
OUT = 'exp_LOCAL_SEARCH_CPU_v2_1'
LEGACY_OUT = 'exp_JLS_PORTFOLIO_CPU_v2'
SEARCH_CLOCK = 'time.process_time'
SOURCE_OUT = 'exp_BASELINE_SWEEPS_STRUCTURED_v3'
SELECTOR_OUT = 'exp_SELECTORS_CPU_v2'
PHASE_BUDGETS = {'pilot':(1.,10.,60.,300.),'search-validation':(10.,60.),'search-test':(10.,60.)}


def own_hashes():
    return {p.relative_to(PACKAGE).as_posix():B.sha(p) for p in sorted(PACKAGE.rglob('*'))
            if p.is_file() and p.suffix in ('.py','.json','.csv','.sh','.md')
            and '__pycache__' not in p.parts and p.relative_to(PACKAGE).parts[0] not in ('tests','verification','prior_v1_verification')
            and p != PACKAGE/'PACKAGE_SHA256.json'}


def package_identity():
    hashes=own_hashes()
    B.require(hashes==B.read(PACKAGE/'PACKAGE_SHA256.json')['files'],'Local-search package changed after freeze.')
    V.package_identity()
    return hashes


def ensure_legacy_queue_idle(root):
    """Observe v2 locks without changing or stopping the previous experiment."""
    for name in ('.auto_queue.lock', '.run.lock'):
        probe = G.probe_existing_lock(Path(root)/LEGACY_OUT/name)
        B.require(probe['state'] in ('missing', 'released'),
                  'Previous JLS v2 lock is held or cannot be inspected: '+str(probe)+
                  '. No existing process was signalled; preserve its output.')


def cpu_inspector(root):
    gate=G.inspect_mask_cpu_work(root)
    if gate['state']!='ready':return gate
    folder=Path(root)/SELECTOR_OUT
    if not (folder/'status.json').is_file():
        return dict(state='waiting',reason='Waiting for selector_controls_cpu_v2 completion record.')
    status=G._read(folder/'status.json')
    if status.get('state') in ('stopped','failed'):
        return dict(state='failed',reason='Selector evaluation stopped; preserve and resolve its error.',error=status.get('error'))
    if status.get('state')!='completed':
        return dict(state='waiting',reason='Waiting for selector_controls_cpu_v2 to finish.',
                    selector_state=status.get('state'),selector_phase=status.get('phase'))
    lock=G.probe_existing_lock(folder/'.queue.lock')
    if lock['state']=='error':return dict(state='failed',reason='Cannot inspect selector queue lock.',lock=lock)
    if lock['state']!='released':return dict(state='waiting',reason='Waiting for selector queue lock release.',lock=lock)
    return dict(state='ready',reason='Controls, beta, sweeps and selectors completed; no active B CPU worker observed.',
                exclusive_cpu_reservation=False,
                note='Read-only check before a map; a B evaluator may start later. No exclusive CPU reservation.')


def safe_upload(out):
    try:make_upload(out)
    except Exception as exc:print('[UPLOAD SKIPPED]',type(exc).__name__,str(exc),flush=True)


def make_upload(out):
    """Best-effort snapshot of this new output only, never volatile training trees."""
    out=Path(out);temp=out/'NEXT_UPLOAD.writing.zip';final=out/'NEXT_UPLOAD.zip'
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for folder,dirs,files in os.walk(out,onerror=lambda _:None):
            dirs[:]=[d for d in dirs if d not in ('__pycache__','tensorboard','resume')]
            for name in sorted(files):
                p=Path(folder)/name
                if p.is_symlink() or name.startswith('.') or name.startswith('NEXT_UPLOAD') or '.writing' in name:
                    continue
                if p.suffix not in ('.csv','.json','.npz','.log','.md'):continue
                try:z.write(p,p.relative_to(out).as_posix())
                except OSError:continue
        for name in ('PROTOCOL.json','FROZEN_PROTOCOL.md','SOURCE_PROVENANCE.json','PACKAGE_SHA256.json'):
            z.write(PACKAGE/name,'package/'+name)
    os.replace(temp,final)


def source_plan(root,split):
    phase='sweep-test' if split=='test' else 'sweep-validation'
    folder=Path(root)/SOURCE_OUT/phase
    status=B.read(folder/'status.json');plan=B.read(folder/'plan.json')
    expected=1220 if split=='test' else 180
    B.require(status.get('state')=='completed' and status.get('maps')==expected,
              'Completed deterministic source phase is required: '+phase)
    B.require(plan['package_hashes']==V.package_identity(),'Source sweeps use a different v3 source freeze.')
    plan_id=B.digest(plan)
    B.require(status.get('plan_identity')==plan_id,'Source phase receipt identity differs.')
    return folder,plan_id


def source_routes(root,rec,a,ic):
    phase,plan_id=source_plan(root,rec['split'])
    folder=V.map_folder(phase,rec)
    rows=V.cached_map(rec,ic,phase,plan_id)
    B.require(rows is not None,'Missing verified deterministic warm starts: '+rec['map_id'])
    raw={r['method']:r for r in rows if r['stage']=='raw'}
    names=raw['Portfolio-J']['candidate_names']
    B.require(len(names)==18 and names[:2]==['BCD','WLG'] and len(set(names))==18,
              'Expected BCD, WLG and sixteen fixed sweeps.')
    source_sha=B.sha(folder/'complete.json')
    checked={};actions={};tick=time.perf_counter()
    with np.load(folder/'traces.npz',allow_pickle=False) as trace:
        B.require(B.array_hash(trace['priority_map'])==rec['sha256'],'Source trace priority map differs.')
        for name in names:
            seq=tuple(int(x) for x in trace[name+'__raw_actions'])
            row,first,_=V.native_result(a,ic,seq,rec['map_id'],raw[name].get('planner_error'))
            B.require(bool(row['is_success'])==bool(raw[name]['is_success']),'Warm-start completion differs: '+name)
            for key in ('fixed_cap_completion_score_sec','fixed_cap_weighted_first_visit_latency_sec','fixed_cap_objective_sec'):
                B.require(math.isclose(row[key],float(raw[name][key]),abs_tol=2e-6,rel_tol=1e-10),
                          'Warm-start native score differs: '+name+' '+key)
            B.require(np.allclose(first,trace[name+'__raw_first_visit_time_sec'],equal_nan=True,rtol=1e-10,atol=2e-6),
                      'Warm-start first-visit array differs: '+name)
            checked[name]=row;actions[name]=seq
    native_wall=time.perf_counter()-tick
    complete=[n for n in names if checked[n]['is_success']]
    chosen=min(complete or names,key=lambda n:(checked[n]['fixed_cap_objective_sec'],names.index(n)))
    return dict(names=names,rows=checked,actions=actions,complete=complete,chosen=chosen,
                source_receipt_sha256=source_sha,source_plan_id=plan_id,native_verification_wall_sec=native_wall,
                source_construction_wall_sec=sum(float(raw[n]['construction_wall_sec']) for n in names),
                source_native_replay_wall_sec=sum(float(raw[n]['native_raw_replay_wall_sec']) for n in names))


def evaluate_map(root,rec,a,ic,phase,plan_id,budgets):
    cached=V.cached_map(rec,ic,phase,plan_id)
    if cached is not None:return cached,True
    folder=V.map_folder(phase,rec);folder.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter();pool=source_routes(root,rec,a,ic)
    problem=problem_from_native(B.reset_core(a,ic,rec['map_id']))
    initial=pool['rows'][pool['chosen']]['fixed_cap_objective_sec']
    result=None
    search_wall_sec=search_call_cpu_sec=0.
    if pool['complete']:
        search_wall_started=time.perf_counter()
        search_cpu_started=time.process_time()
        result=improve_structured(problem,{n:pool['actions'][n] for n in pool['complete']},
                budgets=budgets,seed=B.stable_seed('structured_v2',rec['sha256'],20261129),
                clock=time.process_time)
        search_call_cpu_sec=time.process_time()-search_cpu_started
        search_wall_sec=time.perf_counter()-search_wall_started
    rows=[];traces={};audit={}
    candidates=[('Portfolio-J',pool['actions'][pool['chosen']],None,0.)]
    for index,seconds in enumerate(budgets):
        cp=None if result is None else result.checkpoints[index]
        seq=cp.best.actions if cp is not None and cp.available_at_cutoff else pool['actions'][pool['chosen']]
        candidates.append(('JLS-extra'+format(seconds,'g')+'s',seq,cp,seconds))
    for label,actions,cp,seconds in candidates:
        raw,first,raw_wall=V.native_result(a,ic,actions,rec['map_id'])
        available=bool(cp is not None and cp.available_at_cutoff and cp.best is not None)
        if available:
            B.require(raw['is_success'] and math.isclose(raw['mission_time_sec'],cp.best.T,abs_tol=2e-6,rel_tol=1e-10)
                      and math.isclose(raw['priority_weighted_first_visit_latency_sec'],cp.best.Lw,abs_tol=2e-6,rel_tol=1e-10),
                      'Search/native T or Lw differs.')
        if pool['complete']:B.require(raw['fixed_cap_objective_sec']<=initial+2e-6,'Lost complete portfolio incumbent.')
        refined=refine_boundary(problem,actions,complete=bool(raw['is_success']))
        rr,rf_first,rf_wall=V.native_result(a,ic,refined.actions,rec['map_id'])
        B.require(bool(rr['is_success'])==bool(raw['is_success']),'Refinement changed completion.')
        for key in ('fixed_cap_completion_score_sec','fixed_cap_weighted_first_visit_latency_sec'):
            B.require(rr[key]<=raw[key]+2e-6,'Refinement increased '+key)
        common=dict(V.metadata(rec,ic),method=label,warm_start_candidate=pool['chosen'],
                    warm_start_pool_names=pool['names'],initial_portfolio_J=initial,
                    extra_search_budget_sec=seconds,extra_search_budget_cpu_sec=seconds,
                    search_clock=SEARCH_CLOCK,search_checkpoint_available=available,
                    source_receipt_sha256=pool['source_receipt_sha256'],source_plan_id=pool['source_plan_id'],
                    source_construction_wall_sec=pool['source_construction_wall_sec'],
                    source_native_replay_wall_sec=pool['source_native_replay_wall_sec'],
                    current_pool_native_verification_wall_sec=pool['native_verification_wall_sec'],
                    native_raw_replay_wall_sec=raw_wall,native_refined_replay_wall_sec=rf_wall,
                    actual_full_search_profile_wall_sec=search_wall_sec,
                    actual_full_search_profile_cpu_sec=0. if result is None else result.search_elapsed_sec,
                    actual_full_search_call_cpu_sec=search_call_cpu_sec,
                    search_cpu_to_wall_ratio=search_call_cpu_sec/search_wall_sec if search_wall_sec else None,
                    preparation_cpu_sec=0. if result is None else result.preparation_elapsed_sec,
                    per_cutoff_search_wall_sec=None,per_cutoff_wall_time_measured=False,
                    planning_time_accounting='CPU search allowance and recorded wall-time components are separate; '
                        'full search-call wall time is shared across nested cutoffs, not a per-cutoff planning time; '
                        'no newly measured end-to-end planning time',
                    no_complete_seed=not bool(pool['complete']),existing_Test_post_development=rec['split']=='test')
        if cp is not None:
            common.update(checkpoint=dict({k:v for k,v in asdict(cp).items() if k!='best'},
                                          clock=SEARCH_CLOCK,elapsed_unit='process_cpu_seconds'),
                          observed_checkpoint_cpu_sec=cp.observed_elapsed_sec,
                          candidates_attempted=cp.candidates_attempted,completed_candidates=cp.completed_candidates,
                          accepted_changes=cp.accepted_changes,completed_passes=cp.completed_passes,
                          improvement_pct_from_portfolio=100*(initial-raw['fixed_cap_objective_sec'])/initial if initial else 0.)
        for stage,value,replay_wall in (('raw',raw,raw_wall),('refined',rr,rf_wall)):
            row=dict(value,**common,stage=stage,native_final_replay_wall_sec=replay_wall,
                     refinement_wall_sec=refined.elapsed_sec if stage=='refined' else 0.,
                     recorded_construction_refinement_wall_sec=pool['source_construction_wall_sec']+
                         (refined.elapsed_sec if stage=='refined' else 0.),
                     recorded_nonsearch_component_wall_sec=pool['source_construction_wall_sec']+
                         pool['source_native_replay_wall_sec']+pool['native_verification_wall_sec']+raw_wall+
                         (refined.elapsed_sec+rf_wall if stage=='refined' else 0.),
                     reconstruction_note='Recorded non-search wall components only; do not add CPU allowance to '
                         'wall-time components and report the sum as elapsed planning time. File loading/hash checks '
                         'and report I/O are not assigned to an individual cutoff.')
            rows.append(row)
        traces[label+'__raw_actions']=np.asarray(actions,np.int8)
        traces[label+'__refined_actions']=np.asarray(refined.actions,np.int8)
        traces[label+'__raw_first_visit_time_sec']=first
        traces[label+'__refined_first_visit_time_sec']=rf_first
        audit[label]=dict(refinement_status=refined.status,segments=refined.segments)
    B.write(folder/'rows.json',rows);B.write(folder/'refinement_audit.json',audit)
    search_record=dict(executed=result is not None,source_receipt_sha256=pool['source_receipt_sha256'],
                       warm_start_names=pool['names'],complete_warm_start_names=pool['complete'],
                       clock=SEARCH_CLOCK,engine_elapsed_unit='process_cpu_seconds',
                       actual_search_call_cpu_sec=search_call_cpu_sec,actual_search_call_wall_sec=search_wall_sec,
                       per_cutoff_wall_time_measured=False)
    if result is not None:
        search_record.update({k:v for k,v in asdict(result).items() if k not in ('best','checkpoints')})
        search_record['checkpoints']=[dict({k:v for k,v in asdict(cp).items() if k!='best'},
                                          clock=SEARCH_CLOCK,elapsed_unit='process_cpu_seconds')
                                      for cp in result.checkpoints]
    B.write(folder/'search.json',search_record)
    tmp=folder/'traces.writing.npz';np.savez_compressed(tmp,**traces);os.replace(tmp,folder/'traces.npz')
    files={name:B.sha(folder/name) for name in ('rows.json','refinement_audit.json','search.json','traces.npz')}
    B.write(folder/'complete.json',dict(state='completed',identity=dict(plan_id=plan_id,map_id=rec['map_id'],
                map_sha256=rec['sha256'],initial_pair_id=ic['pair_id']),files=files,n_rows=len(rows),
                finished_at=B.now(),benchmark_wall_sec=time.perf_counter()-started))
    return rows,False


def update_auto(out,phase,state,**kw):
    p=out/'auto_status.json'
    if not p.is_file():return
    value=B.read(p)
    if value.get('queue_pid')!=os.getpid():return
    # Merge observation fields first. The queue owns its phase and timestamp;
    # a copied phase status can itself contain updated_at/phase_state.
    value.update(kw)
    value.update(phase=phase,phase_state=state,updated_at=B.now())
    B.write(p,value)


def run(args):
    root=Path(args.suite_root).resolve();out=root/OUT
    B.require(root.is_dir() and not out.is_symlink(),'Invalid suite root/output.')
    ensure_legacy_queue_idle(root)
    hashes=package_identity()
    B.require(importlib.metadata.version('numpy')=='2.2.6','Use original dqn_env NumPy 2.2.6; no installation is performed.')
    manifest,validation=B.locate_manifest(root);val_refs=B.reference_rows()
    out.mkdir(exist_ok=True)
    with (out/'.run.lock').open('a+') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        frozen=dict(version=VERSION,package_hashes=hashes,suite_root=str(root),manifest_sha256=B.MANIFEST_SHA)
        if (out/'experiment.json').exists():B.require(B.read(out/'experiment.json')==frozen,'Output uses another protocol.')
        else:B.write(out/'experiment.json',frozen)
        for rec in validation:B.validate_map(rec,val_refs)
        B.write(out/'preflight.json',dict(state='passed',validation_maps=180,Test_arrays_loaded=0,
                                        checked_at=B.now(),package_hashes=hashes))
        print('[CHECK PASS] Local-search package and Validation180 identities; no Test array loaded.',flush=True)
        safe_upload(out)
        if args.phase=='check':return
        is_test=args.phase=='search-test'
        if is_test:
            completed=B.read(out/'search-validation/status.json')
            prior=B.read(out/'search-validation/plan.json')
            B.require(completed.get('state')=='completed' and completed.get('maps')==180 and
                      prior['package_hashes']==hashes,'Same-protocol Validation180 must finish before search Test.')
            refs=V.test_references();records=sorted([r for r in V.read_csv(manifest) if r['split']=='test'],key=lambda r:r['map_id'])
            B.require(len(records)==1220 and {r['map_id'] for r in records}==set(refs),'Test identity set differs.')
        else:refs=val_refs;records=B.select_pilot(validation) if args.phase=='pilot' else validation
        budgets=PHASE_BUDGETS[args.phase]
        phase=out/args.phase;phase.mkdir(exist_ok=True)
        plan=dict(version=VERSION,phase=args.phase,package_hashes=hashes,manifest_sha256=B.MANIFEST_SHA,
                  map_ids=[r['map_id'] for r in records],search_budgets_sec=list(budgets),
                  search_clock=SEARCH_CLOCK,search_budget_unit='process_cpu_seconds',
                  seeds='stable_hash(structured_v2,map_sha256,20261129)',Test_post_development=is_test,
                  cpu_threads=1,gpu_use=False,warm_start_source=SOURCE_OUT,independent_heldout=False)
        if (phase/'plan.json').exists():B.require(B.read(phase/'plan.json')==plan,'Phase plan changed.')
        else:B.write(phase/'plan.json',plan)
        plan_id=B.digest(plan);rows=[];done=0;last_upload=time.monotonic();last_gate=None
        def flush():
            if rows:
                V.csv_write(phase/'per_map.csv',rows);V.csv_write(phase/'group_summary.csv',V.summaries(rows))
        try:
            V.lower_cpu_priority()
            for index,rec in enumerate(records):
                a,ic=V.validate_test_map(rec,refs) if is_test else B.validate_map(rec,refs)
                cached=V.cached_map(rec,ic,phase,plan_id)
                if cached is None:
                    def observed(gate,waited):
                        nonlocal last_gate,last_upload
                        value=dict(state='waiting_cpu' if gate['state']=='waiting' else 'running',phase=args.phase,
                                   map_index=index+1,n_maps=len(records),completed_maps=done,cpu_reason=gate.get('reason'),
                                   wait_seconds=waited,updated_at=B.now())
                        B.write(phase/'status.json',value)
                        update_auto(out,args.phase,value['state'],**{k:v for k,v in value.items()
                                    if k not in ('state','phase','updated_at')})
                        signature=B.digest(gate)
                        if signature!=last_gate:print('[CPU '+gate['state'].upper()+']',gate.get('reason'),flush=True);last_gate=signature
                        if time.monotonic()-last_upload>=600:flush();safe_upload(out);last_upload=time.monotonic()
                    G.wait_until_ready(root,observed,poll_seconds=args.cpu_poll_seconds,inspector=cpu_inspector)
                    update_auto(out,args.phase,'evaluating',map_index=index+1,n_maps=len(records),completed_maps=done,map_id=rec['map_id'])
                    cached,_=evaluate_map(root,rec,a,ic,phase,plan_id,budgets)
                rows.extend(cached);done+=1
                B.write(phase/'status.json',dict(state='running',updated_at=B.now(),completed_maps=done,n_maps=len(records)))
                update_auto(out,args.phase,'map_completed',completed_maps=done,n_maps=len(records))
                focus=[r for r in cached if r['stage']=='raw']
                print('[MAP '+str(done)+'/'+str(len(records))+'] '+rec['map_id']+' '+
                      '; '.join(r['method']+' J='+format(r['fixed_cap_objective_sec'],'.3f') for r in focus),flush=True)
                flush()
                if done==1 or done%10==0 or time.monotonic()-last_upload>=600:
                    safe_upload(out);last_upload=time.monotonic()
            B.write(phase/'status.json',dict(state='completed',maps=len(records),rows=len(rows),
                                          plan_identity=plan_id,finished_at=B.now()))
            safe_upload(out);print('[DONE]',args.phase,flush=True)
        except BaseException as exc:
            B.write(phase/'status.json',dict(state='stopped',completed_maps=done,error_type=type(exc).__name__,error=str(exc),updated_at=B.now()))
            flush();safe_upload(out);raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite-root',default=str(PACKAGE.parent))
    parser.add_argument('--phase',choices=('check','pilot','search-validation','search-test'),default='check')
    parser.add_argument('--cpu-poll-seconds',type=float,default=30.)
    args=parser.parse_args();run(args)


if __name__=='__main__':
    try:main()
    except Exception as exc:
        print('[STOP]',type(exc).__name__,str(exc),flush=True);traceback.print_exc();sys.exit(1)
