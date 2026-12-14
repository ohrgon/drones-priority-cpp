#!/usr/bin/env python3
"""Deterministic sweep audit and Validation-only structured-search development."""
from __future__ import annotations
import argparse
from collections import Counter
from dataclasses import asdict
import csv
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
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
sys.dont_write_bytecode = True
PACKAGE = Path(__file__).resolve().parent
sys.path.insert(0, str(PACKAGE/'vendor'))
import numpy as np
import validation_base as B
from route_local_search import problem_from_native
from bbox_sweep import sweep_candidates, full_sweep_time_bound
from boundary_refinement import refine_boundary
from structured_search import improve_structured
from cpu_wait import wait_until_ready, inspect_cpu_work
from evaluation_order import prioritize_test, test_order_group
from reference_comparison import refined_reference_fields

VERSION = 'baseline_sweeps_structured_v3_20261129'
OUT = 'exp_BASELINE_SWEEPS_STRUCTURED_v3'
BUDGETS = (1., 10., 60., 300.)
UNIFORM = {'checkerboard_sparse', 'uniform_lattice', 'uniform_random'}


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def csv_write(path, rows):
    path = Path(path)
    keys = sorted({k for row in rows for k in row})
    tmp = path.with_name(path.name+'.writing')
    with tmp.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for row in rows:
            row = B.safe(row)
            w.writerow({k:json.dumps(v, ensure_ascii=False, sort_keys=True) if isinstance(v, (dict,list,tuple)) else v
                        for k,v in row.items()})
    os.replace(tmp, path)


def queue_progress(out, phase, state, **details):
    """Add progress only to a queue owned by this same single process."""
    path=out/'auto_status.json'
    if not path.is_file():
        return
    status=B.read(path)
    if status.get('queue_pid') != os.getpid():
        return
    status.update(phase=phase,phase_state=state,updated_at=B.now(),**details)
    B.write(path,status)


def lower_cpu_priority():
    """Keep repeated phases at nice>=10 without adding 10 each time."""
    try:
        current=os.nice(0)
        if current<10:
            os.nice(10-current)
    except OSError:
        pass


def package_identity():
    B.verify_sources()
    return B.files_hashes()


def test_references():
    rows = read_csv(PACKAGE/'provenance/original_test1220_identity.csv')
    B.require(len(rows) == 1220 and len({r['map_id'] for r in rows}) == 1220, 'Test identity table differs.')
    B.require(Counter(r['source'] for r in rows) == {'synthetic':720, 'osm':500}, 'Test domains differ.')
    B.require(all(r['split'] == 'test' for r in rows), 'Test reference has another split.')
    return {r['map_id']:r for r in rows}


def comparison_references():
    rows = read_csv(PACKAGE/'provenance/main_comparison_per_map.csv')
    B.require(len(rows) == 9760, 'Expected eight original method/stage map sets.')
    result = {(r['stage'],r['method'],r['map_id']):r for r in rows}
    B.require(len(result) == len(rows), 'Duplicated original comparison row.')
    return result


def validate_test_map(rec, refs):
    B.require(rec['split'] == 'test' and rec['source'] in ('synthetic','osm'), 'Not a frozen Test row.')
    expected = refs[rec['map_id']]
    a = B.validate_priority_map(np.load(rec['path'], allow_pickle=False), 50, min_active=2)
    B.require(B.array_hash(a) == rec['sha256'] == expected['map_sha256'], 'Test array identity mismatch.')
    ic = B.initial_condition(a, rec['sha256'])
    B.require(ic['pair_id'] == expected['initial_pair_id'] and
              ic['start'] == [int(expected['start_r']),int(expected['start_c'])] and
              ic['heading'] == int(expected['start_heading']), 'Test MAIN initial condition mismatch.')
    B.require(int(np.count_nonzero(a)) == int(expected['active_cells']) and
              math.ceil(5*np.count_nonzero(a)) == int(expected['max_steps']), 'Test H/N mismatch.')
    return a, ic


def metadata(rec, ic):
    return dict(map_id=rec['map_id'], map_sha256=rec['sha256'], source=rec['source'], split=rec['split'],
                pattern=rec['pattern'], tier=rec['tier'], initial_pair_id=ic['pair_id'],
                start_r=ic['start'][0], start_c=ic['start'][1], start_heading=ic['heading'],
                initial_seed=B.INITIAL_SEED, evaluation_seed=B.EVAL_SEED, beta=.5,
                constraint='physical_bbox_only', optimizer_updates=0)


def native_result(a, ic, actions, map_id, error=None):
    tick = time.perf_counter()
    core = B.replay(a, ic, actions, map_id=map_id)
    row = B.scored_prefix(core, error)
    B.require(int(row['invalid_action_count']) == 0, 'Physical candidate contains invalid actions.')
    return row, core.first_visit_time.copy(), time.perf_counter()-tick


def selected_name(names, records):
    """Completion first, fixed J or Jdagger, then declared enumeration order."""
    complete = [n for n in names if records[n]['raw']['is_success']]
    pool = complete or list(names)
    return min(pool, key=lambda n:(records[n]['raw']['fixed_cap_objective_sec'], names.index(n)))


def map_folder(output, rec):
    key = hashlib.sha256(rec['map_id'].encode()).hexdigest()[:24]
    return output/'maps'/key


def cached_map(rec, ic, output, plan_id):
    folder = map_folder(output, rec)
    receipt = folder/'complete.json'
    identity = dict(plan_id=plan_id, map_id=rec['map_id'], map_sha256=rec['sha256'], initial_pair_id=ic['pair_id'])
    if receipt.is_file():
        old = B.read(receipt)
        B.require(old['identity'] == identity, 'Cached map identity changed.')
        for name, value in old['files'].items():
            B.require(B.sha(folder/name) == value, 'Cached map artifact changed: '+name)
        return B.read(folder/'rows.json')
    return None


def evaluate_map(rec, a, ic, output, plan_id, *, search=False, seed_budget_sec=900.,
                 budgets=BUDGETS, reference=None):
    B.require(not search or rec['split']=='validation', 'Structured search may not run on Test maps.')
    cached = cached_map(rec, ic, output, plan_id)
    if cached is not None:
        return cached, True
    folder = map_folder(output, rec)
    folder.mkdir(parents=True, exist_ok=True)
    receipt = folder/'complete.json'
    identity = dict(plan_id=plan_id, map_id=rec['map_id'], map_sha256=rec['sha256'], initial_pair_id=ic['pair_id'])
    started = time.perf_counter()
    problem = problem_from_native(B.reset_core(a, ic, rec['map_id']))
    meta = metadata(rec, ic)
    records, trace, audits = {}, {'priority_map':a}, {}
    family_order = []

    def add_route(name, actions, construction, *, error=None, extra=None, expected=None):
        actions = tuple(map(int, actions))
        raw, first, replay_wall = native_result(a, ic, actions, rec['map_id'], error)
        if expected is not None:
            B.require(bool(raw['is_success']) == expected.complete, 'Sweep/native success differs.')
            for key, target in (('prefix_elapsed_time_sec',expected.T_prefix),
                                ('fixed_cap_completion_score_sec',expected.T_dagger),
                                ('fixed_cap_weighted_first_visit_latency_sec',expected.L_tilde)):
                B.require(math.isclose(raw[key], target, rel_tol=1e-10, abs_tol=2e-6), 'Sweep/native '+key+' differs.')
        refined = refine_boundary(problem, actions, complete=bool(raw['is_success']))
        ref, ref_first, ref_replay_wall = native_result(a, ic, refined.actions, rec['map_id'], error)
        B.require(bool(ref['is_success']) == bool(raw['is_success']), 'Refinement changed completion.')
        for field in ('fixed_cap_completion_score_sec','fixed_cap_weighted_first_visit_latency_sec'):
            B.require(ref[field] <= raw[field]+2e-6, 'Refinement score increased.')
        common = dict(meta, method=name, selected_candidate=name, selection_rule='single_fixed_candidate',
                      construction_wall_sec=float(construction), native_raw_replay_wall_sec=replay_wall,
                      candidate_pool_native_check_wall_sec=replay_wall, **(extra or {}))
        rr = dict(raw, **common, stage='raw', refinement_wall_sec=0.,
                  total_planning_and_verification_wall_sec=construction+replay_wall)
        rf = dict(ref, **common, stage='refined', refinement_wall_sec=refined.elapsed_sec,
                  native_refined_replay_wall_sec=ref_replay_wall, refinement_status=refined.status,
                  total_planning_and_verification_wall_sec=construction+replay_wall+refined.elapsed_sec+ref_replay_wall,
                  refinement_rule='fixed_first_visit_and_heading_nonexpanding_steps_boundary')
        records[name] = dict(raw=rr, refined=rf, actions=actions, refined_actions=refined.actions)
        trace[name+'__raw_actions'] = np.asarray(actions,np.int8)
        trace[name+'__refined_actions'] = np.asarray(refined.actions,np.int8)
        trace[name+'__raw_first_visit_time_sec'] = first
        trace[name+'__refined_first_visit_time_sec'] = ref_first
        audits[name] = dict(status=refined.status, segments=refined.segments)

    for name, method in (('BCD','bcd'),('WLG','weighted_latency_greedy')):
        result = B.classical_route(a,ic,method,map_id=rec['map_id'],seed_budget_sec=seed_budget_sec)
        add_route(name,result['actions'],result['planning_wall_sec'],error=result['row']['planner_error'],
                  extra=dict(seed_generation_wall_budget_sec=seed_budget_sec,
                             seed_generation_wall_budget_kind='soft_between_action_calls',
                             seed_generation_wall_budget_overrun_sec=result['seed_generation_wall_budget_overrun_sec']))
        family_order.append(name)
        if reference is not None and records[name]['raw']['is_success']:
            old = reference[('raw',name,rec['map_id'])]
            B.require(old['map_sha256']==rec['sha256'] and old['initial_pair_id']==ic['pair_id'], 'Classical reference identity mismatch.')
            for new_key,old_key in (('fixed_cap_completion_score_sec','T_dagger_sec'),
                                    ('fixed_cap_weighted_first_visit_latency_sec','L_tilde_sec')):
                B.require(math.isclose(records[name]['raw'][new_key],float(old[old_key]),abs_tol=2e-6,rel_tol=1e-9),
                          'BCD/WLG Raw reproduction mismatch: '+name+' '+new_key)

    sweeps = sweep_candidates(problem)
    for candidate in sweeps:
        add_route(candidate.name,candidate.actions,candidate.construction_wall_sec,expected=candidate,
                  extra=dict(sweep_variant=candidate.variant,sweep_corner=candidate.corner,sweep_axis=candidate.axis,
                             fixed_candidate_index=candidate.index, candidate_termination=candidate.termination))
        family_order.append(candidate.name)
    bound = full_sweep_time_bound(problem)
    full = [x.name for x in sweeps if x.variant=='full']
    trimmed = [x.name for x in sweeps if x.variant=='trimmed']
    selections = [
        ('Sweep-BoundWitness',[bound['witness_name']],bound['witness_name']),
        ('Sweep-Full-J',full,selected_name(full,records)),
        ('Sweep-Trim-J',trimmed,selected_name(trimmed,records)),
        ('Sweep-All-J',full+trimmed,selected_name(full+trimmed,records)),
        ('Portfolio-J',family_order,selected_name(family_order,records)),
    ]
    for label,names,chosen in selections:
        constructed = sum(records[n]['raw']['construction_wall_sec'] for n in names)
        checked = sum(records[n]['raw']['native_raw_replay_wall_sec'] for n in names)
        source = records[chosen]
        copied = dict(actions=source['actions'],refined_actions=source['refined_actions'])
        for stage in ('raw','refined'):
            row = dict(source[stage],method=label,selected_candidate=chosen,candidate_names=names,
                       selection_rule='geometry_nearest_corner_minimum_strip_count' if label=='Sweep-BoundWitness'
                                      else 'complete_first_then_Raw_J_then_declared_order',
                       selection_stage='raw_fixed_before_refinement',construction_wall_sec=constructed,
                       candidate_pool_native_check_wall_sec=checked,
                       total_planning_and_verification_wall_sec=constructed+checked+
                       (source['refined']['refinement_wall_sec']+source['refined']['native_refined_replay_wall_sec'] if stage=='refined' else 0.))
            copied[stage] = row
        records[label] = copied
    B.write(folder/'geometric_bound.json',bound)
    witness = records['Sweep-BoundWitness']['raw']
    if bound['full_rectangle_within_H']:
        B.require(witness['is_success'] and witness['mission_time_sec'] <= bound['T_upper_sec']+2e-6,
                  'Feasible full-sweep bound violated in native replay.')

    if search:
        complete = {n:records[n]['actions'] for n in family_order if records[n]['raw']['is_success']}
        selected = records['Portfolio-J']['raw']['selected_candidate']
        initial = records[selected]['raw']['fixed_cap_objective_sec']
        constructed = sum(records[n]['raw']['construction_wall_sec'] for n in family_order)
        checked = sum(records[n]['raw']['native_raw_replay_wall_sec'] for n in family_order)
        checkpoints = []
        result = None
        if complete:
            result = improve_structured(problem,complete,budgets=budgets,
                                        seed=B.stable_seed('structured_v2',rec['sha256'],20261129))
            checkpoints = list(result.checkpoints)
        for i,seconds in enumerate(budgets):
            cp = checkpoints[i] if result is not None else None
            available = bool(cp is not None and cp.available_at_cutoff and cp.best is not None)
            actions = cp.best.actions if available else records[selected]['actions']
            name = 'Structured-extra'+format(seconds,'g')+'s'
            counts = {} if cp is None else {k:v for k,v in asdict(cp).items() if k!='best'}
            extra = dict(extra_search_budget_sec=seconds,search_checkpoint_available=available,
                         seed_pool_names=family_order,best_input_name=selected if result is None else result.best_input_name,
                         initial_pool_J=initial,search_preparation_elapsed_sec=0. if result is None else result.preparation_elapsed_sec,
                         actual_full_profile_call_sec=0. if result is None else result.search_elapsed_sec,
                         checkpoint=counts,
                         search_termination='no_complete_initial_route' if result is None else result.termination,
                         profile_is_one_nested_run=True)
            add_route(name,actions,constructed,extra=extra,
                      error='no_complete_warm_start' if result is None else None)
            if available:
                actual = records[name]['raw']
                B.require(actual['is_success'] and
                          math.isclose(actual['mission_time_sec'],cp.best.T,abs_tol=2e-6,rel_tol=1e-10) and
                          math.isclose(actual['priority_weighted_first_visit_latency_sec'],cp.best.Lw,abs_tol=2e-6,rel_tol=1e-10),
                          'Structured checkpoint/native T or Lw mismatch.')
            for stage in ('raw','refined'):
                row = records[name][stage]
                row['candidate_pool_native_check_wall_sec'] = checked
                row['modeled_checkpoint_planning_budget_sec'] = constructed+seconds
                row['profile_wall_accounting_note'] = '1/10/60/300 are checkpoints of one call; do not sum per-row times.'
                row['checkpoint_budget_plus_construction_and_verification_sec'] = (
                    row['total_planning_and_verification_wall_sec'] + checked + (seconds if result else 0.))
                # The profile runs once to its final deadline. A nominal cutoff
                # plus overhead is not an independently observed wall time.
                row['total_planning_and_verification_wall_sec'] = None
                if cp is not None:
                    row.update(candidates_attempted=cp.candidates_attempted,
                               completed_candidates=cp.completed_candidates,
                               accepted_changes=cp.accepted_changes,
                               infeasible_candidates=cp.infeasible_candidates,
                               interrupted_candidates=cp.interrupted_candidates,
                               observed_checkpoint_elapsed_sec=cp.observed_elapsed_sec,
                               improvement_pct_from_initial_pool=cp.improvement_pct if available else 0.)
                if complete:
                    B.require(row['fixed_cap_objective_sec'] <= initial+2e-6,'Search lost its best initial route.')
        if result is not None:
            B.write(folder/'structured_search.json',dict(
                version=result.version,input_scores=result.input_scores,best_input_name=result.best_input_name,
                actual_full_profile_call_sec=result.search_elapsed_sec,preparation_elapsed_sec=result.preparation_elapsed_sec,
                candidates_attempted=result.candidates_attempted,completed_candidates=result.completed_candidates,
                accepted_changes=result.accepted_changes,infeasible_candidates=result.infeasible_candidates,
                interrupted_candidates=result.interrupted_candidates,completed_passes=result.completed_passes,
                perturbations_attempted=result.perturbations_attempted,termination=result.termination,
                per_kind=result.per_kind,checkpoints=[{k:v for k,v in asdict(cp).items() if k!='best'} for cp in checkpoints]))
    rows = [entry[stage] for entry in records.values() for stage in ('raw','refined')]
    if reference is not None:
        for row in rows:
            if row['stage'] == 'refined' and row['method'] in ('BCD', 'WLG'):
                row.update(refined_reference_fields(row, reference[('refined', row['method'], rec['map_id'])]))
    B.write(folder/'rows.json',rows)
    B.write(folder/'refinement_audit.json',audits)
    tmp = folder/'traces.writing.npz'
    np.savez_compressed(tmp,**trace)
    os.replace(tmp,folder/'traces.npz')
    files = {p.name:B.sha(p) for p in folder.iterdir() if p.is_file() and p.name in
             ('rows.json','traces.npz','refinement_audit.json','geometric_bound.json','structured_search.json')}
    B.write(receipt,dict(state='completed',identity=identity,files=files,finished_at=B.now(),
                         n_rows=len(rows),benchmark_wall_sec=time.perf_counter()-started))
    return rows,False


def mean(values):
    values = list(values)
    return math.fsum(values)/len(values) if values else None


def summaries(rows):
    result=[]
    keys=sorted({(r['stage'],r['source'],r['method']) for r in rows})
    for stage,source,method in keys:
        chosen=[r for r in rows if (r['stage'],r['source'],r['method'])==(stage,source,method)]
        groups=[('all_maps',chosen)]
        if source=='synthetic':
            groups += [('uniform_alternating_'+tier,[r for r in chosen if r['pattern'] in UNIFORM and r['tier']==tier])
                       for tier in sorted({r['tier'] for r in chosen})]
            groups += [('all_tier_5',[r for r in chosen if r['tier']=='tier_5'])]
            groups += [(pattern+'__'+tier,[r for r in chosen if (r['pattern'],r['tier'])==(pattern,tier)])
                       for pattern,tier in sorted({(r['pattern'],r['tier']) for r in chosen})]
        for group,rr in groups:
            if not rr:continue
            successes=[r for r in rr if r['is_success']]
            result.append(dict(stage=stage,source=source,method=method,group=group,n_maps=len(rr),
                success_count=len(successes),success_pct=100*len(successes)/len(rr),
                mean_Tdagger_sec=mean(r['fixed_cap_completion_score_sec'] for r in rr),
                mean_Ltilde_sec=mean(r['fixed_cap_weighted_first_visit_latency_sec'] for r in rr),
                mean_Jdagger_sec=mean(r['fixed_cap_objective_sec'] for r in rr),
                own_success_T_sec=mean(r['mission_time_sec'] for r in successes),
                own_success_Lw_sec=mean(r['priority_weighted_first_visit_latency_sec'] for r in successes),
                own_success_scope='conditional_on_this_method_success_not_a_shared_comparison_set'))
    return result


def compare_original(rows, reference):
    """Stage-matched full-map and precisely labeled shared-success comparisons."""
    output=[]
    new_methods=['Sweep-BoundWitness','Sweep-Full-J','Sweep-Trim-J','Sweep-All-J','Portfolio-J']
    for stage in ('raw','refined'):
        for source in ('synthetic','osm'):
            original_ids={mid for (st,method,mid),r in reference.items() if st==stage and method=='strict' and r['source']==source}
            common={mid for mid in original_ids if all(float(reference[(stage,m,mid)]['success_pp'])==100.
                                                       for m in ('strict','relaxed','BCD','WLG'))}
            for method in new_methods:
                rr=[r for r in rows if (r['stage'],r['source'],r['method'])==(stage,source,method)]
                for r in rr:
                    old=reference[(stage,'strict',r['map_id'])]
                    B.require(old['map_sha256']==r['map_sha256'] and old['initial_pair_id']==r['initial_pair_id'],
                              'Original/new comparison uses different map or initial condition.')
                groups=[('all_maps',rr),('common_success_original_and_candidate',[r for r in rr if r['map_id'] in common and r['is_success']])]
                if source=='synthetic':
                    groups += [('uniform_alternating_'+tier,[r for r in rr if r['pattern'] in UNIFORM and r['tier']==tier])
                               for tier in ('tier_1','tier_2','tier_3','tier_4','tier_5')]
                for group,chosen in groups:
                    if not chosen:continue
                    if group == 'all_maps':
                        expected_ids = original_ids
                    elif group == 'common_success_original_and_candidate':
                        expected_ids = common
                    else:
                        tier = group.removeprefix('uniform_alternating_')
                        expected_ids = {mid for mid in original_ids
                                        if reference[(stage,'strict',mid)]['pattern'] in UNIFORM
                                        and reference[(stage,'strict',mid)]['tier'] == tier}
                    evaluated_ids = {r['map_id'] for r in rr}
                    for old_method in ('strict','relaxed','BCD','WLG'):
                        oo=[reference[(stage,old_method,r['map_id'])] for r in chosen]
                        out=dict(stage=stage,source=source,group=group,new_method=method,original_method=old_method,
                            n_maps=len(chosen),original_full_domain_n=len(original_ids),original_common_success_n=len(common),
                            new_domain_evaluation_complete=len(rr)==len(original_ids),
                            expected_group_n=len(expected_ids),
                            new_group_evaluation_complete=expected_ids.issubset(evaluated_ids),
                            new_success_pct=100*mean(float(r['is_success']) for r in chosen),
                            original_success_pct=mean(float(r['success_pp']) for r in oo),
                            original_model_count=int(oo[0]['n_models']),
                            interpretation='existing_Test_post_development_diagnostic_not_heldout_confirmation')
                        for newkey,oldkey,label in [('fixed_cap_completion_score_sec','T_dagger_sec','Tdagger'),
                                                    ('fixed_cap_weighted_first_visit_latency_sec','L_tilde_sec','Ltilde'),
                                                    ('fixed_cap_objective_sec','J_dagger_sec','Jdagger')]:
                            av=mean(r[newkey] for r in chosen);bv=mean(float(r[oldkey]) for r in oo)
                            out['new_'+label]=av;out['original_'+label]=bv;out['delta_'+label]=av-bv
                            out['new_lower_map_count_'+label]=sum(r[newkey]<float(o[oldkey])-2e-6 for r,o in zip(chosen,oo))
                        output.append(out)
    return output


def make_upload(out):
    target=out/'NEXT_UPLOAD.zip';temp=out/'NEXT_UPLOAD.writing.zip'
    try:
        with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
            for base,dirs,files in os.walk(out,topdown=True,onerror=lambda exc:None):
                dirs[:]=sorted(d for d in dirs if d not in ('__pycache__','resume','tensorboard'))
                for name in sorted(files):
                    p=Path(base)/name
                    if p.suffix not in ('.json','.csv','.log') or '.writing' in name:continue
                    if 'maps' in p.relative_to(out).parts and name not in ('complete.json','geometric_bound.json','structured_search.json'):
                        continue
                    try:
                        if not p.is_symlink():z.write(p,p.relative_to(out).as_posix())
                    except OSError:continue
            for name in ('README_KO.md','PACKAGE_SHA256.json','PROTOCOL.json'):
                z.write(PACKAGE/name,'package_reference/'+name)
            z.writestr('UPLOAD_SCOPE.json',json.dumps(dict(
                full_action_and_first_visit_arrays='server maps/*/traces.npz',
                full_per_segment_refinement_audit='server maps/*/refinement_audit.json',
                map_rows='consolidated phase/per_map.csv; individual rows.json retained on server',
                scope='summary_and_identity_receipts; full trajectory files are not duplicated'),indent=2))
        os.replace(temp,target)
    except Exception as exc:
        print('[UPLOAD SKIPPED]',type(exc).__name__,str(exc),flush=True)


def run(args):
    root=Path(args.suite_root).resolve();out=root/OUT
    B.require(root.is_dir() and not out.is_symlink(),'Invalid suite/output.')
    hashes=package_identity()
    B.require(importlib.metadata.version('numpy')=='2.2.6','Use original dqn_env NumPy 2.2.6; no install/change performed.')
    manifest,validation=B.locate_manifest(root);val_refs=B.reference_rows()
    B.require(set(val_refs)=={r['map_id'] for r in validation},'Validation IDs differ.')
    out.mkdir(exist_ok=True)
    with (out/'.run.lock').open('a+') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        frozen=dict(version=VERSION,suite_root=str(root),manifest_sha256=B.MANIFEST_SHA,package_hashes=hashes)
        path=out/'experiment.json'
        if path.exists():B.require(B.read(path)==frozen,'Output belongs to another frozen package.')
        else:B.write(path,frozen)
        checked=[]
        for rec in validation:
            _,ic=B.validate_map(rec,val_refs)
            checked.append(dict(map_id=rec['map_id'],map_sha256=rec['sha256'],initial_pair_id=ic['pair_id']))
        B.write(out/'preflight.json',dict(state='passed',time_utc=B.now(),maps=180,identities=checked,
            package_hashes=hashes,Test_arrays_loaded=0,Train_arrays_loaded=0,original_main_conditions_reproduced=180))
        print('[CHECK PASS] Validation180 hashes and original MAIN initial conditions; no Test arrays in preflight.',flush=True)
        make_upload(out)
        if args.phase=='check':return
        is_test=args.phase=='sweep-test'
        if is_test:
            validation_receipt=out/'sweep-validation'/'status.json'
            B.require(validation_receipt.is_file() and B.read(validation_receipt).get('state')=='completed' and
                      B.read(validation_receipt).get('maps')==180,
                      'Complete deterministic sweep-validation180 before fixed sweep-test1220; no Test loaded.')
            B.require(B.read(out/'sweep-validation'/'plan.json')['package_hashes']==hashes,'Validation source freeze differs.')
            refs=test_references();reference=comparison_references()
            records=prioritize_test([r for r in read_csv(manifest) if r['split']=='test'])
            B.require(len(records)==1220 and set(refs)=={r['map_id'] for r in records},'Test manifest differs.')
        else:
            records=B.select_pilot(validation) if args.phase=='pilot' else validation
            refs=val_refs;reference=None
        search=args.phase in ('pilot','search-validation')
        phase=out/args.phase;phase.mkdir(exist_ok=True)
        plan=dict(version=VERSION,phase=args.phase,map_ids=[r['map_id'] for r in records],package_hashes=hashes,
            manifest_sha256=B.MANIFEST_SHA,seed_budget_sec=args.seed_budget_sec,search_budgets=list(BUDGETS) if search else [],
            candidate_family='8_full_bbox_plus_8_trimmed_plus_BCD_WLG',selection='completion_then_raw_J_then_fixed_order',
            stages=['raw','refined'],search_uses_validation_only=True,Test_existing_post_development=is_test,
            cpu_workers=1,numpy_threads=1,protocol_sha256=B.sha(PACKAGE/'PROTOCOL.json'),
            test_order_policy='Uniform_Tier5_then_Uniform_Tier4_then_other_Tier5_then_remaining_map_id' if is_test else None,
            exclusive_cpu_reservation=False)
        pp=phase/'plan.json'
        if pp.exists():B.require(B.read(pp)==plan,'Phase protocol changed; do not overwrite prior results.')
        else:B.write(pp,plan)
        plan_id=B.digest(plan);rows=[];completed_maps=0
        last_report=time.monotonic();last_upload=last_report
        last_cpu_signature=None;last_cpu_log=-math.inf
        wait_cpu=bool(getattr(args,'wait_cpu',False))
        poll_seconds=float(getattr(args,'cpu_poll_seconds',30.))
        def flush_reports():
            if not rows:return
            csv_write(phase/'per_map.csv',rows)
            csv_write(phase/'group_summary.csv',summaries(rows))
            if reference is not None:csv_write(phase/'table12_table15_comparisons.csv',compare_original(rows,reference))
        def observe_cpu(gate, elapsed):
            nonlocal last_cpu_signature,last_cpu_log,last_upload
            observed=B.now();current=time.monotonic()
            B.write(out/'cpu_gate_latest.json',dict(checked_at=observed,gate=gate,
                exclusive_reservation=False,note='Read-only check before each new map; an independent B worker may start later.'))
            signature=B.digest(gate)
            if gate['state']=='waiting':
                B.write(phase/'status.json',dict(state='waiting_cpu',updated_at=observed,
                    map_index=i+1,n_maps=len(records),map_id=rec['map_id'],completed_maps=completed_maps,
                    wait_seconds=elapsed,cpu_gate=gate,auto_wait_enabled=wait_cpu))
            queue_progress(out,args.phase,'waiting_cpu' if gate['state']=='waiting' else 'cpu_'+gate['state'],
                map_index=i+1,n_maps=len(records),map_id=rec['map_id'],completed_maps=completed_maps,
                cpu_reason=gate.get('reason'),cpu_warning_details=gate.get('checks'),wait_seconds=elapsed)
            if signature!=last_cpu_signature or current-last_cpu_log>=600:
                label='[WAIT CPU]' if gate['state']=='waiting' else '[CPU '+gate['state'].upper()+']'
                print(label,json.dumps(B.safe(gate),ensure_ascii=False,sort_keys=True),flush=True)
                last_cpu_log=current
            if (gate['state']=='waiting' and last_cpu_signature is None) or current-last_upload>=600:
                flush_reports();make_upload(out);last_upload=current
            last_cpu_signature=signature
        try:
            lower_cpu_priority()
            for i,rec in enumerate(records):
                a,ic=validate_test_map(rec,refs) if is_test else B.validate_map(rec,refs)
                new=cached_map(rec,ic,phase,plan_id)
                cached=new is not None
                if not cached:
                    wait_until_ready(root,observe_cpu,wait=wait_cpu,poll_seconds=poll_seconds)
                    B.write(phase/'status.json',dict(state='running',updated_at=B.now(),map_index=i+1,
                        n_maps=len(records),map_id=rec['map_id'],completed_maps=completed_maps))
                    queue_progress(out,args.phase,'evaluating',map_index=i+1,n_maps=len(records),
                        map_id=rec['map_id'],completed_maps=completed_maps)
                    new,cached=evaluate_map(rec,a,ic,phase,plan_id,search=search,seed_budget_sec=args.seed_budget_sec,reference=reference)
                rows.extend(new);completed_maps+=1
                queue_progress(out,args.phase,'map_completed',map_index=i+1,n_maps=len(records),
                    map_id=rec['map_id'],completed_maps=completed_maps,last_map_cached=cached)
                current=time.monotonic()
                milestone=is_test and (i==len(records)-1 or test_order_group(rec)!=test_order_group(records[i+1]))
                if is_test:
                    all_counts=Counter(test_order_group(r) for r in records)
                    done_counts=Counter(test_order_group(r) for r in records[:i+1])
                    B.write(phase/'priority_progress.json',dict(updated_at=B.now(),completed_maps=completed_maps,
                        full_test_complete=completed_maps==len(records),groups={g:dict(expected=n,
                        evaluated=done_counts[g],complete=done_counts[g]==n) for g,n in all_counts.items()}))
                if i==0 or (i+1)%10==0 or current-last_report>=300 or search or milestone:
                    flush_reports();last_report=current
                if i==0 or current-last_upload>=600 or search or milestone:
                    flush_reports();make_upload(out);last_upload=current
                if milestone:
                    print('[GROUP DONE]',test_order_group(rec),f'{done_counts[test_order_group(rec)]}/{all_counts[test_order_group(rec)]}',
                          '| full Test:',f'{completed_maps}/{len(records)}','| upload:',out/'NEXT_UPLOAD.zip',flush=True)
                focus=[r for r in new if r['stage']=='raw' and r['method'] in ('BCD','WLG','Sweep-BoundWitness','Sweep-All-J','Portfolio-J')]
                print(f'[MAP {i+1}/{len(records)}] {rec["map_id"]} cached={cached}; '+
                    '; '.join(f'{r["method"]}: S={int(r["is_success"])} Tdag={r["fixed_cap_completion_score_sec"]:.2f} Ltilde={r["fixed_cap_weighted_first_visit_latency_sec"]:.2f}' for r in focus),flush=True)
            flush_reports()
            B.write(phase/'status.json',dict(state='completed',finished_at=B.now(),maps=len(records),rows=len(rows),
                Test_arrays_loaded=len(records) if is_test else 0,Train_arrays_loaded=0,plan_identity=plan_id))
            make_upload(out)
            print('[DONE]',args.phase,'upload:',out/'NEXT_UPLOAD.zip',flush=True)
        except BaseException as exc:
            try:
                B.write(phase/'status.json',dict(state='stopped',time_utc=B.now(),error=str(exc),error_type=type(exc).__name__,completed_maps=completed_maps))
                flush_reports()
            except Exception as report_error:
                print('[REPORT SKIPPED]',type(report_error).__name__,str(report_error),flush=True)
            make_upload(out)
            raise


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite-root',default=str(PACKAGE.parent))
    p.add_argument('--phase',choices=('check','pilot','sweep-validation','sweep-test','search-validation'),default='check')
    p.add_argument('--seed-budget-sec',type=float,default=900.)
    p.add_argument('--wait-cpu',action='store_true',help='Wait for known CPU resource occupancy; actual errors still stop.')
    p.add_argument('--cpu-poll-seconds',type=float,default=30.)
    args=p.parse_args(argv)
    B.require(math.isfinite(args.seed_budget_sec) and args.seed_budget_sec>0,'Positive finite seed budget required.')
    B.require(math.isfinite(args.cpu_poll_seconds) and 0<args.cpu_poll_seconds<=60,'CPU poll interval must be in (0,60].')
    run(args)


if __name__=='__main__':
    try:main()
    except Exception as exc:
        print('[STOP]',type(exc).__name__+':',str(exc),flush=True)
        traceback.print_exc();sys.exit(1)
