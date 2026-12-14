"""Final40M deterministic Raw evaluation using verbatim seed42 native evaluator."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import math
import time
import importlib
import os
from types import SimpleNamespace
from table19_common import (PACKAGE, require, sha, digest, read, rows, write, write_csv,
                            freeze, update_status)
from table19_gates import map_cpu_slot


def final_checkpoint(job, training):
    require(training.get('state') == 'completed' and training.get('job_id') == job['job_id']
            and training.get('case') == job['case'] and training.get('seed') == job['seed']
            and training.get('actual_timesteps') == 40_001_536
            and training.get('status', {}).get('ppo_epoch_counter') == 19532,
            'Evaluation requires this job\'s completed final40M training receipt.')
    path = Path(training['final_model']).resolve()
    require(Path(job['job_dir']).resolve() in path.parents
            and sha(path) == training['final_model_sha256'], 'Final checkpoint changed.')
    return dict(path=str(path), sha256=training['final_model_sha256'], num_timesteps=40_001_536)


def summary(all_rows):
    result = []
    for source in ('synthetic', 'osm'):
        rr = [r for r in all_rows if r['source'] == source]
        if not rr:
            continue
        good = [r for r in rr if r['is_success']]
        def avg(values):
            return sum(values) / len(values) if values else None
        result.append(dict(source=source, n_maps=len(rr), n_success=len(good),
            success_rate=len(good) / len(rr),
            success_mean_T=avg([r['mission_time_sec'] for r in good]),
            success_mean_Lw=avg([r['priority_weighted_first_visit_latency_sec'] for r in good]),
            all_mean_T_dagger=avg([r['fixed_cap_completion_score_sec'] for r in rr]),
            all_mean_Lw_tilde=avg([r['fixed_cap_weighted_first_visit_latency_sec'] for r in rr]),
            all_mean_J=avg([r['fixed_cap_J_beta05_sec'] for r in rr])))
    return result


def evaluate_job(job, training, suite_root):
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU worker must hide all CUDA devices.')
    checkpoint = final_checkpoint(job, training)
    import table19_training as T
    rt, _, report = T._verified_runtime(job, cpu_only=True)
    import numpy as np
    import torch
    from sb3_contrib import MaskablePPO
    import native_evaluation_reference as N
    from vendor import native_support as U
    from coverage_core import validate_priority_map
    rt.initial = importlib.import_module('core_ch4')
    torch.set_num_threads(4)
    require(not torch.cuda.is_initialized(), 'CUDA initialized in CPU evaluator.')
    records = sorted([r for r in rt.utils.load_manifest(job['manifest'], 50, verify_files=False)
                      if r.split == 'test'],
                     key=lambda r: (0 if r.source == 'synthetic' else 1, str(r.tier), r.pattern, r.map_id))
    require(Counter(r.source for r in records) == {'synthetic': 720, 'osm': 500}, 'Wrong Test partition.')
    references = {r['map_id']: r for r in rows(PACKAGE / 'provenance/original_test1220_identity.csv')}
    require(set(references) == {r.map_id for r in records}, 'Test map IDs differ from MAIN.')
    base = Path(job['job_dir']) / 'evaluation' / 'test'
    base.mkdir(parents=True, exist_ok=True)
    parameters = dict(job_id=job['job_id'], case=job['case'], seed=job['seed'], B=6,
        checkpoint=checkpoint, environment=job['spec']['environment'], runtime_hashes=job['runtime_hashes'],
        manifest_sha256=job['manifest_sha256'], evaluation_seed=42, initial_seed=20260907,
        deterministic=True, stage='Raw', split='test', source_identity_sha256=sha(
            PACKAGE / 'provenance/original_test1220_identity.csv'), records=[(r.map_id, r.sha256) for r in records])
    identity = digest(parameters)
    freeze(base / 'identity.json', dict(sha256=identity, parameters=parameters))
    model = None
    all_rows = []
    started = time.monotonic()
    progress = dict(state='running', job_id=job['job_id'], phase='final_raw_test',
                    n_maps=1220, completed_maps=0, checkpoint=checkpoint)
    def on_wait(g):
        update_status(base / 'status.json', progress, phase_state='evaluating' if g['state']=='ready'
                      else 'waiting_cpu', cpu_gate=g, completed_maps=len(all_rows))
    for i, rec in enumerate(records, 1):
        key = digest(rec.map_id)
        cache_path = base / 'maps' / (key + '.json')
        arr = validate_priority_map(np.load(rec.path, allow_pickle=False), 50)
        require(rt.utils.array_hash(arr) == rec.sha256, 'Test array changed: ' + rec.map_id)
        ic = U.initial_condition(rt, rec, arr)
        ref = references[rec.map_id]
        require(ref['map_sha256'] == rec.sha256 and ref['initial_pair_id'] == ic['pair_id']
                and int(ref['start_r']) == ic['start'][0] and int(ref['start_c']) == ic['start'][1]
                and int(ref['start_heading']) == ic['heading'], 'MAIN initial condition mismatch: ' + rec.map_id)
        if cache_path.is_file():
            cache = read(cache_path)
            row = cache['row']
            require(cache['identity'] == identity and cache['row_sha256'] == digest(row), 'Changed result cache.')
            require(row['map_id'] == rec.map_id and row['initial_pair_id'] == ic['pair_id'], 'Wrong cached identity.')
            require(sha(base / row['raw_action_file']) == row['raw_action_sha256'], 'Changed Raw action trace.')
            N.validate_row(row, rt.core.VERSION, 6)
        else:
            with map_cpu_slot(suite_root, on_wait):
                if model is None:
                    model = MaskablePPO.load(checkpoint['path'], device='cpu')
                    require(str(model.device) == 'cpu' and model.num_timesteps == 40_001_536
                            and model._n_updates == 19532 and model.seed == job['seed'], 'Wrong final model metadata.')
                    rt.features.audit_cnn3_model(model)
                    rt.core.audit_model(model)
                    model.policy.set_training_mode(False)
                actions, captured = [], {}
                original = N.E.audit_step
                def traced(core, obs, action):
                    actions.append(int(action))
                    value = original(core, obs, action)
                    captured['core'] = core
                    return value
                N.E.audit_step = traced
                try:
                    row = N.evaluate_one(rt, 6, model, rec, arr, ic)
                finally:
                    N.E.audit_step = original
                # Native success-only latency stays null for failures. Add the
                # same fixed-H5 all-map scores separately, never overwrite it.
                tau = float(row['time_turn_sec']) * int(row['max_steps'])
                if row['is_success']:
                    fixed_lw = float(row['priority_weighted_first_visit_latency_sec'])
                else:
                    core = captured['core']
                    active = arr > 0
                    first = np.asarray(core.first_visit_time)[active]
                    weights = arr[active].astype(float)
                    fixed_lw = float(np.dot(weights, np.where(np.isfinite(first), first, tau)) / weights.sum())
                fixed_t = float(row['mission_time_sec']) if row['is_success'] else tau
                trace_path = base / 'raw_actions' / (key + '.json')
                write(trace_path, dict(map_id=rec.map_id, map_sha256=rec.sha256, initial_condition=ic,
                    checkpoint_sha256=checkpoint['sha256'], actions=actions,
                    zero_step_acknowledgement=int(row['steps']) == 0))
                row.update(job_id=job['job_id'], model_seed=job['seed'], reward_case=job['case'],
                    evaluation_seed=42, initial_seed=20260907, cpu_threads=4,
                    method='Relaxed-' + job['case'], path_stage='Raw', checkpoint_step=40_001_536,
                    checkpoint_sha256=checkpoint['sha256'], raw_action_file=str(trace_path.relative_to(base)),
                    raw_action_sha256=sha(trace_path), fixed_cap_tau_sec=tau,
                    fixed_cap_completion_score_sec=fixed_t,
                    fixed_cap_weighted_first_visit_latency_sec=fixed_lw,
                    fixed_cap_J_beta05_sec=.5 * (fixed_t + fixed_lw))
                write(cache_path, dict(identity=identity, row_sha256=digest(row), row=row))
        all_rows.append(row)
        if i == 1 or i % 25 == 0 or i == len(records):
            write_csv(base / 'raw_per_map.csv', all_rows)
            write(base / 'summary.json', summary(all_rows))
            update_status(base / 'status.json', progress, completed_maps=i,
                          phase_state='evaluating', elapsed_sec=time.monotonic()-started)
            print(f'[RAW TEST] {job["job_id"]} {i}/1220; success={sum(r["is_success"] for r in all_rows)}', flush=True)
    result = dict(state='completed', job_id=job['job_id'], case=job['case'], seed=job['seed'],
        B=6, split='test', stage='Raw', n_maps=1220, checkpoint=checkpoint, identity=identity,
        device='cpu', torch_threads=4, optimizer_updates=0, summary=summary(all_rows),
        files={name:sha(base / name) for name in ('raw_per_map.csv', 'summary.json', 'identity.json')})
    write(Path(job['job_dir']) / 'evaluation_test_result.json', result)
    update_status(base / 'status.json', progress, state='completed', completed_maps=1220,
                  elapsed_sec=time.monotonic()-started)
    return result
