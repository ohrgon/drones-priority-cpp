"""Final 40M CPU Raw/Refined evaluation for B=1/2/4, seeds 8/77.

Call evaluate_job in a NEW worker process for each method, seed and split.
The original test8.initial_condition and test8.evaluate_map perform initialization,
masked PPO action selection, native stepping, metrics and trace instrumentation.
The historical B124 guard only specializes audited budget assertions in memory.
The common connection refiner and its multi-label A* solver are byte-original.
All maps, including failures, receive the same fixed-cap score definitions.
No optimizer call, checkpoint selection or training-data rollout occurs here.
"""
from __future__ import annotations

from collections import Counter
import importlib
import importlib.metadata
import math
import os
from pathlib import Path
import sys
import time

from ch5_vendor import test8_original as V


VERSION = 'b124_seed8_77_final40m_native_raw_refined_fixedcap_cpu_v1'
TARGET = 40_000_000
FINAL_STEPS = 40_001_536
FIXED_LW = 'fixed_cap_weighted_first_visit_latency_sec'
FIXED_T = 'fixed_cap_completion_score_sec'
ATOL = 2e-6
PACKAGES = ('numpy', 'torch', 'gymnasium', 'stable-baselines3', 'sb3-contrib')


def force_cpu():
    """Must run in a fresh worker, before native/torch imports."""
    existing = sys.modules.get('torch')
    if existing is not None:
        V.require(not existing.cuda.is_initialized(),
                  'A fresh CPU worker is required; CUDA was initialized.')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    sys.dont_write_bytecode = True


def compute_fixed_cap_metrics(priority_map, first_visit_time_sec, elapsed_sec,
                              max_steps, time_turn_sec):
    """Ltilde=sum(w*t_first for visited)+sum(w*Z for unvisited), divided by W0.

    Z=ceil(5N)*t_turn is fixed for each map and independent of policy/path.
    Tdagger is actual elapsed time for completed paths, Z for failed paths.
    These are failure-inclusive scores; failed native complete-path Lw remains
    undefined and native mission_time_sec remains the executed prefix time.
    """
    import numpy as np
    priority = np.asarray(priority_map)
    times = np.asarray(first_visit_time_sec, dtype=np.float64)
    V.require(priority.shape == times.shape, 'First-visit/priority shapes differ.')
    V.require(np.isfinite(priority).all() and (priority >= 0).all(), 'Invalid priority weights.')
    active = priority > 0
    n = int(active.sum())
    V.require(n > 0 and int(max_steps) == math.ceil(5 * n), 'Fixed-cap metric requires native H5.')
    V.require(math.isfinite(float(time_turn_sec)) and float(time_turn_sec) > 0, 'Invalid turn duration.')
    tau = int(max_steps) * float(time_turn_sec)
    elapsed = float(elapsed_sec)
    V.require(math.isfinite(elapsed) and -ATOL <= elapsed <= tau + ATOL,
              'Elapsed time is outside the common time cap.')
    first = times[active]
    V.require(not np.isinf(first).any(), 'Native first visits must be finite or NaN.')
    visited = np.isfinite(first)
    V.require((first[visited] >= -ATOL).all() and (first[visited] <= elapsed + ATOL).all(),
              'Invalid native first-visit times.')
    weights = priority[active].astype(np.float64)
    total = float(weights.sum())
    visited_term = float(np.dot(weights[visited], first[visited]))
    missing_mass = float(weights[~visited].sum())
    numerator = visited_term + missing_mass * tau
    score = numerator / total
    V.require(-ATOL <= score <= tau + ATOL, 'Fixed-cap weighted latency outside bounds.')
    return dict(fixed_cap_tau_sec=tau, fixed_cap_action_limit=int(max_steps),
        fixed_cap_weighted_first_visit_latency_sec=score,
        fixed_cap_weighted_latency_numerator=numerator,
        fixed_cap_visited_weighted_time_sum=visited_term,
        fixed_cap_unvisited_priority_mass=missing_mass,
        fixed_cap_total_priority_mass=total,
        fixed_cap_normalized_weighted_latency=score / tau,
        fixed_cap_completion_score_sec=elapsed if bool(visited.all()) else tau,
        fixed_cap_definition='sum_visited(w*t_first)+sum_unvisited(w)*Z, divided by original W0; Z=ceil(5N)*t_turn',
        fixed_cap_is_actual_completion_time=False)


def _add_fixed_cap(row, arrays):
    fixed = compute_fixed_cap_metrics(arrays['priority_map'], arrays['first_visit_time_sec'],
        row[V.T], row['max_steps'], row['time_turn_sec'])
    success = V.truth(row['is_success'])
    V.require(success == (fixed['fixed_cap_unvisited_priority_mass'] == 0),
              'Native success differs from the first-visit trace.')
    if success:
        V.require(math.isclose(float(row[V.LW]), fixed[FIXED_LW], rel_tol=1e-9, abs_tol=ATOL),
                  'Complete-path fixed-cap latency must equal native Lw.')
    else:
        V.require(V.num(row.get(V.LW)) is None, 'Native Lw must remain undefined on failed paths.')
    prefix = row.get('censored_weighted_waiting_time_sec')
    if V.num(prefix) is not None:
        from_prefix = float(prefix) + (fixed['fixed_cap_tau_sec'] - float(row[V.T])) * (
            fixed['fixed_cap_unvisited_priority_mass'] / fixed['fixed_cap_total_priority_mass'])
        V.require(math.isclose(from_prefix, fixed[FIXED_LW], rel_tol=1e-9, abs_tol=ATOL),
                  'Fixed-cap score differs from native prefix-censored latency.')
    native_capped_time = row.get('failure_penalized_mission_time_sec')
    if V.num(native_capped_time) is not None:
        V.require(math.isclose(float(native_capped_time), fixed[FIXED_T], rel_tol=1e-9, abs_tol=ATOL),
                  'Fixed-cap completion score differs from native failure-penalized time.')
    row.update(fixed)
    row.update(actual_completion_time_sec=float(row[V.T]) if success else None,
               prefix_elapsed_time_sec=float(row[V.T]),
               fixed_cap_normalized_completion_score=fixed[FIXED_T] / fixed['fixed_cap_tau_sec'])
    return row


def _checkpoint(job, result):
    V.require(result.get('state') == 'completed' or
              result.get('status', {}).get('state') == 'completed',
              'Evaluation requires completed training_result.json.')
    V.require(int(result.get('seed', job['seed'])) == int(job['seed']) and
              result.get('method', job['method']) == job['method'],
              'Training result belongs to a different method or seed.')
    V.require(result.get('B') == job['B'] and
              result.get('effective_B') == job['B'] and
              result.get('job_id') == job['job_id'],
              'Training receipt belongs to a different budget/job.')
    path = Path(result.get('final_model') or result['model_path']).resolve()
    V.require(path.is_relative_to(Path(job['job_dir']).resolve()),
              'Use this new seed job\'s final checkpoint, not reference seed42 weights.')
    V.require(path.is_file(), 'Final checkpoint missing: ' + str(path))
    expected = result.get('final_model_sha256')
    V.require(expected is not None and V.sha(path) == expected,
              'Final checkpoint hash differs from the completed training receipt.')
    settings = result.get('final_settings', job['settings'])
    step = result.get('actual_timesteps')
    if step is None:
        status = result.get('status', {})
        step = status.get('actual_timesteps', status.get('num_timesteps'))
    V.require(step is not None, 'Training receipt must include actual_timesteps.')
    step = int(step)
    rollout = int(settings['num_envs']) * int(settings['ppo']['n_steps'])
    V.require(step == FINAL_STEPS and TARGET <= step < TARGET + rollout,
              'Final checkpoint must be the registered 40,001,536-step boundary.')
    return dict(path=str(path), sha256=expected, num_timesteps=step)


def _native_job(job, result, checkpoint):
    method, seed, budget = job['method'], int(job['seed']), job['B']
    V.require(method == 'relaxed' and seed in (8, 77) and
              type(budget) is int and budget in (1, 2, 4),
              'This package contains only Relaxed B=1/2/4 and seeds 8/77.')
    key = f'B{budget}_seed{seed}'
    V.require(job['job_id'] == key, 'Budget/seed/job ID mismatch.')
    spec = result.get('final_spec', job['spec'])
    settings = result.get('final_settings', job['settings'])
    env = spec['environment']
    native_version = V.RELAXED_CORE_VERSION
    V.require(spec['seed'] == seed and spec['algorithm'] == 'ppo', 'Wrong final policy specification.')
    V.require(env == job['spec']['environment'], 'Final environment differs from the frozen new-seed job.')
    V.require(env['mask_mode'] == 'relaxed' and V.close(env['tradeoff_beta'], .5) and
              env['detour_budget_max'] == budget and env['initialization'] == 'priority_mass',
              'Expected original FULL COST11 beta0.5 environment and assigned B observation.')
    for name, value in V.PHYSICS.items():
        V.require(env.get(name) == value or V.close(env.get(name), value),
                  'Native H5 motion model changed: ' + name)
    V.require(int(settings.get('torch_threads', -1)) == 4, 'Keep the original four CPU threads.')
    V.require(job.get('native_version', native_version) == native_version, 'Wrong native core version.')
    V.require(job['evaluation']['seed'] == V.EVAL_SEED and
              job['evaluation']['initial_seed'] == V.INITIAL_SEED,
              'Training seed changes must not change evaluation seed or initial conditions.')
    V.require(job.get('effective_B') == budget, 'Wrong effective mask budget.')
    snapshot = Path(job['snapshot']).resolve()
    hashes = job['runtime_hashes']
    for name, expected in hashes.items():
        V.require(Path(name).name == name and V.sha(snapshot / name) == expected,
                  'Frozen native source missing or changed: ' + name)
    required = set(('coverage_core.py', 'core_ch4.py', 'core_ch4_bounded_b6.py',
                    'full_v2_utils.py', V.CORE + '.py', V.FEATURES + '.py'))
    V.require(required <= set(hashes), 'Native environment/CNN source hashes are incomplete.')
    return dict(key=key, label=f'Relaxed B={budget} seed {seed} 40M',
                kind='ppo', family=method, runtime_kind=method, beta=.5,
                B=budget, nominal_m=40, seed=seed,
                native_version=native_version, snapshot=str(snapshot),
                sources={n: dict(sha256=h) for n, h in hashes.items()},
                spec=spec, settings=settings, checkpoint=checkpoint,
                software=job['software'])


def _load_runtime(native):
    # ch5_common uses the authenticated original adapter.wrap_factory directly.
    # It does not install a trainer logger or import a replacement generic reward.
    import ch5_common as C
    for name in PACKAGES:
        actual = importlib.metadata.version(name)
        V.require(native['software'].get(name) == actual,
                  f'Use the original environment: {name} expected '
                  f'{native["software"].get(name)}, actual {actual}. No automatic upgrades.')
    snapshot = Path(native['snapshot'])
    names = [Path(n).stem for n in C.NATIVE_FILES] + [V.TRAINER, V.FEATURES, V.LOGGER]
    for name in names:
        V.require(name not in sys.modules,
                  'Evaluation needs a new worker process; native module already loaded: ' + name)
    rt = C.load_native(native)
    from b124_core_guard import install_budget_guard
    rt.guard = install_budget_guard(rt.core, native['B'], native['sources'][V.CORE + '.py']['sha256'])
    V.require(rt.cfg.mask_mode == 'relaxed' and rt.cfg.detour_budget_max == native['B'],
              'Native budget configuration mismatch.')
    sys.path.insert(0, str(snapshot))
    importlib.invalidate_caches()
    try:
        feature = importlib.import_module(V.FEATURES)
        V.require(Path(feature.__file__).resolve() == snapshot / (V.FEATURES + '.py'),
                  'CNN feature module escaped the frozen snapshot.')
        for module in list(sys.modules.values()):
            file = getattr(module, '__file__', None)
            if file and Path(file).suffix == '.py' and Path(file).resolve().parent == snapshot:
                name = Path(file).name
                V.require(name in native['sources'] and V.sha(file) == native['sources'][name]['sha256'],
                          'Unverified native import: ' + str(file))
    finally:
        sys.path.remove(str(snapshot))
    rt.modules[V.FEATURES] = feature
    V.require(V.close(rt.core.NORMALIZATION_STEP_FACTOR, 5), 'Wrong native COST11 normalization.')
    return rt


def _load_model(rt, native):
    import torch
    from sb3_contrib import MaskablePPO
    cp = native['checkpoint']
    V.require(V.sha(cp['path']) == cp['sha256'], 'Final weights changed before inference.')
    torch.set_num_threads(int(native['settings'].get('torch_threads', 4)))
    # Keep the authenticated snapshot importable while SB3 restores serialized
    # policy kwargs/callables, as in the original native checkpoint loader.
    snapshot = Path(native['snapshot'])
    sys.path.insert(0, str(snapshot))
    try:
        model = MaskablePPO.load(cp['path'], device='cpu')
        for module in list(sys.modules.values()):
            file = getattr(module, '__file__', None)
            if file and Path(file).suffix == '.py' and Path(file).resolve().parent == snapshot:
                name = Path(file).name
                V.require(name in native['sources'] and V.sha(file) == native['sources'][name]['sha256'],
                          'Checkpoint imported unverified native code: ' + str(file))
    finally:
        sys.path.remove(str(snapshot))
    V.require(int(model.num_timesteps) == cp['num_timesteps'], 'Loaded policy has the wrong training step.')
    V.require(str(model.device) == 'cpu', 'Final evaluation must not use a GPU.')
    V.require(int(model.seed) == native['seed'] and
              int(model.n_envs) == int(native['settings']['num_envs']), 'Loaded policy has the wrong seed/env count.')
    for name in ('n_steps', 'batch_size', 'n_epochs', 'gamma', 'gae_lambda',
                 'ent_coef', 'vf_coef', 'max_grad_norm'):
        V.require(V.close(getattr(model, name), native['settings']['ppo'][name]),
                  'Loaded PPO setting differs: ' + name)
    rt.core.audit_model(model)
    rt.modules[V.FEATURES].audit_cnn3_model(model)
    model.policy.set_training_mode(False)
    return model


def _save_npz(path, arrays):
    import numpy as np
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    V.require(not path.is_symlink(), 'Symlink output refused: ' + str(path))
    temporary = path.with_name(path.name + '.writing.' + str(os.getpid()))
    V.require(not temporary.is_symlink(), 'Symlink temporary output refused: ' + str(temporary))
    try:
        with temporary.open('wb') as file:
            np.savez_compressed(file, **arrays)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _receipt(directory, name, identity, required):
    path = directory / name
    if not path.exists():
        return None
    receipt = V.read(path)
    V.require(receipt['identity'] == identity and set(required) <= set(receipt.get('files', {})),
              'Committed evaluation cache has a different identity or missing files: ' + str(path))
    for filename, expected in receipt['files'].items():
        V.require(Path(filename).name == filename and V.sha(directory / filename) == expected,
                  'Committed evaluation output changed: ' + str(directory / filename))
    return receipt


def _commit(directory, filename, identity, rec, files):
    V.write(directory / filename, dict(identity=identity, map_id=rec['map_id'],
            map_sha256=rec['sha256'], files={name: V.sha(directory / name) for name in files}))


def _check_row(row, native, rec, ic):
    for name, value in [('map_id', rec['map_id']), ('map_sha256', rec['sha256']),
                        ('source', rec['source']), ('split', rec['split']),
                        ('initial_pair_id', ic['pair_id']), ('method', native['key']),
                        ('checkpoint_sha256', native['checkpoint']['sha256'])]:
        V.require(row.get(name) == value, 'Cached result identity changed: ' + name)
    V.require(int(row['train_seed']) == native['seed'] and
              int(row['checkpoint_step']) == native['checkpoint']['num_timesteps'] and
              int(row['effective_B']) == native['B'] and row['job_id'] == native['key'],
              'Cached result seed/checkpoint step changed.')
    V.require([int(row['start_r']), int(row['start_c'])] == ic['start'] and
              int(row['start_heading']) == int(ic['heading']), 'Cached initial state changed.')
    V.require(all(V.num(row.get(name)) is not None for name in
                  (FIXED_LW, FIXED_T, 'fixed_cap_tau_sec', 'fixed_cap_normalized_weighted_latency')),
              'Cached all-map failure-inclusive scores are missing.')


def _process_map(rt, native, rec, base, identity, get_model):
    import numpy as np
    import ch5_common as C
    directory = base / 'maps' / V.map_key(rec)
    # Recheck the actual selected input map even when a completed result is reused.
    array = np.load(rec['path'], allow_pickle=False)
    V.require(rt.utils.array_hash(array) == rec['sha256'], 'Evaluation map changed: ' + rec['map_id'])
    ic = V.initial_condition(rt, rec, array)
    raw_files = ('raw_metrics.json', 'raw_trace.npz', 'raw_provenance.json')
    final_files = raw_files + ('raw_complete.json', 'refined_metrics.json',
                              'refined_trace.npz', 'refinement_audit.json', 'segments.csv')
    if _receipt(directory, 'complete.json', identity, final_files) is not None:
        raw = V.read(directory / 'raw_metrics.json')
        refined = V.read(directory / 'refined_metrics.json')
        audit = V.read(directory / 'refinement_audit.json')
        for row in (raw, refined):
            _check_row(row, native, rec, ic)
        V.require(V.truth(raw['is_success']) == V.truth(refined['is_success']), 'Cached success changed.')
        V.require(all(audit.get(k) is True for k in ('order_preserved', 'arrival_heading_preserved',
                  'no_time_increase', 'native_raw_replay', 'horizon_preserved')),
                  'Cached refinement guarantees are missing.')
        return raw, refined, audit, 'completed_refinement_reused'
    if _receipt(directory, 'raw_complete.json', identity, raw_files) is not None:
        raw = V.read(directory / 'raw_metrics.json')
        with np.load(directory / 'raw_trace.npz', allow_pickle=False) as stored:
            trace = {name: stored[name].copy() for name in stored.files}
        origin = 'saved_raw_trace_reused'
    else:
        # Unchanged original routine: all mission metrics come from core.info(final=True).
        raw, trace = V.evaluate_map(rt, native, get_model(), rec, array, ic)
        raw.update(train_seed=native['seed'], model=native['key'], job_id=native['key'],
                   deterministic=True, connection_refinement=False, raw_only=True)
        _add_fixed_cap(raw, trace)
        _save_npz(directory / 'raw_trace.npz', trace)
        V.write(directory / 'raw_metrics.json', raw)
        V.write(directory / 'raw_provenance.json', dict(
            origin='own_final40m_checkpoint_native_cpu_masked_argmax',
            train_seed=native['seed'], B=native['B'], checkpoint=native['checkpoint'],
            native_budget_guard=rt.guard,
            metrics_source='unchanged_native_core.info(final=True)',
            initial_condition_function='ch5_vendor.test8_original.initial_condition',
            rollout_function='ch5_vendor.test8_original.evaluate_map',
            optimizer_updates=0, refinement_applied_in_this_stage=False))
        _commit(directory, 'raw_complete.json', identity, rec, raw_files)
        origin = 'own_final40m_native_raw_inferred'
    _check_row(raw, native, rec, ic)
    V.require(rt.utils.array_hash(trace['priority_map']) == rec['sha256'], 'Cached trace map changed.')
    refined, arrays, audit, segments = C.common_refine(rt, raw, trace)
    refined.update(train_seed=native['seed'], model=native['key'], job_id=native['key'],
                   deterministic=True, connection_refinement=True, raw_only=False,
                   native_config_budget_capacity=native['B'])
    _add_fixed_cap(refined, arrays)
    for field in (FIXED_LW, FIXED_T):
        V.require(float(refined[field]) <= float(raw[field]) + ATOL,
                  'Failure-inclusive score increased after refinement: ' + field)
    if not V.truth(raw['is_success']):
        V.require(np.array_equal(trace['actions'], arrays['actions']) and
                  all(V.close(raw[field], refined[field], atol=ATOL) for field in (FIXED_LW, FIXED_T)),
                  'A failed trajectory or its scores changed during refinement.')
    audit.update(train_seed=native['seed'], method=native['key'], map_id=rec['map_id'],
                 map_sha256=rec['sha256'], source=rec['source'], split=rec['split'],
                 initial_pair_id=ic['pair_id'], checkpoint_step=native['checkpoint']['num_timesteps'],
                 checkpoint_sha256=native['checkpoint']['sha256'], raw_provenance=origin,
                 job_id=native['key'], native_guard_patch=rt.guard['patch_version'],
                 fixed_cap_latency_nonincrease=True, fixed_cap_completion_nonincrease=True,
                 failed_actions_preserved=not V.truth(raw['is_success']) or None,
                 optimizer_updates=0)
    _save_npz(directory / 'refined_trace.npz', arrays)
    V.write(directory / 'refined_metrics.json', refined)
    V.write(directory / 'refinement_audit.json', audit)
    V.csv_write(directory / 'segments.csv', segments)
    _commit(directory, 'complete.json', identity, rec, final_files)
    return raw, refined, audit, origin


def _summary(rows, native, split, stage):
    groups = []
    for scope in ['all'] + sorted({r['source'] for r in rows}):
        selected = rows if scope == 'all' else [r for r in rows if r['source'] == scope]
        success = [r for r in selected if V.truth(r['is_success'])]
        groups.append(dict(source=scope, n_maps=len(selected), n_success=len(success),
            n_failures=len(selected)-len(success),
            success_pct=100 * len(success) / len(selected) if selected else None,
            time_mean_population='own_successful_maps', time_mean_n=len(success),
            **{V.T: V.mean(r[V.T] for r in success), V.LW: V.mean(r[V.LW] for r in success)},
            coverage_pct_all=V.mean(r['coverage_pct'] for r in selected),
            priority_coverage_pct_all=100 * V.mean(r['covered_priority_ratio'] for r in selected) if selected else None,
            mission_time_mean_all_prefixes_sec=V.mean(r[V.T] for r in selected),
            failure_inclusive_population='all_evaluated_maps_in_source',
            failure_inclusive_n=len(selected),
            **{FIXED_LW: V.mean(r[FIXED_LW] for r in selected),
               FIXED_T: V.mean(r[FIXED_T] for r in selected)},
            fixed_cap_normalized_weighted_latency=V.mean(r['fixed_cap_normalized_weighted_latency'] for r in selected),
            fixed_cap_normalized_completion_score=V.mean(r['fixed_cap_normalized_completion_score'] for r in selected)))
    return dict(job_id=native['key'], method=native['family'], B=native['B'], effective_B=native['B'],
                train_seed=native['seed'], split=split, stage=stage,
                checkpoint=native['checkpoint'], groups=groups,
                note='Fixed-cap Ltilde and Tdagger include every map; they are scores, not imputed flight times. '
                     'Native T/Lw means are separately labeled own-successful-map descriptions; failed-path Lw is undefined. '
                     'Do not use those successful-only means for comparisons when success sets differ. '
                     'Validation and Test are separate. Pair maps by map_id, map_sha256 and initial_pair_id; '
                     'training seeds are repeated observations, not independent maps.')


def _records_for_split(rt, manifest, split):
    V.require(split in ('validation', 'test'), 'Only final Validation or Test is supported.')
    records_all = rt.utils.load_manifest(manifest, 50, verify_files=False)
    V.require(Counter((r.source, r.split) for r in records_all) == V.EXPECTED_COUNTS,
              'Expected fixed Synthetic train900/validation180/test720 and OSM test500.')
    selected = [r for r in records_all if r.split == split]
    expected = 180 if split == 'validation' else 1220
    V.require(len(selected) == expected and
              (split != 'validation' or all(r.source == 'synthetic' for r in selected)),
              'Wrong held-out evaluation membership.')
    return [dict(map_id=r.map_id, path=r.path, source=r.source, split=r.split,
                 pattern=r.pattern, tier=r.tier, sha256=r.sha256) for r in selected]


def evaluate_job(job, training_result, split='test'):
    """Evaluate this seed's own final model on Val180 OR Test1220, with resumable traces.

    Required job fields: job_id, job_dir, seed, method, B, effective_B, snapshot, runtime_hashes, spec,
    settings, manifest, manifest_sha256, software and evaluation(seed, initial_seed).
    training_result is the committed train_job return value. Run in a fresh process.
    """
    force_cpu()
    V.require(split in ('validation', 'test'), 'Only final validation or test evaluation is supported.')
    cp = _checkpoint(job, training_result)
    native = _native_job(job, training_result, cp)
    manifest = Path(job['manifest']).resolve()
    V.require(V.sha(manifest) == job['manifest_sha256'], 'Frozen dataset manifest changed.')
    rt = _load_runtime(native)
    records = _records_for_split(rt, manifest, split)
    expected = 180 if split == 'validation' else 1220
    here = Path(__file__).resolve().parent
    code_names = ('b124_evaluation.py', 'b124_core_guard.py', 'ch5_common.py', 'ch5_vendor/test8_original.py',
                  'ch5_vendor/segment_graph_original.py')
    params = dict(version=VERSION, job_id=native['key'], B=native['B'], effective_B=native['B'],
                  train_seed=native['seed'], method=native['family'],
                  checkpoint=cp, final_spec=native['spec'], final_settings=native['settings'],
                  runtime_hashes=job['runtime_hashes'], software=job['software'],
                  manifest_sha256=job['manifest_sha256'], split=split,
                  membership=[(r['map_id'], r['sha256'], r['source'], r['split']) for r in records],
                  evaluation=dict(seed=V.EVAL_SEED, initial_seed=V.INITIAL_SEED,
                                  deterministic=True, device='cpu', torch_threads=4,
                                  checkpoint_selection='fixed_final40M_no_selection',
                                  failures='include_all_in_fixed_cap_scores; preserve_raw_failure_actions',
                                  time_cap='Z=ceil(5N)*time_turn_sec'),
                  code_sha256={name: V.sha(here / name) for name in code_names})
    identity = V.digest(params)
    base = Path(job['job_dir']).resolve() / 'evaluation' / split
    raw_rows, refined_rows, audits = [], [], []
    origins = Counter()
    model = None
    started = time.time()

    def get_model():
        nonlocal model
        if model is None:
            model = _load_model(rt, native)
        return model

    with V.lock(base / '.evaluation.lock'):
        V.freeze(base / 'identity.json', dict(sha256=identity, parameters=params))
        V.freeze(base / 'budget_guard_audit.json', rt.guard)
        try:
            for i, rec in enumerate(records, 1):
                raw, refined, audit, origin = _process_map(rt, native, rec, base, identity, get_model)
                raw_rows.append(raw)
                refined_rows.append(refined)
                audits.append(audit)
                origins[origin] += 1
                progress = dict(job_id=native['key'], method=native['family'], B=native['B'],
                    train_seed=native['seed'], split=split,
                    completed=i, expected=expected, success=sum(V.truth(r['is_success']) for r in raw_rows),
                    changed_paths=sum(bool(a['path_changed']) for a in audits),
                    cache_origins=dict(origins), last_map=rec['map_id'], elapsed_sec=time.time()-started)
                V.write(base / 'progress.json', progress)
                if i == 1 or i % 25 == 0 or i == expected:
                    V.csv_write(base / 'raw_per_map.csv', raw_rows)
                    V.csv_write(base / 'refined_per_map.csv', refined_rows)
                    V.csv_write(base / 'refinement_audit_per_map.csv', audits)
                    print(f'[EVAL] {native["key"]} {split} {i}/{expected}; '
                          f'success={progress["success"]}; changed={progress["changed_paths"]}; '
                          f'elapsed={progress["elapsed_sec"]:.1f}s', flush=True)
            V.write(base / 'summary.json', dict(
                raw=_summary(raw_rows, native, split, 'raw'),
                refined=_summary(refined_rows, native, split, 'refined')))
            files = ('raw_per_map.csv', 'refined_per_map.csv', 'refinement_audit_per_map.csv',
                     'summary.json', 'identity.json', 'budget_guard_audit.json')
            result = dict(state='completed', identity=identity, method=native['family'],
                job_id=native['key'], B=native['B'], effective_B=native['B'],
                seed=native['seed'], split=split, n_maps=len(raw_rows), checkpoint=cp,
                output_dir=str(base), files={name: V.sha(base / name) for name in files},
                optimizer_updates=0, device='cpu', torch_threads=4, cache_origins=dict(origins),
                all_maps_included=True, failed_raw_actions_preserved=True)
            V.write(base / 'complete.json', result)
            return result
        finally:
            model = None
