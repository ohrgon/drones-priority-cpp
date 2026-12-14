"""Final-only, raw evaluation of the same-schedule No-mask/Boundary controls.

Run each method/seed/split in a fresh worker process.  The native FOURWAY core
performs every transition, including out-of-bound No-mask control attempts.
No refinement, training, optimizer step, checkpoint selection, or reference
seed-42 model substitution occurs here.  The extra fixed-cap latency is computed
from native first-visit times, not from success-conditioned or prefix averages.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
import csv
import hashlib
import importlib
import io
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import zipfile


VERSION = 'controls_same_schedule_final40m_native_raw_fixedcap_v1'
FINAL_STEPS = 40_001_536
EVALUATION_SEED = 42
INITIAL_SEED = 20260907
T = 'mission_time_sec'
LW = 'priority_weighted_first_visit_latency_sec'
FIXED_LW = 'fixed_cap_weighted_first_visit_latency_sec'
EXPECTED_COUNTS = Counter({('synthetic', 'train'): 900,
                           ('synthetic', 'validation'): 180,
                           ('synthetic', 'test'): 720, ('osm', 'test'): 500})
LABELS = {'none': 'No-mask', 'boundary': 'Boundary-only'}
ATOL = 2e-6


def _require(condition, message):
    if not condition:
        raise RuntimeError(message)


def _safe(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    if hasattr(value, 'tolist'):
        return _safe(value.tolist())
    if hasattr(value, 'item'):
        return _safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _digest(value):
    return hashlib.sha256(json.dumps(_safe(value), sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _atomic_bytes(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _require(not path.is_symlink(), 'Symlink output refused: ' + str(path))
    temp = path.with_name(path.name + '.writing.' + str(os.getpid()))
    _require(not temp.is_symlink(), 'Symlink temporary output refused.')
    try:
        with temp.open('wb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def _write(path, value):
    _atomic_bytes(path, (json.dumps(_safe(value), ensure_ascii=False,
        sort_keys=True, indent=2, allow_nan=False) + '\n').encode('utf-8'))


def _csv_write(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row)) or ['status']
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: json.dumps(_safe(v), ensure_ascii=False)
            if isinstance(v, (list, tuple, dict)) else _safe(v)
            for k, v in row.items()})
    _atomic_bytes(path, ('\ufeff' + buffer.getvalue()).encode('utf-8'))


def _save_npz(path, arrays):
    import numpy as np
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    _atomic_bytes(path, buffer.getvalue())


@contextmanager
def _lock(path):
    import fcntl
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _require(not path.is_symlink(), 'Symlink evaluation lock refused.')
    with path.open('a+') as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another evaluation owns ' + str(path)) from exc
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _near(a, b, message, atol=ATOL):
    _require(a is not None and b is not None and
             math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=atol), message)


def stable_seed(*items):
    # Exact original evaluation_ch4.stable_seed convention.
    return int(hashlib.sha256(json.dumps(items, sort_keys=True,
        default=str).encode()).hexdigest()[:8], 16)


def initial_condition(rt, rec, array, cfg):
    """Original initialization/pair ID, using the already hash-checked map.

    Equivalent to recovered evaluation_ch4.initial_condition(record, cfg,
    'priority_mass', 0, 20260907) and MAIN test8_original.initial_condition.
    Training seed never enters this computation.
    """
    mode = 'priority_mass'
    c = rt.initial.ExperimentCore(replace(cfg, initialization=mode))
    c.reset(array, seed=stable_seed('initial', rec['sha256'], mode, 0, INITIAL_SEED))
    pair = hashlib.sha256(json.dumps([rec['sha256'], mode, 0, INITIAL_SEED,
        c.start_pos, c.start_heading], sort_keys=True).encode()).hexdigest()
    return dict(start=list(c.start_pos), heading=c.start_heading,
                initialization=mode, pair_id=pair)


def compute_fixed_cap_metrics(priority_map, first_visit_time_sec, elapsed_sec,
                              max_steps, time_turn_sec):
    """Compute weighted latency censored at Z=ceil(5N)*turn time in seconds.

    Unvisited mandatory cells contribute w_i*Z.  On a complete trajectory this
    equals the ordinary weighted first-visit latency.  It is distinct from the
    native prefix-censored metric, whose censoring time is actual elapsed time.
    """
    import numpy as np
    priority = np.asarray(priority_map)
    times = np.asarray(first_visit_time_sec, dtype=np.float64)
    _require(priority.shape == times.shape, 'First-visit/priority shapes differ.')
    _require(np.isfinite(priority).all() and (priority >= 0).all(),
             'Invalid priority weights.')
    active = priority > 0
    n = int(active.sum())
    _require(n > 0 and int(max_steps) == math.ceil(5 * n), 'Fixed-cap metric requires native H5.')
    _require(math.isfinite(float(time_turn_sec)) and float(time_turn_sec) > 0,
             'Invalid turn duration.')
    tau = int(max_steps) * float(time_turn_sec)
    elapsed = float(elapsed_sec)
    _require(math.isfinite(elapsed) and -ATOL <= elapsed <= tau + ATOL,
             'Elapsed time is outside the common time cap.')
    first = times[active]
    _require(not np.isinf(first).any(), 'Native first visits must be finite or NaN.')
    visited = np.isfinite(first)
    _require((first[visited] >= -ATOL).all() and
             (first[visited] <= elapsed + ATOL).all(), 'Invalid native first-visit times.')
    weights = priority[active].astype(np.float64)
    total = float(weights.sum())
    visited_term = float(np.dot(weights[visited], first[visited]))
    missing_mass = float(weights[~visited].sum())
    numerator = visited_term + missing_mass * tau
    score = numerator / total
    _require(-ATOL <= score <= tau + ATOL, 'Fixed-cap weighted latency outside bounds.')
    return dict(fixed_cap_tau_sec=tau, fixed_cap_action_limit=int(max_steps),
        fixed_cap_weighted_first_visit_latency_sec=score,
        fixed_cap_weighted_latency_numerator= numerator,
        fixed_cap_visited_weighted_time_sum=visited_term,
        fixed_cap_unvisited_priority_mass=missing_mass,
        fixed_cap_total_priority_mass=total,
        fixed_cap_normalized_weighted_latency=score / tau,
        fixed_cap_completion_score_sec=elapsed if bool(visited.all()) else tau,
        fixed_cap_definition='sum_visited(w*t_first)+sum_unvisited(w)*Z, divided by original W0; Z=ceil(5N)*t_turn',
        fixed_cap_is_actual_completion_time=False)


def _checkpoint(job, result):
    status = result.get('status', {})
    _require(result.get('state') == 'completed' or
             (isinstance(status, dict) and status.get('state') == 'completed'),
             'Evaluation requires a completed training receipt.')
    _require(int(result.get('seed', job['seed'])) == int(job['seed']) and
             result.get('method', job['method']) == job['method'],
             'Training receipt belongs to a different method/seed.')
    raw_path = result.get('final_model') or result.get('model_path')
    _require(raw_path, 'Training receipt lacks final_model.')
    path = Path(raw_path).resolve()
    root = Path(job['job_dir']).resolve()
    _require(path.is_relative_to(root) and path.is_file(),
             'Use this job\'s own final checkpoint, not a reference or other seed model.')
    expected = result.get('final_model_sha256')
    _require(isinstance(expected, str) and _sha(path) == expected,
             'Final checkpoint differs from the training receipt.')
    step = result.get('actual_timesteps')
    if step is None and isinstance(status, dict):
        step = status.get('actual_timesteps', status.get('num_timesteps'))
    _require(type(step) is int and step == FINAL_STEPS,
             'Only the registered final 40,001,536-step checkpoint may be evaluated.')
    # Read ordinary JSON before any model deserialization; never infer the step
    # from a filename or from the requested _total_timesteps value.
    with zipfile.ZipFile(path) as archive:
        members = [x for x in archive.infolist() if x.filename == 'data']
        _require(len(members) == 1 and members[0].file_size < 32_000_000,
                 'Missing, duplicate or oversized SB3 data JSON.')
        metadata = json.loads(archive.read(members[0]).decode('utf-8'))
    _require(type(metadata.get('num_timesteps')) is int and
             metadata['num_timesteps'] == step and
             type(metadata.get('seed')) is int and metadata['seed'] == int(job['seed']),
             'Saved policy step/seed differs from the completed receipt.')
    return dict(path=str(path), sha256=expected, num_timesteps=step,
                seed=int(job['seed']))


def _protocol(job, result):
    _require(job['method'] in LABELS and int(job['seed']) in (8, 42, 77),
             'Only same-schedule none/boundary seeds 8,42,77 are authorized here.')
    spec = result.get('final_spec', job['spec'])
    settings = result.get('final_settings', job['settings'])
    _require(spec['algorithm'] == 'ppo' and int(spec['seed']) == int(job['seed']),
             'Wrong final policy specification.')
    _require(spec['environment'] == job['spec']['environment'],
             'Final environment differs from the frozen job.')
    env = spec['environment']
    _require(env['mask_mode'] == job['method'] and env['initialization'] == 'priority_mass' and
             int(env['detour_budget_max']) == 6 and int(env['grid_size']) == 50,
             'Wrong native mask, initialization, observation schema or grid.')
    for key, value in [('step_budget_factor', 5), ('tradeoff_beta', .5),
                       ('cell_size_m', 16), ('v_straight', 11.462), ('v_turn', 5.670),
                       ('history_alpha', .96), ('invalid_action_penalty', 1)]:
        _near(env[key], value, 'Changed evaluation environment: ' + key)
    _require(env['invalid_time_rule'] == 'straight_control_interval' and
             env['invalid_heading_rule'] == 'preserve', 'Changed invalid-action semantics.')
    evaluation = job['evaluation']
    _require(int(evaluation['seed']) == EVALUATION_SEED and
             int(evaluation['initial_seed']) == INITIAL_SEED and
             evaluation.get('deterministic', True) is True,
             'Evaluation seed/initial conditions must not depend on training seed.')
    _require(int(settings['num_envs']) == 8 and int(settings['ppo']['n_steps']) == 1024,
             'Final rollout boundary requires the original 8x1024 setting.')
    for key in ('n_steps', 'batch_size', 'n_epochs', 'gamma', 'gae_lambda', 'ent_coef',
                'vf_coef', 'max_grad_norm', 'target_kl', 'clip_range'):
        _near(settings['ppo'][key], job['settings']['ppo'][key],
              'Final PPO settings changed: ' + key)
    return spec, settings


def _native_runtime(job):
    # The training module imports definitions only; _verified_runtime performs
    # source/config/data validation and creates no optimizer or learning loop.
    from controls_training import _verified_runtime
    cpu_job = deepcopy(job)
    cpu_job['device'] = 'cpu'
    cpu_job['settings']['device'] = 'cpu'
    rt, training_records, report = _verified_runtime(cpu_job)
    snapshot = Path(job['snapshot']).resolve()
    initial = sys.modules.get('core_ch4')
    _require(initial is not None and Path(initial.__file__).resolve() == snapshot / 'core_ch4.py' and
             _sha(initial.__file__) == job['runtime_hashes']['core_ch4.py'],
             'Original initial-condition core is not the verified snapshot module.')
    rt.initial = initial
    _near(rt.core.COST_MULTIPLIER, 11, 'Wrong COST11 multiplier.')
    _near(rt.core.NORMALIZATION_STEP_FACTOR, 5, 'Wrong H5 normalization.')
    return rt, training_records, report


def _load_model(rt, job, cp, settings):
    import numpy as np
    import torch
    from sb3_contrib import MaskablePPO
    _require(_sha(cp['path']) == cp['sha256'], 'Checkpoint changed before CPU inference.')
    torch.set_num_threads(int(job.get('eval_threads', settings.get('torch_threads', 4))))
    random.seed(EVALUATION_SEED)
    np.random.seed(EVALUATION_SEED)
    torch.manual_seed(EVALUATION_SEED)
    snapshot = Path(job['snapshot']).resolve()
    sys.path.insert(0, str(snapshot))
    importlib.invalidate_caches()
    try:
        model = MaskablePPO.load(cp['path'], device='cpu')
        for module in list(sys.modules.values()):
            filename = getattr(module, '__file__', None)
            if filename and Path(filename).suffix == '.py' and Path(filename).resolve().parent == snapshot:
                name = Path(filename).name
                _require(name in job['runtime_hashes'] and _sha(filename) == job['runtime_hashes'][name],
                         'Checkpoint imported unverified native code: ' + str(filename))
    finally:
        sys.path.remove(str(snapshot))
    _require(int(model.num_timesteps) == FINAL_STEPS and int(model.seed) == int(job['seed']) and
             int(model.n_envs) == int(settings['num_envs']), 'Loaded model identity changed.')
    _require(str(model.device) == 'cpu', 'Evaluation must run on CPU.')
    for key in ('n_steps', 'batch_size', 'n_epochs', 'gamma', 'gae_lambda',
                'ent_coef', 'vf_coef', 'max_grad_norm', 'target_kl'):
        _near(getattr(model, key), settings['ppo'][key], 'Loaded PPO setting differs: ' + key)
    rt.core.audit_model(model)
    rt.features.audit_cnn3_model(model)
    model.policy.set_training_mode(False)
    return model


def _policy_action(model, obs, mask):
    import numpy as np
    import torch
    with torch.no_grad():
        tensor, _ = model.policy.obs_to_tensor(obs)
        distribution = model.policy.get_distribution(tensor, action_masks=mask.reshape(1, -1))
        probabilities = distribution.distribution.probs[0].detach().cpu().numpy().astype(float)
    _require(probabilities.shape == (4,) and np.isfinite(probabilities).all() and
             (probabilities >= 0).all() and abs(float(probabilities.sum()) - 1) < 1e-5 and
             (probabilities[~mask] < 1e-6).all(), 'Invalid masked policy probabilities.')
    action = int(np.argmax(probabilities))
    _require(bool(mask[action]), 'Deterministic argmax selected a masked action.')
    return action, probabilities


def evaluate_one(rt, job, model, rec, array, checkpoint):
    """Roll out one actual policy; retain invalid attempts and their elapsed time."""
    import numpy as np
    cfg = rt.trainer.ExperimentEnvConfig(**job['spec']['environment'])
    ic = initial_condition(rt, rec, array, cfg)
    core = rt.trainer.make_core(cfg)
    obs, _ = core.reset(array, start=tuple(ic['start']), heading=int(ic['heading']),
                       seed=EVALUATION_SEED, map_name=rec['map_id'])
    actions, masks, boundaries, valid_actions, probabilities, rewards, entropies = [], [], [], [], [], [], []
    positions = [list(core.drone_pos)]
    headings = [int(core.heading)]
    times = [float(core.elapsed_time_sec)]
    if core.complete_at_reset:
        # Native reward acknowledgment is not an executed action or movement.
        _, _, terminated, truncated, _ = core.step(0)
        _require(terminated and not truncated and core.steps == 0,
                 'Singleton acknowledgment changed native action count.')
    while not core._done:
        mask = np.asarray(core.action_masks(), dtype=bool).copy()
        boundary = np.asarray(core.feasible_mask(), dtype=bool).copy()
        _require(mask.shape == boundary.shape == (4,) and mask.any(), 'Empty/invalid native mask.')
        expected = np.ones(4, dtype=bool) if job['method'] == 'none' else boundary
        _require(np.array_equal(mask, expected), 'Native control mask differs from training.')
        action, p = _policy_action(model, obs, mask)
        before_pos, before_heading, before_time = tuple(core.drone_pos), int(core.heading), float(core.elapsed_time_sec)
        valid = bool(boundary[action])
        obs, reward, terminated, truncated, _ = core.step(action)
        actions.append(action)
        masks.append(mask)
        boundaries.append(boundary)
        valid_actions.append(valid)
        probabilities.append(p)
        rewards.append(float(reward))
        positive = p[p > 0]
        entropies.append(-float(np.sum(positive * np.log(positive))))
        positions.append(list(core.drone_pos))
        headings.append(int(core.heading))
        times.append(float(core.elapsed_time_sec))
        _require(not (terminated and truncated) and bool(core._done) == bool(terminated or truncated) and
                 len(actions) == int(core.steps) <= int(core.max_steps), 'Native stopping/attempt count changed.')
        expected_dt = core.time_straight_sec if not valid or action == before_heading else core.time_turn_sec
        _near(times[-1] - before_time, expected_dt, 'Invalid attempt/movement elapsed time changed.')
        if not valid:
            _require(job['method'] == 'none' and tuple(core.drone_pos) == before_pos and
                     int(core.heading) == before_heading, 'Invalid attempt moved the aircraft or changed heading.')
        else:
            dr, dc = rt.core.MOVES[action]
            _require(tuple(core.drone_pos) == (before_pos[0] + dr, before_pos[1] + dc) and
                     int(core.heading) == action, 'Valid native transition changed.')
    core.assert_consistent()
    row = dict(core.info(final=True))
    success = int(core.covered_cells_count) == int(core.target_cells_count)
    _require(bool(row['is_success']) == success, 'Native success disagrees with visited-cell count.')
    _require(success or int(core.steps) == int(core.max_steps), 'Unfinished rollout stopped before H.')
    _require(int(core.valid_move_count) == sum(valid_actions) and
             int(core.invalid_action_count) == len(actions) - sum(valid_actions),
             'Attempt, valid movement and invalid counts disagree.')
    fixed = compute_fixed_cap_metrics(core.weight_map, core.first_visit_time,
        core.elapsed_time_sec, core.max_steps, core.time_turn_sec)
    if success:
        _near(row[LW], fixed[FIXED_LW], 'Completed fixed-cap latency differs from native Lw.')
    else:
        _require(row.get(LW) is None or not math.isfinite(float(row[LW])),
                 'Failed native path must not have a complete-path Lw.')
    row[LW] = float(row[LW]) if success else None
    row.update(fixed)
    row.update(map_id=rec['map_id'], map_sha256=rec['sha256'], source=rec['source'], split=rec['split'],
        pattern=rec['pattern'], tier=rec['tier'], method=job['method'], case=job['method'],
        label=LABELS[job['method']], model=f'{job["method"]}_seed{int(job["seed"])}',
        train_seed=int(job['seed']), evaluation_seed=EVALUATION_SEED, initial_seed=INITIAL_SEED,
        beta=.5, raw_or_refined='Raw', deterministic=True, evaluation_device='cpu',
        initial_pair_id=ic['pair_id'], start_r=int(ic['start'][0]), start_c=int(ic['start'][1]),
        start_heading=int(ic['heading']), checkpoint_step=checkpoint['num_timesteps'],
        checkpoint_sha256=checkpoint['sha256'], actual_timesteps=checkpoint['num_timesteps'],
        final_model_sha256=checkpoint['sha256'], completion_time_sec=float(core.elapsed_time_sec) if success else None,
        elapsed_prefix_time_sec=float(core.elapsed_time_sec), is_success=int(success),
        mask_mode=job['method'], refinement_applied=False, optimizer_updates=0,
        mask_cardinality_mean=float(np.asarray(masks).sum(axis=1).mean()) if actions else None,
        forced_action_ratio=float(np.mean(np.asarray(masks).sum(axis=1) == 1)) if actions else None,
        masked_entropy_mean=float(np.mean(entropies)) if actions else None)
    trace = dict(actions=np.asarray(actions, dtype=np.int8),
        positions=np.asarray(positions, dtype=np.int16).reshape(-1, 2),
        headings=np.asarray(headings, dtype=np.int8),
        heading_before=np.asarray(headings[:-1], dtype=np.int8),
        time_sec=np.asarray(times, dtype=np.float64),
        pre_action_masks=np.asarray(masks, dtype=bool).reshape(-1, 4),
        boundary_masks=np.asarray(boundaries, dtype=bool).reshape(-1, 4),
        valid_action=np.asarray(valid_actions, dtype=bool),
        invalid_action=~np.asarray(valid_actions, dtype=bool),
        probabilities=np.asarray(probabilities, dtype=np.float32).reshape(-1, 4),
        rewards=np.asarray(rewards, dtype=np.float64), entropy=np.asarray(entropies, dtype=np.float64),
        priority_map=np.asarray(array).copy(), covered_map=np.asarray(core.covered_map, dtype=bool).copy(),
        first_visit_time_sec=np.asarray(core.first_visit_time, dtype=np.float64).copy(),
        first_visit_step=np.asarray(core.first_visit_step, dtype=np.int64).copy())
    return _safe(row), trace


def _check_cached(row, trace, job, rec, checkpoint, ic, rt):
    import numpy as np
    expected = dict(map_id=rec['map_id'], map_sha256=rec['sha256'], source=rec['source'],
        split=rec['split'], method=job['method'], train_seed=int(job['seed']),
        checkpoint_sha256=checkpoint['sha256'], checkpoint_step=FINAL_STEPS,
        initial_pair_id=ic['pair_id'], evaluation_seed=EVALUATION_SEED, initial_seed=INITIAL_SEED)
    for key, value in expected.items():
        _require(row.get(key) == value, 'Cached identity changed: ' + key)
    _require([row['start_r'], row['start_c']] == ic['start'] and row['start_heading'] == int(ic['heading']),
             'Cached initial state changed.')
    _require(rt.utils.array_hash(trace['priority_map']) == rec['sha256'], 'Cached map bytes changed.')
    n = len(trace['actions'])
    _require(trace['positions'].shape == (n + 1, 2) and trace['headings'].shape == (n + 1,) and
             trace['time_sec'].shape == (n + 1,) and trace['pre_action_masks'].shape == (n, 4) and
             trace['valid_action'].shape == (n,) and trace['invalid_action'].shape == (n,),
             'Cached trace shapes changed.')
    _require(n == int(row['steps']) == int(row['valid_move_count']) + int(row['invalid_action_count']) and
             int(np.sum(trace['invalid_action'])) == int(row['invalid_action_count']) and
             np.array_equal(trace['invalid_action'], ~trace['valid_action']), 'Cached attempt counts changed.')
    _near(trace['time_sec'][-1], row[T], 'Cached elapsed time changed.')
    if n:
        actions = trace['actions'].astype(int)
        _require(((0 <= actions) & (actions < 4)).all() and
                 trace['pre_action_masks'][np.arange(n), actions].all(), 'Cached masked actions invalid.')
        invalid = trace['invalid_action']
        _require(np.array_equal(trace['positions'][1:][invalid], trace['positions'][:-1][invalid]) and
                 np.array_equal(trace['headings'][1:][invalid], trace['headings'][:-1][invalid]),
                 'Cached invalid controls changed position/heading.')
    fixed = compute_fixed_cap_metrics(trace['priority_map'], trace['first_visit_time_sec'],
        row[T], row['max_steps'], row['time_turn_sec'])
    for key in (FIXED_LW, 'fixed_cap_tau_sec', 'fixed_cap_unvisited_priority_mass'):
        _near(row[key], fixed[key], 'Cached fixed-cap metric changed: ' + key)
    if bool(row['is_success']):
        _near(row[LW], fixed[FIXED_LW], 'Cached successful Lw changed.')
    else:
        _require(row[LW] is None and row['completion_time_sec'] is None,
                 'Cached failure acquired a complete-path metric.')


def _map_result(rt, job, cp, rec, base, identity, get_model):
    import numpy as np
    directory = base / 'maps' / hashlib.sha256(rec['map_id'].encode()).hexdigest()
    _require(not directory.is_symlink(), 'Symlink map output refused.')
    array = np.load(rec['path'], allow_pickle=False)
    _require(rt.utils.array_hash(array) == rec['sha256'], 'Input map changed: ' + rec['map_id'])
    cfg = rt.trainer.ExperimentEnvConfig(**job['spec']['environment'])
    ic = initial_condition(rt, rec, array, cfg)
    committed = directory / 'complete.json'
    files = ('raw_metrics.json', 'raw_trace.npz', 'raw_provenance.json')
    if committed.exists():
        receipt = _read(committed)
        _require(receipt.get('identity') == identity and set(receipt.get('files', {})) == set(files),
                 'Committed map cache belongs to another model/protocol.')
        for name, digest in receipt['files'].items():
            _require(_sha(directory / name) == digest, 'Committed output changed: ' + str(directory / name))
        row = _read(directory / 'raw_metrics.json')
        with np.load(directory / 'raw_trace.npz', allow_pickle=False) as archive:
            trace = {name: archive[name].copy() for name in archive.files}
        _check_cached(row, trace, job, rec, cp, ic, rt)
        return row, 'committed_raw_reused'
    row, trace = evaluate_one(rt, job, get_model(), rec, array, cp)
    _check_cached(row, trace, job, rec, cp, ic, rt)
    _save_npz(directory / 'raw_trace.npz', trace)
    _write(directory / 'raw_metrics.json', row)
    _write(directory / 'raw_provenance.json', dict(identity=identity,
        origin='own_final40m_native_fourway_cpu_masked_argmax', checkpoint=cp,
        train_seed=int(job['seed']), evaluation_seed=EVALUATION_SEED, initial_seed=INITIAL_SEED,
        raw_metrics_source='native_core.info(final=True)',
        additional_metric_source='native_core.first_visit_time with fixed Z=H*t_turn',
        initial_condition='recovered evaluation_ch4 / MAIN initial_condition; priority_mass repeat0',
        native_source_hashes=job['runtime_hashes'], optimizer_updates=0, refinement_applied=False))
    _write(committed, dict(identity=identity, map_id=rec['map_id'], map_sha256=rec['sha256'],
                          files={name: _sha(directory / name) for name in files}))
    return row, 'own_final40m_raw_inferred'


def _mean(values):
    values = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return math.fsum(values) / len(values) if values else None


def summarize(rows, job, split, checkpoint):
    groups = []
    for source in ['all'] + sorted({r['source'] for r in rows}):
        rr = rows if source == 'all' else [r for r in rows if r['source'] == source]
        success = [r for r in rr if bool(r['is_success'])]
        groups.append(dict(source=source, n_maps=len(rr), total_n=len(rr), n_success=len(success),
            success_n=len(success), success_pct=100 * len(success) / len(rr) if rr else None,
            time_mean_population='own_successful_maps', time_mean_n=len(success),
            raw_T_s=_mean(r['completion_time_sec'] for r in success),
            raw_Lw_s=_mean(r[LW] for r in success),
            coverage_pct_all=_mean(r['coverage_pct'] for r in rr),
            mean_fixed_cap_weighted_first_visit_latency_sec=_mean(r[FIXED_LW] for r in rr),
            mean_fixed_cap_normalized_weighted_latency=_mean(r['fixed_cap_normalized_weighted_latency'] for r in rr),
            mean_fixed_cap_completion_score_sec=_mean(r['fixed_cap_completion_score_sec'] for r in rr),
            mean_elapsed_prefix_time_sec_all=_mean(r['elapsed_prefix_time_sec'] for r in rr),
            mean_invalid_action_count_all=_mean(r['invalid_action_count'] for r in rr)))
    return dict(method=job['method'], label=LABELS[job['method']], train_seed=int(job['seed']),
        split=split, stage='Raw', checkpoint=checkpoint, groups=groups,
        note='T/Lw means use only this policy\'s successful maps, with that denominator stated. '
             'Failures retain their native prefix elapsed time and null complete-path Lw/T. '
             'The fixed-cap latency includes every selected map at Z=ceil(5N)*t_turn. '
             'Validation180 and Test1220 never share an evaluation table. No refinement or optimizer updates.')


def evaluate_job(job, training_result, split='test'):
    """Evaluate the job's own final 40M model on Test1220 OR Validation180.

    Required job fields match the staged trainer: job_dir, method, seed,
    snapshot, runtime_hashes, manifest, manifest_sha256, spec, settings,
    software and evaluation(seed=42, initial_seed=20260907).  CPU evaluation
    does not alter the original GPU training job or its receipt.
    """
    _require(split in ('test', 'validation'), 'Choose test or validation, never train/all.')
    spec, settings = _protocol(job, training_result)
    checkpoint = _checkpoint(job, training_result)
    rt, training_records, runtime_report = _native_runtime(job)
    manifest = Path(job['manifest']).resolve()
    _require(_sha(manifest) == job['manifest_sha256'], 'Frozen manifest changed.')
    records_all = rt.utils.load_manifest(manifest, 50, verify_files=False)
    _require(Counter((r.source, r.split) for r in records_all) == EXPECTED_COUNTS,
             'Expected Train900/Validation180/SyntheticTest720/OSMTest500 manifest.')
    chosen = [r for r in records_all if r.split == split]
    expected = 180 if split == 'validation' else 1220
    counts = Counter(r.source for r in chosen)
    _require(len(chosen) == expected and counts ==
             ({'synthetic': 180} if split == 'validation' else {'synthetic': 720, 'osm': 500}),
             'Wrong held-out split membership; do not infer split from file paths.')
    for field in ('map_id', 'path', 'sha256'):
        values = {getattr(r, field) for r in chosen}
        _require(len(values) == expected and
                 not values.intersection(getattr(r, field) for r in training_records),
                 'Duplicate/Train-overlapping evaluation ' + field)
    records = [dict(map_id=r.map_id, path=r.path, source=r.source, split=r.split,
                    pattern=r.pattern, tier=r.tier, sha256=r.sha256) for r in chosen]
    here = Path(__file__).resolve().parent
    code_names = ('controls_evaluation.py', 'controls_training.py', 'controls_continuation.py',
                  'provenance/original_evaluation_ch4.py',
                  'provenance/original_continuation_reference.py')
    _require(all((here / name).is_file() for name in code_names), 'Evaluation provenance source missing.')
    parameters = dict(version=VERSION, method=job['method'], train_seed=int(job['seed']),
        checkpoint=checkpoint, training_receipt_sha256=_digest(training_result),
        final_spec=spec, final_settings=settings, runtime_hashes=job['runtime_hashes'],
        runtime_verification=runtime_report, software=job['software'],
        manifest_sha256=job['manifest_sha256'], split=split,
        membership=[(r['map_id'], r['sha256'], r['source'], r['split']) for r in records],
        evaluation=dict(seed=EVALUATION_SEED, initial_seed=INITIAL_SEED, deterministic=True,
                        device='cpu', threads=int(job.get('eval_threads', settings.get('torch_threads', 4))),
                        stage='Raw', refinement=False, fixed_cap='Z=ceil(5N)*t_turn'),
        code_sha256={name: _sha(here / name) for name in code_names})
    identity = _digest(parameters)
    base = Path(job['job_dir']).resolve() / 'evaluation' / split
    _require(not base.is_symlink() and not base.parent.is_symlink(), 'Symlink evaluation directory refused.')
    rows, origins = [], Counter()
    model = None
    started = time.monotonic()

    def get_model():
        nonlocal model
        if model is None:
            model = _load_model(rt, job, checkpoint, settings)
        return model

    with _lock(base / '.evaluation.lock'):
        identity_file = base / 'identity.json'
        if identity_file.exists():
            _require(_read(identity_file).get('sha256') == identity,
                     'Existing evaluation identity changed; preserve it and use a new job directory.')
        else:
            _write(identity_file, dict(sha256=identity, parameters=parameters))
        try:
            for i, rec in enumerate(records, 1):
                row, origin = _map_result(rt, job, checkpoint, rec, base, identity, get_model)
                rows.append(row)
                origins[origin] += 1
                progress = dict(method=job['method'], train_seed=int(job['seed']), split=split,
                    completed=i, expected=expected, success=sum(bool(r['is_success']) for r in rows),
                    cache_origins=dict(origins), last_map=rec['map_id'],
                    elapsed_sec=time.monotonic() - started, optimizer_updates=0, refinement_applied=False)
                _write(base / 'progress.json', progress)
                if i == 1 or i % 25 == 0 or i == expected:
                    _csv_write(base / 'raw_per_map.csv', rows)
                    print(f'[EVAL RAW] {job["method"]} seed{job["seed"]} {split} {i}/{expected}; '
                          f'success={progress["success"]}; elapsed={progress["elapsed_sec"]:.1f}s', flush=True)
            _require(len(rows) == len({r['map_id'] for r in rows}) == expected,
                     'Incomplete or duplicate evaluation output.')
            _require(_sha(checkpoint['path']) == checkpoint['sha256'], 'Checkpoint changed during evaluation.')
            _require(_sha(manifest) == job['manifest_sha256'], 'Manifest changed during evaluation.')
            _write(base / 'raw_per_map.json', rows)
            summary = summarize(rows, job, split, checkpoint)
            _write(base / 'summary.json', summary)
            _csv_write(base / 'summary.csv', summary['groups'])
            files = ('raw_per_map.csv', 'raw_per_map.json', 'summary.json', 'summary.csv', 'identity.json')
            result = dict(state='completed', identity=identity, method=job['method'], seed=int(job['seed']),
                split=split, n_maps=len(rows), checkpoint=checkpoint, output_dir=str(base),
                files={name: _sha(base / name) for name in files}, optimizer_updates=0,
                refinement_applied=False, cache_origins=dict(origins))
            _write(base / 'complete.json', result)
            return result
        finally:
            model = None
