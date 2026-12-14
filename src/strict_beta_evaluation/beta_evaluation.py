"""Read-only native Strict beta0/beta1 exact40M CPU evaluation.

No trainer entry point, training map array, refinement, checkpoint selection or
optimizer update is invoked. A separately scoped beta0.5 reference gate uses
the same evaluator with an explicit fixed map subset. Each job needs a fresh
worker process. Original torch_threads is retained; GPU visibility is empty.
"""
from __future__ import annotations
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
import csv, hashlib, importlib, importlib.metadata, io, json, math, os, random, sys, time, zipfile
from pathlib import Path
from types import SimpleNamespace

VERSION = 'strict_beta_exact40m_native_raw_cpu_v1'
FINAL_STEPS = 40_001_536
EVALUATION_SEED = 42
INITIAL_SEED = 20260907
T = 'mission_time_sec'
LW = 'priority_weighted_first_visit_latency_sec'
FIXED_LW = 'fixed_cap_weighted_first_visit_latency_sec'
ATOL = 2e-6
EXPECTED_COUNTS = Counter({('synthetic','validation'):180,
                           ('synthetic','test'):720, ('osm','test'):500})
NATIVE_FILES = ('coverage_core.py','core_ch4.py','core_ch4_bounded_b6.py','full_v2_utils.py',
                'c3nt_cost_sweep_generated_core.py','nrg1_c3nt_cost5_features.py')
PACKAGES = ('numpy','torch','gymnasium','stable-baselines3','sb3-contrib')
MOVES = ((-1,0),(0,1),(1,0),(0,-1))

# Helpers below retain the already reviewed controls evaluator conventions for
# atomic outputs, initialization, fixed-cap metrics and CPU masked argmax.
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


def _mean(values):
    values = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return math.fsum(values) / len(values) if values else None


def force_cpu():
    """Hide CUDA before importing Torch; reject a previously initialized GPU."""
    existing = sys.modules.get('torch')
    if existing is not None:
        _require(not existing.cuda.is_initialized(), 'A fresh CPU worker is required; CUDA was initialized.')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    sys.dont_write_bytecode = True
    _require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CUDA visibility could not be disabled.')


def validate_environment(spec, beta):
    _require(type(beta) in (int, float) and float(beta) in (0., .5, 1.), 'Only registered beta0/.5/1 is supported.')
    _require(spec.get('algorithm') == 'ppo' and spec.get('seed') == 42, 'Expected original PPO seed42.')
    _near(spec.get('beta'), beta, 'Specification beta differs.')
    env = spec.get('environment', {})
    for name, value in dict(mask_mode='progress', initialization='priority_mass',
            invalid_time_rule='straight_control_interval', invalid_heading_rule='preserve',
            paper_mode='none').items():
        _require(env.get(name) == value, 'Wrong Strict environment: ' + name)
    for name, value in dict(grid_size=50, detour_budget_max=6, step_budget_factor=5,
            tradeoff_beta=beta, cell_size_m=16, v_straight=11.462, v_turn=5.67,
            history_alpha=.96, invalid_action_penalty=1, coverage_reward_scale=0,
            objective_cost_scale=0, success_terminal_reward=0, failure_terminal_penalty=0).items():
        _near(env.get(name), value, 'Environment differs: ' + name)
    _require(spec.get('mask') == 'progress' and spec.get('budget_observation') is True,
             'Expected native Strict progress and unchanged budget observation schema.')
    _require(spec.get('mission_time_observation') is False and
             spec.get('remaining_step_observation') is False, 'Clock/step inputs are not permitted.')
    reward = spec.get('reward_definition', {})
    for name, value in dict(cost_multiplier=11, success_terminal=2, failure_terminal=0).items():
        _near(reward.get(name), value, 'Original COST11 reward differs: ' + name)
    _require(reward.get('first_visit') == 'delta_new_active_count / active_cell_count',
             'First-visit reward changed.')
    return dict(env)


def _unique_json(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, 'Duplicate key in checkpoint JSON: ' + str(key))
        result[key] = value
    return result


def inspect_checkpoint(path, model):
    """Hash registered bytes and inspect ordinary JSON before deserialization."""
    path = Path(path).resolve()
    _require(path.is_file(), 'Checkpoint missing: ' + str(path))
    expected = model['checkpoint_sha256']
    _require(_sha(path) == expected, 'Checkpoint SHA differs from the registered exact40M model.')
    before = path.stat()
    with zipfile.ZipFile(path) as archive:
        data_entries = [x for x in archive.infolist() if x.filename == 'data']
        _require(len(data_entries) == 1 and data_entries[0].file_size < 32_000_000,
                 'Missing, duplicate or oversized checkpoint data JSON.')
        data = json.loads(archive.read(data_entries[0]).decode('utf-8'), object_pairs_hook=_unique_json)
    after = path.stat()
    _require((before.st_size, before.st_mtime_ns, before.st_ino) ==
             (after.st_size, after.st_mtime_ns, after.st_ino), 'Checkpoint changed during inspection.')
    _require(type(data.get('num_timesteps')) is int and data['num_timesteps'] == FINAL_STEPS and
             type(data.get('seed')) is int and data['seed'] == 42, 'Wrong saved step or training seed.')
    expected_scalars = model['expected_scalars']
    _require(expected_scalars.get('num_timesteps') == FINAL_STEPS and expected_scalars.get('seed') == 42,
             'Model registry has the wrong final-step/seed contract.')
    for key, value in expected_scalars.items():
        _require(key in data and isinstance(data[key], (str, int, float, bool, type(None))),
                 'Required checkpoint field is absent or serialized: ' + key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            _near(data[key], value, 'Saved checkpoint scalar differs: ' + key, atol=1e-12)
        else:
            _require(data[key] == value, 'Saved checkpoint scalar differs: ' + key)
    source_sha = model['lineage']['source_sha256']
    _require(data.get('strict50m_source_sha256') == source_sha,
             'Saved Strict50M source identity differs from this beta model.')
    return dict(path=str(path), sha256=expected, num_timesteps=FINAL_STEPS, seed=42,
                strict50m_source_sha256=source_sha,
                inspected_scalars={k: data[k] for k in expected_scalars},
                inspected_as='ordinary ZIP data JSON; no serialized field decoded')


def load_manifest(manifest, data_root, expected_sha, split):
    """Inspect the authenticated held-out1400 manifest; no training-data read."""
    _require(split in ('test', 'validation'), 'Choose test or validation; never train/all.')
    manifest = Path(manifest).resolve()
    _require(_sha(manifest) == expected_sha, 'Bundled held-out manifest SHA changed.')
    with manifest.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        required = {'map_id', 'path', 'source', 'pattern', 'tier', 'split', 'sha256'}
        _require(required <= set(reader.fieldnames or ()), 'Manifest columns missing.')
        all_records = list(reader)
    _require(Counter((r['source'], r['split']) for r in all_records) == EXPECTED_COUNTS,
             'Expected Validation180/SyntheticTest720/OSMTest500 held-out manifest.')
    for key in ('map_id', 'path', 'sha256'):
        values = [r[key] for r in all_records]
        _require(all(values) and len(set(values)) == len(values), 'Duplicate/cross-split identity: ' + key)
    for part, per_stratum in (('validation', 2), ('test', 8)):
        synthetic = [r for r in all_records if r['source'] == 'synthetic' and r['split'] == part]
        counts = Counter((r['pattern'], r['tier']) for r in synthetic)
        _require(len(counts) == 90 and set(counts.values()) == {per_stratum} and
                 len({r['pattern'] for r in synthetic}) == 18 and
                 len({r['tier'] for r in synthetic}) == 5, 'Synthetic strata changed: ' + part)
    # In the recovered manifest map_id is the exact dataset-relative path; all
    # original absolute paths have that suffix. Rebase only via explicit root,
    # never search paths or infer split from the literal test/ directory name.
    data_root = Path(data_root).resolve()
    _require(data_root.is_dir(), 'Explicit data root is missing.')
    chosen = []
    for row in all_records:
        if row['split'] != split:
            continue
        rec = dict(row)
        relative = Path(rec['map_id'])
        _require(not relative.is_absolute() and '..' not in relative.parts and
                 rec['path'].endswith('/' + relative.as_posix()), 'Recorded map path/ID binding changed.')
        rec['recorded_original_path'] = rec['path']
        path = (data_root / relative).resolve()
        _require(path.is_relative_to(data_root), 'Evaluation map lies outside explicit data root: ' + str(path))
        _require(path.is_file() and path.suffix == '.npy', 'Selected evaluation map missing: ' + str(path))
        _require(len(rec['sha256']) == 64 and all(c in '0123456789abcdef' for c in rec['sha256']),
                 'Invalid normalized-array hash.')
        rec['path'] = str(path)
        chosen.append(rec)
    _require(len({r['path'] for r in chosen}) == len(chosen), 'Resolved evaluation map paths alias.')
    chosen.sort(key=lambda r: (r['split'], r['source'], r['pattern'], r['tier'], r['map_id']))
    return chosen


def _registered(job):
    reference, model = job['reference'], job['model']
    matches = [m for m in reference['models'] if m['id'] == model['id']]
    _require(len(matches) == 1 and _digest(matches[0]) == _digest(model),
             'Job model differs from the frozen model reference.')
    _require(model.get('train_seed') == 42 and model.get('family') == 'strict' and model.get('effective_B') == 0,
             'Only registered Strict seed42/effective B0 models are allowed.')
    protocol = reference['protocol']
    for name, value in dict(device='cpu', training_seed=42, evaluation_seed=EVALUATION_SEED,
            initial_seed=INITIAL_SEED, initial_repeat=0, initialization='priority_mass',
            mask_mode='progress', effective_B=0, config_budget_capacity=6,
            checkpoint_actual_steps=FINAL_STEPS, refinement_applied=False, optimizer_updates=0).items():
        _require(protocol.get(name) == value, 'Reference execution protocol differs: ' + name)
    validate_environment(model['run_spec'], model['beta'])
    _require(model['lineage']['checkpoint_saved_source_hash_attribute'] == 'strict50m_source_sha256' and
             model['lineage']['source_sha256'] == model['lineage']['expected_checkpoint_saved_source_hash'] ==
             model['run_spec']['strict50m']['source_sha256'], 'Beta-specific continuation lineage is inconsistent.')
    settings = model['training_settings']
    _require(type(settings.get('torch_threads')) is int and settings['torch_threads'] > 0,
             'Recorded original torch_threads is required; no inferred default.')
    _require(settings['torch_threads'] == protocol['torch_threads'], 'Original CPU thread contract differs.')
    _require(settings.get('num_envs') == 8, 'Wrong original vector environment count.')
    for name, value in dict(n_steps=1024, batch_size=2048, n_epochs=4, gamma=1.,
            gae_lambda=.95, ent_coef=.0005, vf_coef=.5, max_grad_norm=.5,
            target_kl=.02, clip_range=.2).items():
        _near(settings['ppo'].get(name), value, 'PPO setting differs: ' + name)
    return reference, model


def _verify_runtime(job):
    directory = Path(job['runtime_dir']).resolve()
    files = job['reference']['runtime']['files']
    _require(set(NATIVE_FILES) <= set(files), 'Native runtime hash list incomplete.')
    for name, expected in files.items():
        _require(Path(name).name == name and name.endswith('.py'), 'Unsafe runtime filename.')
        path = directory / name
        _require(path.is_file() and _sha(path) == expected, 'Native runtime missing/changed: ' + name)
    return directory


def _software(model, reference):
    expected = model.get('software') or reference.get('software')
    _require(isinstance(expected, dict), 'Original software versions must be explicitly registered.')
    actual = {}
    for name in PACKAGES:
        _require(name in expected, 'Missing original software version: ' + name)
        actual[name] = importlib.metadata.version(name)
        _require(actual[name] == expected[name], 'Original package version required: ' + name +
                 '; expected ' + str(expected[name]) + ', actual ' + actual[name])
    return actual


def _validate_array(array, record):
    import numpy as np
    a = np.asarray(array)
    _require(a.shape == (50, 50) and np.issubdtype(a.dtype, np.number) and
             np.isfinite(a).all() and np.equal(a, np.rint(a)).all() and
             ((0 <= a) & (a <= 5)).all() and int((a > 0).sum()) >= 1,
             'Invalid original 50x50 priority map: ' + record['map_id'])
    normalized = np.ascontiguousarray(a, dtype=np.uint8)
    digest = hashlib.sha256(np.asarray(a.shape, dtype='<i8').tobytes() + normalized.tobytes()).hexdigest()
    _require(digest == record['sha256'], 'Map normalized-array SHA changed: ' + record['map_id'])
    return normalized


def check_job(job, split='test'):
    """Read-only preflight: no Torch model, optimizer, training map or output write."""
    force_cpu()
    reference, model = _registered(job)
    runtime = _verify_runtime(job)
    checkpoint = inspect_checkpoint(job['checkpoint_path'], model)
    manifest_hash = reference['manifest']['bundled_sha256']
    records = load_manifest(job['manifest_path'], job['data_root'], manifest_hash, split)
    versions = _software(model, reference)
    originals = _initial_reference(job)
    import numpy as np
    for rec in records:
        _validate_array(np.load(rec['path'], allow_pickle=False), rec)
        _require(rec['map_id'] in originals and originals[rec['map_id']]['map_sha256'] == rec['sha256'] and
                 originals[rec['map_id']]['split'].lower() == rec['split'] and
                 originals[rec['map_id']]['source'] == rec['source'], 'Manifest/reference identity differs.')
    _require(not Path(job['output_dir']).is_symlink(), 'Symlink output directory refused.')
    output = Path(job['output_dir']).resolve()
    protected = [Path(checkpoint['path']), Path(job['manifest_path']).resolve(), runtime]
    protected += [Path(r['path']) for r in records]
    _require(all(p != output and not p.is_relative_to(output) for p in protected),
             'Output would contain or replace an input file/tree.')
    _require(not output.is_relative_to(Path(checkpoint['path']).parent) and
             not output.is_relative_to(runtime), 'Output must be separate from checkpoint/runtime.')
    return dict(state='verified', model_id=model['id'], beta=model['beta'], split=split,
                checkpoint=checkpoint, manifest_sha256=manifest_hash,
                historical_full_manifest_sha256=reference['manifest']['full_manifest_sha256'],
                selected_maps=len(records), source_counts=dict(Counter(r['source'] for r in records)),
                software=versions, torch_threads=model['training_settings']['torch_threads'],
                device='cpu', cuda_visible_devices='', optimizer_updates=0,
                training_arrays_opened=0, refinement_applied=False)


def _load_runtime(job):
    directory = _verify_runtime(job)
    for name in (Path(n).stem for n in job['reference']['runtime']['files']):
        _require(name not in sys.modules, 'Native module already imported; use a fresh worker: ' + name)
    sys.path.insert(0, str(directory))
    importlib.invalidate_caches()
    modules = {}
    try:
        for filename in NATIVE_FILES:
            name = Path(filename).stem
            module = importlib.import_module(name)
            _require(Path(module.__file__).resolve() == directory / filename, 'Native import escaped runtime.')
            modules[name] = module
    finally:
        sys.path.remove(str(directory))
    core = modules['c3nt_cost_sweep_generated_core']
    _require(core.VERSION == job['reference']['runtime']['native_version'], 'Wrong native Strict adapter.')
    _near(core.COST_MULTIPLIER, 11, 'Wrong native COST11.')
    _near(core.NORMALIZATION_STEP_FACTOR, 5, 'Wrong native H normalization.')
    bounded = modules['core_ch4_bounded_b6']
    config = bounded.ExperimentEnvConfig(**job['model']['run_spec']['environment'])
    _near(config.tradeoff_beta, job['model']['beta'], 'Runtime config beta differs.')
    _require(config.mask_mode == 'progress' and config.detour_budget_max == 6,
             'Runtime must keep Strict progress with original B6 schema/effective B0.')
    _require(tuple(modules['coverage_core'].MOVES) == MOVES, 'Movement frame changed.')
    return SimpleNamespace(cfg=config, factory=core.wrap_factory(bounded.make_core), core=core,
        initial=modules['core_ch4'], bounded=bounded, utils=modules['full_v2_utils'],
        features=modules['nrg1_c3nt_cost5_features'], modules=modules)


def _load_model(rt, job, checkpoint):
    force_cpu()
    import numpy as np
    import torch
    from sb3_contrib import MaskablePPO
    entry = job['model']
    torch.set_num_threads(entry['training_settings']['torch_threads'])
    random.seed(EVALUATION_SEED)
    np.random.seed(EVALUATION_SEED)
    torch.manual_seed(EVALUATION_SEED)
    _require(_sha(checkpoint['path']) == checkpoint['sha256'], 'Checkpoint changed before CPU load.')
    directory = Path(job['runtime_dir']).resolve()
    sys.path.insert(0, str(directory))
    try:
        # Original MAIN/test8 loader: registered feature classes are importable.
        # No invented __main__ aliases, replacement policy kwargs or model patch.
        model = MaskablePPO.load(checkpoint['path'], device='cpu')
        for module in list(sys.modules.values()):
            path = getattr(module, '__file__', None)
            if path and Path(path).suffix == '.py' and Path(path).resolve().parent == directory:
                name = Path(path).name
                _require(name in job['reference']['runtime']['files'] and
                         _sha(path) == job['reference']['runtime']['files'][name],
                         'Checkpoint imported unregistered native code: ' + name)
    finally:
        sys.path.remove(str(directory))
    _require(str(model.device) == 'cpu' and all(p.device.type == 'cpu' for p in model.policy.parameters()),
             'A loaded parameter escaped CPU.')
    for name, value in entry['expected_scalars'].items():
        if name in ('num_timesteps', 'seed', 'n_envs', 'n_steps', 'batch_size', 'n_epochs',
                    'gamma', 'gae_lambda', 'ent_coef', 'vf_coef', 'max_grad_norm', 'target_kl', '_n_updates'):
            _near(getattr(model, name, None), value, 'Loaded model identity/setting differs: ' + name)
    _require(getattr(model, 'strict50m_source_sha256', None) == entry['lineage']['source_sha256'],
             'Loaded beta-specific Strict50M source identity differs.')
    _near(rt.cfg.tradeoff_beta, entry['beta'], 'Actual native environment beta differs.')
    rt.core.audit_model(model)
    rt.features.audit_cnn3_model(model)
    model.policy.set_training_mode(False)
    _require(torch.get_num_threads() == entry['training_settings']['torch_threads'] and
             os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU execution contract changed.')
    return model


def _initial_reference(job):
    contract = job['reference']['initial_conditions']
    package = Path(job.get('package_dir', Path(__file__).resolve().parent)).resolve()
    path = package / contract['bundled_path']
    _require(path.resolve().is_relative_to(package) and _sha(path) == contract['sha256'],
             'Bundled main initial-condition reference changed.')
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    _require(len(rows) == 1400 and len({r['map_id'] for r in rows}) == 1400,
             'Expected 1400 unique held-out initial-condition records.')
    _require(Counter((r['source'], r['split'].lower()) for r in rows) ==
             {('synthetic', 'validation'):180, ('synthetic', 'test'):720, ('osm', 'test'):500},
             'Initial-condition reference mixes or omits held-out splits.')
    originals = [m for m in job['reference']['models'] if float(m['beta']) == .5]
    _require(len(originals) == 1, 'Original beta0.5 initial-state reference is not uniquely registered.')
    for row in rows:
        _require(int(row['evaluation_seed']) == EVALUATION_SEED and int(row['initial_seed']) == INITIAL_SEED,
                 'Reference initialization/evaluation seeds changed.')
        _require(row['checkpoint_sha256'] == originals[0]['checkpoint_sha256'] and
                 int(row['checkpoint_step']) == FINAL_STEPS, 'Original initial-state source checkpoint differs.')
    return {r['map_id']: r for r in rows}


def _check_initial(rec, ic, expected):
    _require(rec['map_id'] in expected, 'Map lacks original main initial-condition record.')
    row = expected[rec['map_id']]
    for key, value in [('map_sha256', rec['sha256']), ('source', rec['source']),
                       ('initial_pair_id', ic['pair_id'])]:
        _require(row[key] == value, 'Original main map/initial condition differs: ' + key)
    _require(row['split'].lower() == rec['split'] and
             [int(row['start_r']), int(row['start_c'])] == ic['start'] and
             int(row['start_heading']) == int(ic['heading']), 'Original main starting state differs.')


def evaluate_one(rt, job, model, rec, array, checkpoint):
    import numpy as np
    entry = job['model']
    ic = initial_condition(rt, rec, array, rt.cfg)
    core = rt.factory(rt.cfg)
    obs, _ = core.reset(array, start=tuple(ic['start']), heading=int(ic['heading']),
                       seed=EVALUATION_SEED, map_name=rec['map_id'])
    _near(core.config.tradeoff_beta, entry['beta'], 'Instantiated environment beta differs.')
    _require(core.config.mask_mode == 'progress' and int(core.detour_budget) == 0 and
             core.max_steps == math.ceil(5 * core.target_cells_count), 'Wrong Strict B0 or H5 state.')
    actions, masks, boundaries, stricts, probs, rewards, entropy, budgets = [], [], [], [], [], [], [], []
    positions, headings, times = [list(core.drone_pos)], [int(core.heading)], [float(core.elapsed_time_sec)]
    if core.complete_at_reset:
        _, _, terminated, truncated, _ = core.step(0)
        _require(terminated and not truncated and core.steps == 0, 'Singleton acknowledgement changed.')
    while not core._done:
        mask = np.asarray(core.action_masks(), bool).copy()
        boundary, strict = rt.core.reference_masks(core)
        boundary, strict = np.asarray(boundary, bool), np.asarray(strict, bool)
        _require(mask.shape == (4,) and mask.any() and np.array_equal(mask, strict) and
                 not (mask & ~boundary).any() and int(core.detour_budget) == 0,
                 'Native Strict action mask/effective budget changed.')
        action, probability = _policy_action(model, obs, mask)
        before_position, before_heading = tuple(core.drone_pos), int(core.heading)
        before_time = float(core.elapsed_time_sec)
        obs, reward, terminated, truncated, _ = core.step(action)
        dr, dc = MOVES[action]
        _require(tuple(core.drone_pos) == (before_position[0] + dr, before_position[1] + dc) and
                 int(core.heading) == action and int(core.invalid_action_count) == 0,
                 'Strict native movement/heading/invalid semantics changed.')
        _near(core.elapsed_time_sec - before_time,
              core.time_straight_sec if action == before_heading else core.time_turn_sec,
              'Native movement time changed.')
        _require(int(core.detour_budget) == 0 and not (terminated and truncated) and
                 bool(core._done) == bool(terminated or truncated), 'Native B0/stopping state changed.')
        actions.append(action); masks.append(mask); boundaries.append(boundary); stricts.append(strict)
        probs.append(probability); rewards.append(float(reward)); budgets.append(0)
        positive = probability[probability > 0]
        entropy.append(-float(np.sum(positive * np.log(positive))))
        positions.append(list(core.drone_pos)); headings.append(int(core.heading)); times.append(float(core.elapsed_time_sec))
        _require(len(actions) == int(core.steps) <= int(core.max_steps), 'Attempt count/horizon changed.')
    core.assert_consistent()
    row = dict(core.info(final=True))
    success = core.covered_cells_count == core.target_cells_count
    _require(bool(row['is_success']) == success and (success or core.steps == core.max_steps),
             'Incomplete result stopped before native cap, or success count differs.')
    _require(core.invalid_action_count == 0 and core.valid_move_count == len(actions),
             'Invalid/nonmovement action in Strict evaluation.')
    fixed = compute_fixed_cap_metrics(core.weight_map, core.first_visit_time,
                                     core.elapsed_time_sec, core.max_steps, core.time_turn_sec)
    native_censored = (fixed['fixed_cap_visited_weighted_time_sum'] +
                       fixed['fixed_cap_unvisited_priority_mass'] * core.elapsed_time_sec) / fixed['fixed_cap_total_priority_mass']
    _near(row['censored_weighted_waiting_time_sec'], native_censored, 'Native prefix-censored latency differs.')
    if success:
        _near(row[LW], fixed[FIXED_LW], 'Complete-path Lw differs from native first visits.')
    else:
        _require(row.get(LW) is None or not math.isfinite(float(row[LW])), 'Failure acquired complete-path Lw.')
    row[LW] = float(row[LW]) if success else None
    row.update(fixed)
    row.update(map_id=rec['map_id'], map_sha256=rec['sha256'], source=rec['source'], split=rec['split'],
        pattern=rec['pattern'], tier=rec['tier'], method=entry['id'], family='strict', model=entry['id'],
        label='Strict beta=' + str(entry['beta']), beta=float(entry['beta']), native_reward_beta=float(core.config.tradeoff_beta),
        effective_B=0, mask_mode='progress', train_seed=42, evaluation_seed=EVALUATION_SEED, initial_seed=INITIAL_SEED,
        raw_or_refined='Raw', stage='raw_stage1_no_connection_refinement', deterministic=True, evaluation_device='cpu',
        torch_threads=entry['training_settings']['torch_threads'], initial_pair_id=ic['pair_id'],
        start_r=int(ic['start'][0]), start_c=int(ic['start'][1]), start_heading=int(ic['heading']),
        checkpoint_step=checkpoint['num_timesteps'], checkpoint_sha256=checkpoint['sha256'],
        strict50m_source_sha256=checkpoint['strict50m_source_sha256'],
        completion_time_sec=float(core.elapsed_time_sec) if success else None,
        raw_T_sec=float(core.elapsed_time_sec) if success else None, raw_Lw_sec=row[LW],
        elapsed_prefix_time_sec=float(core.elapsed_time_sec), is_success=int(success),
        refinement_applied=False, optimizer_updates=0,
        mask_cardinality_mean=float(np.asarray(masks).sum(axis=1).mean()) if actions else None,
        forced_action_ratio=float(np.mean(np.asarray(masks).sum(axis=1) == 1)) if actions else None,
        masked_entropy_mean=float(np.mean(entropy)) if actions else None)
    trace = dict(actions=np.asarray(actions, np.int8), positions=np.asarray(positions, np.int16).reshape(-1,2),
        headings=np.asarray(headings, np.int8), heading_before=np.asarray(headings[:-1], np.int8),
        time_sec=np.asarray(times, np.float64), pre_action_masks=np.asarray(masks, bool).reshape(-1,4),
        boundary_masks=np.asarray(boundaries, bool).reshape(-1,4), strict_masks=np.asarray(stricts, bool).reshape(-1,4),
        budget_before=np.asarray(budgets, np.int8), valid_action=np.ones(len(actions), bool),
        invalid_action=np.zeros(len(actions), bool), probabilities=np.asarray(probs, np.float32).reshape(-1,4),
        rewards=np.asarray(rewards, np.float64), entropy=np.asarray(entropy, np.float64),
        priority_map=np.asarray(array).copy(), covered_map=np.asarray(core.covered_map, bool).copy(),
        first_visit_time_sec=np.asarray(core.first_visit_time, np.float64).copy(),
        first_visit_step=np.asarray(core.first_visit_step, np.int64).copy())
    return _safe(row), trace


def _check_cached(row, trace, job, rec, checkpoint, ic, rt):
    import numpy as np
    expected = dict(map_id=rec['map_id'], map_sha256=rec['sha256'], source=rec['source'], split=rec['split'],
        method=job['model']['id'], beta=float(job['model']['beta']), native_reward_beta=float(job['model']['beta']),
        train_seed=42, checkpoint_sha256=checkpoint['sha256'], checkpoint_step=FINAL_STEPS,
        initial_pair_id=ic['pair_id'], evaluation_seed=EVALUATION_SEED, initial_seed=INITIAL_SEED,
        effective_B=0, mask_mode='progress', raw_or_refined='Raw', refinement_applied=False)
    for key, value in expected.items():
        _require(row.get(key) == value, 'Cached identity changed: ' + key)
    _require([row['start_r'], row['start_c']] == ic['start'] and row['start_heading'] == ic['heading'],
             'Cached starting state changed.')
    _require(rt.utils.array_hash(trace['priority_map']) == rec['sha256'], 'Cached priority map changed.')
    n = len(trace['actions'])
    _require(trace['positions'].shape == (n+1,2) and trace['headings'].shape == (n+1,) and
             trace['time_sec'].shape == (n+1,) and trace['pre_action_masks'].shape == (n,4) and
             trace['strict_masks'].shape == (n,4) and trace['budget_before'].shape == (n,), 'Cached trace shape changed.')
    _require(n == int(row['steps']) == int(row['valid_move_count']) and int(row['invalid_action_count']) == 0 and
             not np.asarray(trace['invalid_action']).any() and np.asarray(trace['valid_action']).all() and
             not np.asarray(trace['budget_before']).any(), 'Cached Strict movement/budget counters changed.')
    _near(trace['time_sec'][-1], row[T], 'Cached elapsed time changed.')
    if n:
        actions = trace['actions'].astype(int)
        _require(((0 <= actions) & (actions < 4)).all() and
                 trace['pre_action_masks'][np.arange(n), actions].all() and
                 np.array_equal(trace['pre_action_masks'], trace['strict_masks']), 'Cached masks/actions changed.')
        _require(np.array_equal(np.diff(trace['positions'], axis=0), np.asarray(MOVES)[actions]) and
                 np.array_equal(trace['headings'][1:], actions), 'Cached route geometry/heading changed.')
    fixed = compute_fixed_cap_metrics(trace['priority_map'], trace['first_visit_time_sec'],
                                     row[T], row['max_steps'], row['time_turn_sec'])
    for key in (FIXED_LW, 'fixed_cap_tau_sec', 'fixed_cap_unvisited_priority_mass', 'fixed_cap_completion_score_sec'):
        _near(row[key], fixed[key], 'Cached fixed-cap metric differs: ' + key)
    if bool(row['is_success']):
        _near(row[LW], fixed[FIXED_LW], 'Cached complete-path Lw differs.')
    else:
        _require(row[LW] is None and row['completion_time_sec'] is None and n == int(row['max_steps']),
                 'Cached failure was relabeled as completed.')


def _map_result(rt, job, checkpoint, rec, base, identity, get_model, initials):
    import numpy as np
    array = _validate_array(np.load(rec['path'], allow_pickle=False), rec)
    ic = initial_condition(rt, rec, array, rt.cfg)
    _check_initial(rec, ic, initials)
    directory = base / 'maps' / hashlib.sha256(rec['map_id'].encode()).hexdigest()
    _require(not directory.is_symlink(), 'Symlink map output refused.')
    receipt_path = directory / 'complete.json'
    names = ('raw_metrics.json', 'raw_trace.npz', 'raw_provenance.json')
    if receipt_path.exists():
        receipt = _read(receipt_path)
        _require(receipt.get('identity') == identity and set(receipt.get('files', {})) == set(names),
                 'Committed cache belongs to a different model/split/protocol.')
        for name in names:
            _require(_sha(directory/name) == receipt['files'][name], 'Committed cached file changed: ' + name)
        row = _read(directory/'raw_metrics.json')
        with np.load(directory/'raw_trace.npz', allow_pickle=False) as stored:
            trace = {name: stored[name].copy() for name in stored.files}
        _check_cached(row, trace, job, rec, checkpoint, ic, rt)
        return row, 'committed_raw_reused'
    row, trace = evaluate_one(rt, job, get_model(), rec, array, checkpoint)
    _check_cached(row, trace, job, rec, checkpoint, ic, rt)
    _save_npz(directory/'raw_trace.npz', trace)
    _write(directory/'raw_metrics.json', row)
    _write(directory/'raw_provenance.json', dict(identity=identity, origin='registered_exact40m_native_cpu_argmax',
        checkpoint=checkpoint, model_id=job['model']['id'], beta=job['model']['beta'],
        evaluation_seed=EVALUATION_SEED, initial_seed=INITIAL_SEED, effective_B=0,
        native_source_hashes=job['reference']['runtime']['files'],
        raw_metrics_source='unchanged_native_core.info(final=True)',
        fixed_cap_source='native first_visit_time with Z=H*t_turn',
        optimizer_updates=0, refinement_applied=False))
    _write(receipt_path, dict(identity=identity, map_id=rec['map_id'], map_sha256=rec['sha256'],
                             files={name:_sha(directory/name) for name in names}))
    return row, 'registered_exact40m_raw_inferred'


def summarize(rows, job, split, checkpoint):
    groups = []
    for domain in ['all'] + sorted({r['source'] for r in rows}):
        rr = rows if domain == 'all' else [r for r in rows if r['source'] == domain]
        successful = [r for r in rr if bool(r['is_success'])]
        groups.append(dict(source=domain, n_maps=len(rr), n_success=len(successful),
            success_pct=100*len(successful)/len(rr), time_mean_population='own_successful_maps',
            time_mean_n=len(successful), raw_T_s=_mean(r[T] for r in successful),
            raw_Lw_s=_mean(r[LW] for r in successful), coverage_pct_all=_mean(r['coverage_pct'] for r in rr),
            mean_fixed_cap_weighted_first_visit_latency_sec=_mean(r[FIXED_LW] for r in rr),
            mean_fixed_cap_completion_score_sec=_mean(r['fixed_cap_completion_score_sec'] for r in rr),
            mean_elapsed_prefix_time_sec_all=_mean(r[T] for r in rr),
            invalid_action_count_all=sum(int(r['invalid_action_count']) for r in rr)))
    return dict(model_id=job['model']['id'], beta=job['model']['beta'], train_seed=42, split=split,
        stage='Raw', checkpoint=checkpoint, groups=groups,
        note='Complete-path T/Lw are conditional on this model completing the map. All-map fixed-cap scores retain failures. '
             'Validation180 and Test1220 are separate. These are existing seed42 beta models with recorded historical training lineage.')


def evaluate_job(job, split='test', map_ids=None):
    """Evaluate an exact registered model in a fresh, CPU-only process.

    job fields: reference, model, checkpoint_path, manifest_path, data_root,
    runtime_dir, output_dir (the split folder itself), optional package_dir.
    A beta0.5 call requires exactly the registered smoke map IDs; beta0/1 use
    all1220 Test or all180 Validation maps. No model selection is performed.
    """
    job = dict(job)
    preflight = check_job(job, split)
    reference, entry = job['reference'], job['model']
    all_records = load_manifest(job['manifest_path'], job['data_root'],
                                reference['manifest']['bundled_sha256'], split)
    if float(entry['beta']) == .5:
        expected_ids = reference['smoke_reference']['map_ids']
        _require(split == 'test' and map_ids is not None and list(map_ids) == list(expected_ids) and
                 len(set(map_ids)) == len(map_ids) > 0,
                 'Beta0.5 is only the fixed reference gate, not a new performance experiment.')
        by_id = {r['map_id']:r for r in all_records}
        _require(set(map_ids) <= set(by_id), 'Reference gate contains a non-Test map.')
        records = [by_id[mid] for mid in map_ids]
        scope = 'reference_gate'
    else:
        _require(map_ids is None, 'Beta0/1 require complete held-out split; subsets are not allowed.')
        records = all_records
        scope = 'full_split'
    expected_n = len(records)
    job['_scope'] = scope
    rt = _load_runtime(job)
    originals = _initial_reference(job)
    checkpoint = preflight['checkpoint']
    parameters = dict(version=VERSION, model_id=entry['id'], beta=entry['beta'], checkpoint=checkpoint,
        model_reference_digest=_digest(reference), run_spec=entry['run_spec'], training_settings=entry['training_settings'],
        runtime_files=reference['runtime']['files'], software=preflight['software'],
        manifest_sha256=reference['manifest']['bundled_sha256'], initial_conditions=reference['initial_conditions'],
        split=split, scope=scope, membership=[(r['map_id'],r['sha256'],r['source'],r['split']) for r in records],
        evaluation=dict(seed=EVALUATION_SEED, initial_seed=INITIAL_SEED, deterministic=True,
                        device='cpu', torch_threads=entry['training_settings']['torch_threads'],
                        cuda_visible_devices='', mask='progress', effective_B=0, stage='Raw', refinement=False),
        evaluator_sha256=_sha(__file__))
    identity = _digest(parameters)
    base = Path(job['output_dir']).resolve()
    # No output ancestor may redirect writes through a symlink.
    unresolved = Path(job['output_dir']).absolute()
    for parent in [unresolved] + list(unresolved.parents):
        _require(not parent.is_symlink(), 'Symlink output ancestor refused: ' + str(parent))
    rows, origins = [], Counter()
    model = None
    started = time.monotonic()

    def get_model():
        nonlocal model
        if model is None:
            model = _load_model(rt, job, checkpoint)
        return model

    with _lock(base / '.evaluation.lock'):
        identity_path = base/'identity.json'
        if identity_path.exists():
            saved = _read(identity_path)
            _require(saved.get('sha256') == identity and _digest(saved.get('parameters')) == identity,
                     'Existing output belongs to another model/protocol/split; use a new output directory.')
        else:
            _write(identity_path, dict(sha256=identity, parameters=parameters))
        if (base/'complete.json').exists():
            committed = _read(base/'complete.json')
            _require(committed.get('identity') == identity, 'Existing complete evaluation identity differs.')
            for name, expected_hash in committed.get('files', {}).items():
                _require(Path(name).name == name and _sha(base/name) == expected_hash,
                         'Committed whole-evaluation output changed: ' + name)
        _write(base/'preflight.json', preflight)
        try:
            for index, record in enumerate(records, 1):
                row, origin = _map_result(rt, job, checkpoint, record, base, identity, get_model, originals)
                rows.append(row); origins[origin] += 1
                progress = dict(model_id=entry['id'], beta=entry['beta'], split=split, scope=scope,
                    completed=index, expected=expected_n, n_success=sum(bool(r['is_success']) for r in rows),
                    last_map=record['map_id'], elapsed_sec=time.monotonic()-started,
                    optimizer_updates=0, device='cpu', cache_origins=dict(origins))
                _write(base/'progress.json', progress)
                if index == 1 or index % 25 == 0 or index == expected_n:
                    _csv_write(base/'raw_per_map.csv', rows)
                    print(f'[CPU RAW] {entry["id"]} {scope}/{split} {index}/{expected_n}; '
                          f'success={progress["n_success"]}; elapsed={progress["elapsed_sec"]:.1f}s', flush=True)
            _require(len(rows) == len({r['map_id'] for r in rows}) == expected_n, 'Incomplete or duplicate results.')
            _require(_sha(checkpoint['path']) == checkpoint['sha256'], 'Checkpoint changed during evaluation.')
            _require(_sha(job['manifest_path']) == reference['manifest']['bundled_sha256'],
                     'Manifest changed during evaluation.')
            _verify_runtime(job)
            _require(_sha(__file__) == parameters['evaluator_sha256'], 'Evaluator source changed during execution.')
            if model is not None:
                _require(int(model.num_timesteps) == FINAL_STEPS and
                         int(model._n_updates) == entry['expected_scalars']['_n_updates'],
                         'Model training counters changed during inference.')
            _write(base/'raw_per_map.json', rows)
            summary = summarize(rows, job, split, checkpoint)
            summary.update(scope=scope, full_split_evaluation=scope == 'full_split')
            _write(base/'summary.json', summary)
            _csv_write(base/'summary.csv', summary['groups'])
            names = ('identity.json','raw_per_map.csv','raw_per_map.json','summary.json','summary.csv')
            result = dict(state='completed', identity=identity, model_id=entry['id'], beta=entry['beta'],
                split=split, scope=scope, n_maps=len(rows), checkpoint=checkpoint, output_dir=str(base),
                complete_json=str(base/'complete.json'), raw_per_map_csv=str(base/'raw_per_map.csv'),
                summary=summary, files={name:_sha(base/name) for name in names},
                optimizer_updates=0, refinement_applied=False, device='cpu', cache_origins=dict(origins))
            _write(base/'complete.json', result)
            return result
        finally:
            model = None

