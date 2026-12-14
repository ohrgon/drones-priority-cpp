"""Fresh NTERM/NCOV paired-seed training with authenticated native COST11.

Each job starts from independent weights at 0 -> 5M.  The two later stages
load only that job's preceding checkpoint, using the original reviewed
continuation implementation for policy/Adam and balanced-sampler recovery.
The case-specific native B6 reward cores are unchanged from seed42.
No seed-42 checkpoint, Validation evaluation or Test feedback enters training.
"""
from __future__ import annotations

import ast
from collections import Counter
from copy import deepcopy
import importlib.metadata
import importlib.util
import math
from pathlib import Path
import zipfile
import json

from vendor import continuation_reference as C


VERSION = "table19_nterm_ncov_seed8_77_staged40m_v1_20261201"
PACKAGE = Path(__file__).resolve().parent
TARGETS = (5_000_000, 20_000_000, 40_000_000)
ACTUAL_TARGETS = (5_005_312, 20_004_864, 40_001_536)
PERMANENT_CHECKPOINT_INTERVAL = 5_000_000
C.TRAINER = 'trainers_ch4_cost11_reward_horizon'
C.CORE = 'cost11_ablation_generated_core'
C.LOGGER = 'cost11_ablation_generated_logging'
C.TRAINER_SHA256 = 'a3dbd577259d68b0c6f99e0aaa46b7bd1ae489f4c789dcc6b31ab6d9563d5235' 


def build_job_template(case: str, seed: int) -> dict:
    _need(case in ('NTERM', 'NCOV'), 'Only NTERM and NCOV are registered.')
    _need(type(seed) is int and seed in (8, 77), 'Only seeds 8 and 77 are registered.')
    result = C.read_json(PACKAGE / 'templates' / (case + '.json'))
    result.update(seed=seed, job_id=f'{case}_seed{seed}', device='cuda:0',
                  checkpoint_interval=PERMANENT_CHECKPOINT_INTERVAL)
    sp = result['spec']
    sp['seed'] = seed
    sp['run_id'] = f'ppo_relaxedB6_COST11_{case}_H5_b0.5_seed{seed}'
    sp['configuration_id'] = f'ppo_relaxedB6_COST11_{case}_H5_b0.5_seed{seed}'
    sp['stage'] = 'reward_ablation_matched_three_stage'
    for key in ('nrg1_protocol_sha256', 'continuation_protocol_sha256', 'source_protocol_sha256'):
        sp.pop(key, None)
    return result


def validate_job_configuration(job: dict) -> tuple[int, int]:
    reference = build_job_template(job['case'], job['seed'])
    for key in ('case', 'B', 'effective_B', 'method', 'job_id', 'seed', 'runtime_hashes',
                'native_version', 'software', 'manifest_sha256', 'checkpoint_interval'):
        _need(job.get(key) == reference[key], 'Frozen protocol changed: ' + key)
    for key, value in reference['spec'].items():
        _need(job['spec'].get(key) == value, 'Frozen source spec changed: ' + key)
    _need(job['settings'] == reference['settings'], 'Original seed42 first-5M settings changed.')
    _need(not job['spec'].get('continuation') and not job['settings'].get('continuation'),
          'Each job must start from fresh weights.')
    return 6, job['seed']


def _need(ok, message):
    if not ok:
        raise RuntimeError(message)


def _own(path, root):
    p, r = Path(path).resolve(), Path(root).resolve()
    _need(r in p.parents and not Path(path).is_symlink(),
          "Expected a regular file inside this seed's job: " + str(path))
    return p


def _version_check(job):
    expected = job.get("software", {})
    got = {}
    for name in ("numpy", "torch", "gymnasium", "stable-baselines3", "sb3-contrib"):
        try:
            got[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError as exc:
            raise RuntimeError(f"Original training dependency is missing: {name}. Use the original training environment.") from exc
        _need(name in expected and got[name] == expected[name],
              f"Original {name}={expected.get(name)!r}; current={got[name]!r}. Use the original environment.")
    import torch
    device = str(job["device"])
    if device.startswith("cuda"):
        import os
        _need(os.environ.get('CUDA_VISIBLE_DEVICES') == job.get('gpu_uuid'),
              'The worker must expose only its registered physical GPU UUID.')
        _need(torch.cuda.is_available(), "Requested CUDA training device is unavailable.")
        _need(torch.cuda.device_count() == 1, "A worker must see exactly its one assigned physical GPU.")
        index = torch.device(device).index
        index = 0 if index is None else index
        _need(index < torch.cuda.device_count(), "Requested CUDA index is unavailable.")
        if expected.get("cuda_version") is not None:
            _need(torch.version.cuda == expected["cuda_version"], "Original CUDA runtime changed.")
    if job["settings"].get("tensorboard"):
        _need(importlib.util.find_spec("tensorboard") is not None, "TensorBoard dependency is missing.")
    return got


def _native_budget_check(rt, spec, seed):
    """Exercise real native detour depletion/refill using a diagnostic map only."""
    import numpy as np
    B = int(spec["environment"]["detour_budget_max"])
    cfg = rt.trainer.ExperimentEnvConfig(**spec["environment"])
    core = rt.trainer.make_core(cfg)
    a = np.zeros((50, 50), dtype=np.uint8)
    for r, c, w in ((20, 20, 1), (20, 21, 5), (20, 24, 3),
                    (23, 20, 2), (24, 24, 4), (21, 23, 1)):
        a[r, c] = w
    obs, _ = core.reset(a, start=(20, 20), heading=0, seed=seed,
                        map_name="B_native_semantics_preflight")
    _need(core.config == cfg and int(core.detour_budget) == B,
          "Native core did not retain the requested B/configuration.")
    events = dict(detour=0, exhausted=0, replenished=0, budget_zero_actions=0)
    steps = 0
    while not core._done:
        before = int(core.detour_budget)
        _need(set(obs) == {"map", "heading", "detour_budget"}
              and np.asarray(obs["map"]).shape == (6, 50, 50), "Observation/clock schema changed.")
        _need(abs(float(np.asarray(obs["detour_budget"]).reshape(-1)[0]) - before / B) < 1e-6,
              "Budget observation must equal remaining budget divided by assigned B.")
        mask = np.asarray(core.action_masks(), dtype=bool)
        strict, _ = core.strict_mask_details_no_cache()
        strict = np.asarray(strict, dtype=bool)
        expected_mask = core.feasible_mask() if before > 0 else strict
        _need(np.array_equal(mask, expected_mask), "Budget-open/exhausted native mask mismatch.")
        detours = np.flatnonzero(mask & ~strict)
        choices = detours if len(detours) else np.flatnonzero(mask)
        action = int(choices[steps % len(choices)])
        expected_reward = core.immediate_reward(action)
        obs, reward, terminated, truncated, info = core.step(action)
        expected_budget = B if info.get("is_new_active_cell") else before if strict[action] else before - 1
        _need(int(core.detour_budget) == expected_budget, "Native budget reset/decrement changed.")
        _need(math.isfinite(float(reward)) and abs(float(reward) - expected_reward) < 1e-9,
              "Native COST11 reward/transition mismatch.")
        _need(not (terminated and truncated), "Termination and truncation cannot both be true.")
        events["detour"] += int(not strict[action])
        events["exhausted"] += int(before > 0 and int(core.detour_budget) == 0)
        events["replenished"] += int(bool(info.get("is_new_active_cell")))
        events["budget_zero_actions"] += int(before == 0)
        steps += 1
        _need(steps <= core.max_steps, "Native H=5N cap failed.")
    core.assert_consistent()
    _need(all(events.values()), "Diagnostic map did not exercise all budget transitions.")
    _need(len(core._nrg_pre_budget_hist) == B + 1 and core.invalid_action_count == 0,
          "Native budget histogram or action feasibility changed.")
    return dict(B=B, seed=seed, generated_fixture=True, steps=steps, events=events,
                optimizer_updates=0, test_or_validation_arrays_loaded=0)


def _verified_runtime(job, cpu_only=False):
    import numpy as np

    B, seed = validate_job_configuration(job)
    method = job["method"]
    spec, settings = job["spec"], job["settings"]
    mask = "progress" if method == "strict" else "relaxed"
    _need(spec["seed"] == seed and spec["algorithm"] == "ppo", "Job/model seed or algorithm mismatch.")
    _need(spec["environment"]["mask_mode"] == mask and spec["beta"] == .5,
          "Job is not the requested main mask/beta condition.")
    _need(settings["total_timesteps"] == TARGETS[0] and settings["num_envs"] == 8,
          "The independent first stage must retain the original 5M/eight-environment setup.")
    p = settings["ppo"]
    _need(p["n_steps"] == 1024 and p["learning_rate_initial"] == 2.5e-4
          and p["learning_rate_floor"] == 5e-5, "Original first-stage learning-rate/rollout settings changed.")
    version_job = dict(job, device="cpu") if cpu_only else job
    versions = _version_check(version_job)
    snapshot = Path(job["snapshot"]).resolve()
    hashes = job["runtime_hashes"]
    provenance = C.read_json(PACKAGE / 'provenance' / 'training_sources.json')
    source = provenance['cases'][job['case']]
    _need(hashes == source['runtime_hashes'], 'Native nine-file reward ablation changed.')
    _need(hashes.get(C.TRAINER + '.py') == C.TRAINER_SHA256, 'Native trainer hash changed.')
    for name, expected in hashes.items():
        path = _own(snapshot / name, snapshot)
        _need(path.is_file() and C.sha(path) == expected, 'Frozen runtime changed: ' + name)
    rt = C.import_runtime(snapshot, hashes)
    _need(rt.core.VERSION == source['native_version'], 'Wrong native ablation version.')
    coverage, terminal = (1., 0.) if job['case'] == 'NTERM' else (0., 2.)
    _need(rt.core.FIRST_VISIT_SCALE == coverage and rt.core.SUCCESS_REWARD == terminal
          and rt.core.ABLATION_CASE == job['case'].lower() + '_h5', 'Wrong reward removal.')
    rt.cfg = rt.trainer.ExperimentEnvConfig(**spec['environment'])
    from native_evaluation_reference import audit_reward
    reward_check = audit_reward(rt, job['case'])
    guard = dict(native_B6_unchanged=True, reward_audit=reward_check)
    native_check = _native_budget_check(rt, spec, seed)
    _need(C.sha(job["manifest"]) == job["manifest_sha256"], "Frozen manifest SHA-256 changed.")
    records = rt.utils.load_manifest(job["manifest"], 50, verify_files=False)
    counts = Counter((r.source, r.split) for r in records)
    _need(counts == {("synthetic", "train"): 900, ("synthetic", "validation"): 180,
                     ("synthetic", "test"): 720, ("osm", "test"): 500},
          "The frozen Train900/Validation180/SyntheticTest720/OSM500 split changed.")
    train = [r for r in records if r.source == "synthetic" and r.split == "train"]
    from coverage_core import validate_priority_map
    for rec in train:
        a = validate_priority_map(np.load(rec.path, allow_pickle=False), 50, min_active=2)
        _need(rt.utils.array_hash(a) == rec.sha256, "Training map changed: " + rec.map_id)
    report = dict(state="verified", seed=seed, case=job["case"], method=method, B=B, effective_B=B, versions=versions,
                  counts={f"{s}/{p}": n for (s, p), n in counts.items()},
                  verified_training_arrays=len(train), optimizer_updates=0,
                  native_trainer_sha256=C.TRAINER_SHA256, native_core_version=rt.core.VERSION,
                  manifest_sha256=C.sha(job["manifest"]), budget_guard=guard,
                  native_budget_check=native_check, cpu_only_preflight=bool(cpu_only),
                  device_verified=str(version_job["device"]), validation_executed=False, test_executed=False)
    return rt, train, report


def verify_job(job: dict, cpu_only: bool = False) -> dict:
    """Check the original runtime and all 900 Train arrays; perform no learning."""
    _, _, report = _verified_runtime(job, cpu_only=cpu_only)
    return report


def _restore_native_train_function(rt):
    """Remove an in-memory continuation patch without changing snapshot bytes."""
    path = Path(rt.trainer.__file__)
    source = path.read_text(encoding="utf-8-sig")
    _need(C.sha(path) == C.TRAINER_SHA256, "Native trainer source changed.")
    functions = [n for n in ast.parse(source).body
                 if isinstance(n, ast.FunctionDef) and n.name == "train_sb3"]
    _need(len(functions) == 1, "Native train_sb3 definition missing.")
    original = ast.get_source_segment(source, functions[0])
    exec(compile(original + "\n", str(path), "exec"), rt.trainer.__dict__)


def _completed_stage(stage, rt, records, seed):
    run = Path(stage["run_dir"])
    status = C.read_json(run / "status.json")
    spec = C.read_json(run / "run_spec.json")
    settings = C.read_json(run / "training_settings.json")
    _need(status.get("state") == "completed", "Previous stage is not complete: " + str(run))
    _need(spec == stage["spec"] and settings == stage["settings"] and spec["seed"] == seed,
          "Stage seed/spec/settings mismatch.")
    _need(status["identity"] == rt.trainer.run_identity(spec, settings, records),
          "Stage training identity mismatch.")
    path = run / "last_model.zip"
    final = [x for x in C.read_json(run / "checkpoints.json")
             if x.get("final") and Path(x["path"]).resolve() == path.resolve()]
    _need(len(final) == 1 and C.sha(path) == final[0]["sha256"], "Final checkpoint registry/hash mismatch.")
    with zipfile.ZipFile(path) as archive:
        _need(archive.getinfo("data").file_size < 32_000_000, "Oversized model metadata.")
        data = json.loads(archive.read("data"))
        _need(archive.read("_stable_baselines3_version").decode().strip() == "2.7.0",
              "Checkpoint SB3 version changed.")
    target = int(stage["nominal_target"])
    rollout = settings["num_envs"] * settings["ppo"]["n_steps"]
    actual = math.ceil(target / rollout) * rollout
    _need(status["actual_timesteps"] == data.get("num_timesteps") == final[0]["num_timesteps"] == actual,
          "Stage target/actual timestep mismatch.")
    _need(target in TARGETS and actual == ACTUAL_TARGETS[TARGETS.index(target)],
          "Stage target does not match the registered three-stage protocol.")
    _need(status.get("ppo_epoch_counter") == (actual // rollout) * settings["ppo"]["n_epochs"],
          "PPO epoch counter does not match completed updates at this stage.")
    _need(status.get("validation_executed") is False and status.get("test_executed") is False,
          "Native training status reports unexpected evaluation during training.")
    _need(data.get("seed") == seed and data.get("n_envs") == settings["num_envs"]
          and data.get("_total_timesteps") == target
          and data.get("_n_updates") == status["ppo_epoch_counter"],
          "Checkpoint seed, rollout denominator, or optimizer counter mismatch.")
    for key in ("n_steps", "batch_size", "n_epochs", "gamma", "gae_lambda", "ent_coef",
                "vf_coef", "max_grad_norm", "target_kl"):
        _need(data.get(key) == settings["ppo"][key], "Checkpoint PPO setting mismatch: " + key)
    _need(data.get("normalize_advantage") is True and data.get("clip_range_vf") is None,
          "Checkpoint PPO normalization or value clipping changed.")
    return dict(**stage, status=status, model_path=str(path.resolve()),
                model_sha256=final[0]["sha256"])


def _merged_sampler_logs(rt, records, previous, destination, settings, seed):
    """Join completed stage suffixes, then use the ORIGINAL sampler replay."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    provenance = []
    for rank in range(settings["num_envs"]):
        merged = []
        for stage in previous:
            path = Path(stage["run_dir"]) / f"map_order_rank{rank}.csv"
            suffix = C.rows(path)
            _need(bool(suffix), "Empty completed-stage sampler log: " + str(path))
            for row in suffix:
                expected = len(merged) + 1
                _need(int(row["rank"]) == rank and int(row["episode"]) == expected
                      and int(row["sequence_position"]) == expected,
                      "Stage sampler logs overlap or contain a gap: " + str(path))
                merged.append(row)
            provenance.append(dict(rank=rank, stage_target=stage["nominal_target"],
                                   path=str(path), sha256=C.sha(path), draws=len(suffix)))
        target = destination / f"map_order_rank{rank}.csv"
        if target.exists():
            _need(C.rows(target) == merged, "Frozen cumulative sampler history changed.")
        else:
            C.write_csv(target, merged)
    orders, evidence = C.rebuild_orders(rt, records, destination, settings, seed)
    # Every stage discards its predecessor's eight unfinished episodes and starts
    # eight new ones. These discarded prefixes are NOT completed/failure episodes.
    expected_draws = previous[-1]["status"]["episodes"] + len(previous) * settings["num_envs"]
    _need(sum(x["episode"] for x in orders) == expected_draws,
          "Completed-episode counts do not match cumulative sampler draws/stage boundaries.")
    C.freeze(destination / "audit.json", dict(seed=seed, completed_stages=len(previous),
             expected_total_draws=expected_draws, ranks=evidence, original_stage_logs=provenance))
    return orders


def _freeze_stage(directory, spec, settings, job, target):
    path = Path(directory) / "stage_protocol.json"
    C.freeze(path, dict(version=VERSION, method=job["method"], seed=job["seed"], B=job["B"],
                        nominal_target=target, spec=spec, settings=settings,
                        manifest_sha256=C.sha(job["manifest"]), runtime_hashes=job["runtime_hashes"]))
    sp = deepcopy(spec)
    sp["nrg1_protocol_sha256"] = C.sha(path)
    if "continuation" in sp:
        sp["continuation_protocol_sha256"] = C.sha(path)
    return sp


def train_job(job: dict) -> dict:
    """Train 0->5M->20M->40M; native completed-skip/full-state resume applies."""
    job_dir = Path(job["job_dir"]).resolve()
    job_dir.mkdir(parents=True, exist_ok=True)
    with C.lock(job_dir / ".training.lock"):
        rt, records, report = _verified_runtime(job)
        seed, method, B = job["seed"], job["method"], job["B"]
        fresh_spec, original_settings = deepcopy(job["spec"]), deepcopy(job["settings"])
        for key in ("nrg1_protocol_sha256", "continuation_protocol_sha256", "continuation"):
            fresh_spec.pop(key, None)
        original_settings.pop("continuation", None)
        original_settings["device"] = job["device"]
        fresh_spec.update(fresh_weights=True, source_weights_used=False)
        _need("configuration_id" in fresh_spec and str(seed) in fresh_spec["run_id"],
              "Fresh run ID/configuration ID is missing the assigned seed.")
        C.freeze(job_dir / "training_plan.json", dict(version=VERSION, seed=seed, method=method, B=B,
                 stage_targets=list(TARGETS), initial_spec=fresh_spec, initial_settings=original_settings,
                 snapshot=str(Path(job["snapshot"]).resolve()), runtime_hashes=job["runtime_hashes"],
                 manifest_sha256=report["manifest_sha256"], device=job["device"],
                 seed_training_module_sha256=C.sha(__file__),
                 continuation_reference_sha256=C.sha(C.__file__),
                 boundary_policy="original policy/Adam + sampler continuation; new episodes/global RNG",
                 source_seed42_weights_used=False, native_budget_guard=report["budget_guard"],
                 intermediate_validation=False, intermediate_test=False, checkpoint_selection=False,
                 first5M_checkpoint_interval=original_settings["checkpoint_every_timesteps"],
                 later_checkpoint_interval=PERMANENT_CHECKPOINT_INTERVAL))
        C.write_json(job_dir / "training_preflight.json", report)
        completed = []
        for index, target in enumerate(TARGETS):
            stage_dir = job_dir / "stages" / f"stage{target // 1_000_000:02d}M"
            stage_dir.mkdir(parents=True, exist_ok=True)
            _restore_native_train_function(rt)
            if index == 0:
                spec, settings = deepcopy(fresh_spec), deepcopy(original_settings)
                _need(settings["total_timesteps"] == target, "Fresh stage target changed.")
                orders = None
            else:
                previous = completed[-1]
                source = _own(previous["model_path"], job_dir)
                _need(source == (Path(previous["run_dir"]) / "last_model.zip").resolve(),
                      "Only the immediately preceding checkpoint of this seed may be loaded.")
                orders = _merged_sampler_logs(rt, records, completed, stage_dir / "source_sampler",
                                               original_settings, seed)
                source_job = dict(case_dir=str(stage_dir), status=previous["status"],
                                  spec=previous["spec"], settings=previous["settings"],
                                  source_model_sha256=previous["model_sha256"])
                interval = int(job.get("checkpoint_interval", PERMANENT_CHECKPOINT_INTERVAL))
                _need(interval > 0, "checkpoint_interval must be positive.")
                spec, settings = C.extension_config(source_job, target, interval)
                # Keep ablation-specific reward metadata that the generic continuation filters out.
                spec['reward_horizon_ablation'] = deepcopy(fresh_spec['reward_horizon_ablation'])
                spec['reward_horizon_ablation'].update(fresh_weights=False, source_weights_used=True,
                    continuation_source='own preceding stage of ' + job['job_id'])
                settings["device"] = job["device"]
                spec["run_id"] = fresh_spec["run_id"] + f"__continue_to_{target}"
                spec["configuration_id"] = fresh_spec["configuration_id"] + f"__continue_to_{target}"
                e = settings["continuation"]
                e.update(source_model=str(source), source_seed=seed, source_method=method, source_B=B,
                         source_nominal_target=previous["nominal_target"],
                         test_access="No test feedback enters training; source is this seed's previous stage.",
                         sampler_rule="original balanced-order replay of all preceding stage log suffixes")
                spec["continuation"] = e
                # Keep the exact reviewed patch for both continuation stages.
                patched, diff = C.patch_train_sb3(Path(rt.trainer.__file__).read_text(encoding="utf-8"))
                C.atomic_text(stage_dir / "patches" / "train_sb3_continuation.py", patched)
                C.atomic_text(stage_dir / "patches" / "train_sb3_continuation.diff", diff)
            spec = _freeze_stage(stage_dir, spec, settings, job, target)
            run_dir = stage_dir / "runs" / spec["run_id"]
            if index:
                context = dict(key=job["job_id"], case_dir=str(stage_dir))
                C.install_continuation(rt, context, spec, settings, records, orders)
            print(f"[STAGE] B={B} {method} seed={seed} cumulative target={target:,}; "
                  + ("fresh independent weights" if index == 0 else "own preceding policy/Adam checkpoint"),
                  flush=True)
            rt.trainer.train_run(spec, settings, records, run_dir)
            stage = dict(nominal_target=target, run_dir=str(run_dir), spec=spec, settings=settings)
            completed.append(_completed_stage(stage, rt, records, seed))
        last = completed[-1]
        result = dict(version=VERSION, state="completed", seed=seed, method=method, B=B, effective_B=B,
                      job_id=job["job_id"], case=job["case"],
                      final_model=last["model_path"], model_path=last["model_path"],
                      final_model_sha256=last["model_sha256"], final_run_dir=last["run_dir"],
                      actual_timesteps=last["status"]["actual_timesteps"], status=last["status"],
                      final_spec=last["spec"], final_settings=last["settings"], stages=completed,
                      source_seed42_weights_used=False, intermediate_validation_executed=False,
                      intermediate_test_executed=False, checkpoint_selection=False)
        C.write_json(job_dir / "training_result.json", result)
        return result
