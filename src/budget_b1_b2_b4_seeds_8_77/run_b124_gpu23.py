#!/usr/bin/env python3
"""Six fresh B=1/2/4 jobs, seeds8/77; wait for controls on physical GPUs2/3.

The launcher never changes/signals an existing experiment.  A free-GPU observation
is not an exclusive reservation against independent launchers on the same server.
Training and CPU evaluation have separate dependencies and process locks.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import csv
import fcntl
from functools import lru_cache
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import time
import traceback
import zipfile

VERSION = "b124_matched_seed8_77_gpu23_manager_v2_20261129"
LEGACY_VERSION = "b124_matched_seed8_77_gpu23_after_controls_v1_20261129"
PACKAGE = Path(__file__).resolve().parent
DEFAULT_ROOT = Path("<ORIGINAL_WORKSPACE>/uav_chapter4_suite_v2")
DEFAULT_OUT = "exp_B124_MATCHED_40M_seed8_77_gpu23_v1"
CONTROLS_OUT = "exp_MASKS_MATCHED_40M_seed8_42_77_gpu23_v1"
BETA_OUT = "exp_BETA_CPU_40M_seed42_v1"
CONTROLS_PLAN_SHA = "9e64d215ea3e182b50fabb25fbab63a768b76e9fbd6afefc7bc2c9a0eae8f953"
MANIFEST_SHA = "6c3853577b5a8b96178e89caa81311091b6aa17c37f6cb11dfdeb4f24a77e68a"
FINAL_STEPS = 40_001_536
GPUS = (2, 3)
BUDGETS = (1, 2, 4)
SEED_BY_GPU = {2: 8, 3: 77}
COUNTS = {("synthetic", "train"): 900, ("synthetic", "validation"): 180,
          ("synthetic", "test"): 720, ("osm", "test"): 500}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        return json.load(f)


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    require(not path.is_symlink(), "Refuse symlink output: " + str(path))
    temp = path.with_name(path.name + ".writing." + str(os.getpid()))
    with temp.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    os.replace(temp, path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@lru_cache(maxsize=256)
def _stat_sha(path, size, mtime_ns, ctime_ns):
    return sha(path)


def checked_sha(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), "Missing/nonregular source: " + str(path))
    s = path.stat()
    return _stat_sha(str(path), s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def freeze(path, value):
    if Path(path).exists():
        require(read(path) == value, "Frozen configuration changed: " + str(path))
    else:
        write(path, value)


def owned(path, root):
    path, root = Path(path).absolute(), Path(root).absolute()
    require(path == root or root in path.parents, "Path escaped own experiment: " + str(path))
    current = path
    while True:
        require(not current.is_symlink(), "Symlink within experiment: " + str(current))
        if current == root:
            break
        current = current.parent
    require(path.resolve() == root.resolve() or root.resolve() in path.resolve().parents,
            "Resolved output path escaped own experiment.")
    return path


def package_hashes(package=None):
    package = Path(package) if package is not None else PACKAGE
    result = {}
    for path in sorted(package.rglob("*")):
        if not path.is_file() or path.suffix not in (".py", ".json", ".sh"):
            continue
        rel = path.relative_to(package)
        if "__pycache__" in rel.parts or rel.parts[0] in ("tests", "verification") or path.name == "PACKAGE_SHA256.json":
            continue
        require(not path.is_symlink(), "Symlink in delivered code: " + str(path))
        result[rel.as_posix()] = sha(path)
    return result


def verify_package():
    recorded = read(PACKAGE / "PACKAGE_SHA256.json")
    require(recorded["files"] == package_hashes(), "Delivered package files changed. Keep the original package unchanged.")


def _gate(state, reason, **details):
    return dict(state=state, reason=reason, **details)


def inspect_controls_dependency(suite_root: Path, physical_gpu: int, require_evaluation=False):
    """Read-only receipt gate; missing data wait, changed identities/failures block."""
    require(physical_gpu in GPUS, "Only physical GPUs 2 and 3 are authorized.")
    root = Path(suite_root) / CONTROLS_OUT
    pp = root / "plan.json"
    if not pp.is_file():
        return _gate("waiting", "Controls plan is not available.")
    try:
        require(checked_sha(pp) == CONTROLS_PLAN_SHA, "Controls frozen plan differs from the inspected upload.")
        plan = read(pp)
        method = "none" if physical_gpu == 2 else "boundary"
        jobs = [j for j in plan["jobs"] if j["physical_gpu"] == physical_gpu]
        require([(j["method"], j["seed"]) for j in jobs] == [(method, s) for s in (8, 42, 77)],
                "Unexpected controls queue membership.")
        job_ids = {j["job_id"] for j in jobs}
        ignored_evaluation_failures = []
        for name in ("launcher_progress.json", "experiment_status.json"):
            p = root / name
            if p.is_file():
                for failure in read(p).get("failures", []):
                    jid = failure.get("job", failure.get("job_id")) if isinstance(failure, dict) else None
                    if jid in job_ids or jid is None:
                        phase = str(failure.get("phase", "")).lower() if isinstance(failure, dict) else ""
                        if not require_evaluation and phase in ("test", "validation"):
                            # A failed CPU evaluation does not invalidate a verified
                            # training receipt or keep its GPU reserved. Unknown
                            # phases remain conservative failures.
                            ignored_evaluation_failures.append(dict(source=name, failure=failure))
                            continue
                        return _gate("failed", "Controls recorded a failure; preserve its output before proceeding.",
                                     source=name, failure=failure, physical_gpu=physical_gpu)
        waiting = []
        for j in jobs:
            folder = root / j["job_id"]
            path = folder / "training_result.json"
            if not path.is_file():
                waiting.append(j["job_id"] + ":training")
                continue
            r = read(path)
            require(r.get("state") == "completed" and r.get("method") == method and r.get("seed") == j["seed"],
                    "Controls training receipt identity/state mismatch: " + j["job_id"])
            require(r.get("actual_timesteps") == FINAL_STEPS and
                    r.get("status", {}).get("ppo_epoch_counter") == 19532,
                    "Controls training did not finish the specified 40M schedule.")
            checkpoint = Path(r["final_model"])
            require(checkpoint.resolve().is_relative_to(Path(j["job_dir"]).resolve()),
                    "Controls checkpoint escaped its frozen job.")
            require(checked_sha(checkpoint) == r["final_model_sha256"], "Controls final checkpoint hash mismatch.")
            if require_evaluation:
                ep = folder / "evaluation_test_result.json"
                if not ep.is_file():
                    waiting.append(j["job_id"] + ":test")
                    continue
                e = read(ep)
                require(e.get("state") == "completed" and e.get("method") == method and e.get("seed") == j["seed"]
                        and e.get("split") == "test" and e.get("n_maps") == 1220 and e.get("optimizer_updates") == 0,
                        "Controls final Test receipt is not complete/matching.")
                require(e.get("checkpoint", {}).get("sha256") == r["final_model_sha256"],
                        "Controls evaluation used a different final checkpoint.")
                raw = folder / "evaluation" / "test" / "raw_per_map.csv"
                require(checked_sha(raw) == e["files"]["raw_per_map.csv"], "Controls evaluation CSV hash mismatch.")
        if waiting:
            return _gate("waiting", "Waiting for controls receipts.", pending=waiting, physical_gpu=physical_gpu,
                         ignored_evaluation_failures=ignored_evaluation_failures)
        return _gate("ready", "All assigned controls receipts verified.", physical_gpu=physical_gpu,
                     evaluation_required=bool(require_evaluation),
                     ignored_evaluation_failures=ignored_evaluation_failures)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        return _gate("failed", str(exc), physical_gpu=physical_gpu)


def process_records(script_name, root):
    """Read process command lines only; exclude this process and never signal."""
    result = []
    for folder in Path("/proc").iterdir():
        if not folder.name.isdigit() or int(folder.name) == os.getpid():
            continue
        try:
            args = (folder / "cmdline").read_bytes().decode(errors="replace").split("\0")
            if any(Path(a).name == script_name for a in args) and any(str(root) in a for a in args):
                result.append(dict(pid=int(folder.name), args=args))
        except (OSError, ValueError):
            continue
    return result


def inspect_beta_dependency(suite_root: Path):
    root = Path(suite_root) / BETA_OUT
    status_path, lock_path = root / "status.json", root / ".run.lock"
    if not status_path.is_file() or not lock_path.is_file():
        return _gate("waiting", "Beta CPU status/lock is not available; absence does not prove completion.")
    try:
        with lock_path.open("rb") as f:
            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return _gate("waiting", "Existing beta CPU evaluator is active.")
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        active = process_records("run_beta_cpu_eval.py", root)
        if active:
            return _gate("waiting", "Beta evaluator/worker process remains active.", pids=[p["pid"] for p in active])
        status = read(status_path)
        if status.get("state") == "completed":
            return _gate("ready", "Beta CPU evaluation finished and its lock/processes are released.")
        if status.get("state") == "failed":
            return _gate("ready", "Beta CPU evaluation stopped and released resources; its failed result remains unresolved.",
                         warning="beta_evaluation_failed", error=status.get("error"))
        return _gate("waiting", "Beta status is not terminal; investigate the existing job without starting another CPU evaluation.")
    except (OSError, ValueError, TypeError) as exc:
        return _gate("waiting", "Cannot verify beta evaluator release: " + str(exc))


def inspect_cpu_dependencies(suite_root: Path):
    checks = [inspect_controls_dependency(suite_root, g, require_evaluation=True) for g in GPUS]
    checks.append(inspect_beta_dependency(suite_root))
    if any(c["state"] == "failed" for c in checks):
        return _gate("failed", "An existing controls result needs investigation before B CPU evaluation.", checks=checks)
    if any(c["state"] != "ready" for c in checks):
        return _gate("waiting", "Waiting for existing controls/beta CPU evaluations.", checks=checks)
    controls_processes = process_records("run_controls_gpu23.py", Path(suite_root) / CONTROLS_OUT)
    workers = [p for p in controls_processes if "--_worker" in p["args"]]
    if workers:
        return _gate("waiting", "Controls worker processes have not all exited.", pids=[p["pid"] for p in workers])
    return _gate("ready", "Existing CPU evaluation dependencies are released.", checks=checks)


def gpu_inventory():
    command = ["nvidia-smi", "--id=2,3", "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu",
               "--format=csv,noheader,nounits"]
    completed = subprocess.run(command, check=True, text=True, capture_output=True, timeout=15)
    selected = {}
    for fields in csv.reader(io.StringIO(completed.stdout)):
        require(len(fields) == 6, "Unexpected NVIDIA GPU inventory output.")
        fields = [x.strip() for x in fields]
        index = int(fields[0])
        require(index in GPUS and index not in selected and fields[1].startswith("GPU-"), "Unexpected NVIDIA GPU identity.")
        selected[index] = dict(index=index, uuid=fields[1], name=fields[2], memory_total_MiB=fields[3],
                               memory_used_MiB=fields[4], utilization_pct=fields[5])
    require(set(selected) == set(GPUS), "Physical GPU2 or GPU3 is unavailable.")
    return selected


def compute_processes():
    result = subprocess.run(["nvidia-smi", "--id=2,3", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
                            check=True, text=True, capture_output=True, timeout=15)
    processes = []
    for fields in csv.reader(io.StringIO(result.stdout)):
        if not fields or not any(x.strip() for x in fields):
            continue
        require(len(fields) == 2 and fields[0].strip().startswith("GPU-"), "Cannot parse NVIDIA compute process list.")
        processes.append(dict(gpu_uuid=fields[0].strip(), pid=int(fields[1].strip())))
    return processes


def inspect_gpu_ready(suite_root, physical_gpu, expected_uuid):
    gate = inspect_controls_dependency(suite_root, physical_gpu, require_evaluation=False)
    if gate["state"] != "ready":
        return gate
    try:
        inventory = gpu_inventory()
        require(inventory[physical_gpu]["uuid"] == expected_uuid, "Physical GPU index/UUID changed after plan freeze.")
        processes = [p for p in compute_processes() if p["gpu_uuid"] == expected_uuid]
        if processes:
            return _gate("waiting", "Another compute process is using the assigned GPU.", processes=processes)
        return _gate("ready", "Controls training ended and assigned GPU has no compute process.", gpu=inventory[physical_gpu])
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        return _gate("waiting", "GPU availability cannot be verified; no worker was started: " + str(exc))


def locate_manifest(suite_root):
    candidates = [Path(suite_root) / x for x in (
        "chapter4_relaxedB6_C3NT_COST_SWEEP_seed42/cost11/manifest.csv",
        "chapter4_C3NT_COST11_STRICT_BETA_0_05_1_seed42/beta0p5/manifest.csv",
        "chapter4_5m_seed42/manifest.csv")]
    matching = [p for p in candidates if p.is_file() and not p.is_symlink() and checked_sha(p) == MANIFEST_SHA]
    require(matching, "Original manifest unavailable or changed. No training started.")
    path = matching[0]
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    require(Counter((r["source"], r["split"]) for r in rows) == COUNTS, "Original dataset split changed.")
    for field in ("map_id", "sha256", "path"):
        require(len({r[field] for r in rows}) == 2300, "Duplicate/cross-split manifest identity: " + field)
    require(all(Path(r["path"]).is_absolute() and Path(r["path"]).is_file() for r in rows), "Original dataset files are missing.")
    return path


def prepare(suite_root, output_root):
    from b124_training import build_job_template
    verify_package()
    suite_root, output_root = Path(suite_root).resolve(), Path(output_root).absolute()
    require(output_root.parent.resolve() == suite_root and output_root.name == DEFAULT_OUT,
            "Use this package's separate default output directory in the original suite root.")
    owned(output_root, output_root)
    pp = output_root / "plan.json"
    if pp.is_file():
        plan = read(pp)
        require(plan["request"]["suite_root"] == str(suite_root)
                and plan["request"]["output_root"] == str(output_root), "Frozen experiment paths differ.")
        verify_plan(plan)
        return plan
    controls_plan_path = suite_root / CONTROLS_OUT / "plan.json"
    require(checked_sha(controls_plan_path) == CONTROLS_PLAN_SHA, "Original controls plan is missing/changed.")
    controls_plan = read(controls_plan_path)
    manifest = locate_manifest(suite_root)
    inventory = gpu_inventory()
    for gpu in GPUS:
        old = {j["gpu_uuid"] for j in controls_plan["jobs"] if j["physical_gpu"] == gpu}
        require(old == {inventory[gpu]["uuid"]}, "GPU mapping differs from controls; do not silently remap physical GPUs.")
    request = dict(version=VERSION, suite_root=str(suite_root), output_root=str(output_root),
                   source_manifest=str(manifest), manifest_sha256=MANIFEST_SHA,
                   package_hashes=package_hashes(), controls_plan_sha256=CONTROLS_PLAN_SHA,
                   gpu_uuids={str(g): inventory[g]["uuid"] for g in GPUS},
                   queues={str(g): [f"B{b}_seed{SEED_BY_GPU[g]}" for b in BUDGETS] for g in GPUS})
    pp = output_root / "plan.json"
    if pp.is_file():
        plan = read(pp)
        require(plan["request"] == request, "Resume requires identical code, manifest, output and GPU identities.")
        verify_plan(plan)
        return plan
    allowed = {".launch.lock", ".run.lock", "initializing.json", "launch.json"}
    allowed.update(f"B{b}_seed{s}" for b in BUDGETS for s in (8, 77))
    require(all(p.name in allowed for p in output_root.iterdir()), "Output contains unrelated files; do not overwrite an experiment.")
    freeze(output_root / "initializing.json", request)
    jobs = []
    for b in BUDGETS:
        for gpu in GPUS:
            seed = SEED_BY_GPU[gpu]
            job = build_job_template(b, seed)
            folder = owned(output_root / job["job_id"], output_root)
            folder.mkdir(exist_ok=True)
            job.update(version=VERSION, job_dir=str(folder), physical_gpu=gpu, gpu_uuid=inventory[gpu]["uuid"],
                       snapshot=str(folder / "source_snapshot"), manifest=str(folder / "manifest.csv"),
                       evaluation=dict(seed=42, initial_seed=20260907, deterministic=True, cpu_threads=4,
                                       split="test", n_maps=1220, checkpoint="own_final40M_only", raw_and_refined=True))
            require(not any(folder.iterdir()) or (folder / "job_definition.json").is_file(), "Unrecognized existing job folder.")
            freeze(folder / "job_definition.json", job)
            snapshot = owned(job["snapshot"], output_root)
            snapshot.mkdir(exist_ok=True)
            for name, checksum in job["runtime_hashes"].items():
                dst = owned(snapshot / name, output_root)
                if not dst.exists():
                    shutil.copy2(PACKAGE / "runtime" / "relaxed" / name, dst)
                require(checked_sha(dst) == checksum, "Frozen native source changed: " + name)
            mf = owned(job["manifest"], output_root)
            if not mf.exists():
                shutil.copy2(manifest, mf)
            require(checked_sha(mf) == MANIFEST_SHA, "Frozen manifest changed.")
            job["job_definition_sha256"] = sha(folder / "job_definition.json")
            job["spec"]["nrg1_protocol_sha256"] = job["job_definition_sha256"]
            jobs.append(job)
    plan = dict(version=VERSION, request=request, jobs=jobs,
                protocol=dict(fresh_jobs=6, physical_gpus=[2, 3], maximum_training_workers=2,
                              maximum_per_gpu=1, maximum_cpu_evaluators=1,
                              stage_targets=[5000000, 20000000, 40000000],
                              actual_stage_steps=[5005312, 20004864, FINAL_STEPS],
                              intermediate_validation=False, selection="fixed final40M",
                              existing_experiments_modified=False, cpu_only_preflight=True))
    freeze(pp, plan)
    return plan


def verify_plan(plan):
    verify_package()
    legacy = read(PACKAGE / "provenance" / "legacy_package_v1.json")
    for rel, checksum in legacy["files"].items():
        if rel not in ("run_b124_gpu23.py", "START_AFTER_CONTROLS_GPU23.sh"):
            require(checked_sha(PACKAGE / rel) == checksum, "Scientific source changed in v2: " + rel)
    if plan["version"] == LEGACY_VERSION:
        require(plan["request"]["package_hashes"] == legacy["files"], "Original v1 plan source hashes changed.")
        old_package = PACKAGE.parent / "b124_same_schedule_v1"
        require(old_package.is_dir() and not old_package.is_symlink()
                and package_hashes(old_package) == legacy["files"],
                "Keep the original b124_same_schedule_v1 package unchanged for existing workers and provenance.")
    else:
        require(plan["version"] == VERSION and plan["request"]["package_hashes"] == package_hashes(), "Frozen package/plan changed.")
    require(plan["request"]["version"] == plan["version"], "Frozen experiment version mismatch.")
    out = Path(plan["request"]["output_root"])
    require(out.parent == Path(plan["request"]["suite_root"]) and out.name == DEFAULT_OUT,
            "Frozen experiment path changed.")
    require(plan["request"]["controls_plan_sha256"] == CONTROLS_PLAN_SHA
            and plan["request"]["manifest_sha256"] == MANIFEST_SHA, "Frozen source identifiers changed.")
    require([(j["B"], j["seed"]) for j in plan["jobs"]] == [(b, s) for b in BUDGETS for s in (8, 77)], "Six-job matrix changed.")
    for job in plan["jobs"]:
        gpu = 2 if job["seed"] == 8 else 3
        require(job["physical_gpu"] == gpu and job["gpu_uuid"] == plan["request"]["gpu_uuids"][str(gpu)], "Assigned GPU changed.")
        folder = owned(job["job_dir"], out)
        require(folder == out / job["job_id"] and job["snapshot"] == str(folder / "source_snapshot")
                and job["manifest"] == str(folder / "manifest.csv"), "Frozen job/source paths changed.")
        definition = owned(folder / "job_definition.json", out)
        require(checked_sha(definition) == job["job_definition_sha256"], "Job definition hash changed.")
        expected = read(definition)
        expected["job_definition_sha256"] = job["job_definition_sha256"]
        expected["spec"]["nrg1_protocol_sha256"] = job["job_definition_sha256"]
        require(expected == job and checked_sha(job["manifest"]) == MANIFEST_SHA, "Frozen job/manifest differs.")
        for name, checksum in job["runtime_hashes"].items():
            require(checked_sha(owned(Path(job["snapshot"]) / name, out)) == checksum, "Frozen native runtime differs: " + name)


def worker_env(job=None, phase="check"):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=job["gpu_uuid"] if phase == "train" else "",
               PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
    if job is not None:
        env["PYTHONHASHSEED"] = str(job["seed"])
    if phase != "train":
        env.update(OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", MKL_NUM_THREADS="4", NUMEXPR_NUM_THREADS="4")
    return env


def run_worker(plan, job_id, phase):
    verify_plan(plan)
    job = next(j for j in plan["jobs"] if j["job_id"] == job_id)
    folder = Path(job["job_dir"])
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == (job["gpu_uuid"] if phase == "train" else ""),
            "Worker GPU visibility does not match its frozen assignment.")
    with (folder / ("." + phase + ".lock")).open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if phase != "train":
                try:
                    os.nice(10)
                except OSError:
                    pass
            if phase == "check":
                from b124_training import verify_job
                result = verify_job(job, cpu_only=True)
                write(folder / "preflight.json", result)
                print("[CHECK PASS]", job_id, "Train900 verified; optimizer updates=0; CUDA hidden", flush=True)
            elif phase == "train":
                # Recheck just before CUDA initialization; no time-only release assumptions.
                gate = inspect_gpu_ready(plan["request"]["suite_root"], job["physical_gpu"], job["gpu_uuid"])
                require(gate["state"] == "ready", "GPU release changed before worker start: " + gate["reason"])
                from b124_training import train_job
                train_job(job)
            else:
                require(phase == "test", "Unknown worker phase.")
                gate = inspect_cpu_dependencies(plan["request"]["suite_root"])
                require(gate["state"] == "ready", "CPU dependencies changed before evaluation: " + gate["reason"])
                from b124_evaluation import evaluate_job
                result = evaluate_job(job, read(folder / "training_result.json"), split="test")
                write(folder / "evaluation_test_result.json", result)
        except BaseException as exc:
            write(folder / (phase + "_error.json"), dict(state="failed", phase=phase, job_id=job_id,
                  time_utc=now(), type=type(exc).__name__, error=str(exc)))
            raise


def start_worker(plan, job, phase):
    folder = Path(job["job_dir"])
    console = folder / (phase + ".log")
    cmd = [sys.executable, str(PACKAGE / "run_b124_gpu23.py"), "--worker", phase,
           "--job", job["job_id"], "--plan", str(Path(plan["request"]["output_root"]) / "plan.json")]
    with owned(console, Path(plan["request"]["output_root"])).open("ab", buffering=0) as log:
        p = subprocess.Popen(cmd, cwd=str(PACKAGE), env=worker_env(job, phase), stdin=subprocess.DEVNULL,
                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
    write(folder / (phase + "_process.json"), dict(pid=p.pid, job_id=job["job_id"], phase=phase,
          started_at=now(), console=str(console)))
    print(f"[START] {job['job_id']} {phase} " +
          (f"physical_GPU={job['physical_gpu']}" if phase == "train" else "CPU/threads=4") +
          f" pid={p.pid}; log={console}", flush=True)
    return p


def valid_own_receipt(job, phase):
    folder = Path(job["job_dir"])
    if phase == "check":
        path = folder / "preflight.json"
        if not path.is_file():
            return False
        r = read(path)
        require(r.get("state") == "verified" and r.get("seed") == job["seed"]
                and r.get("B") == job["B"] and r.get("effective_B") == job["B"]
                and r.get("verified_training_arrays") == 900 and r.get("optimizer_updates") == 0
                and r.get("cpu_only_preflight") is True and r.get("manifest_sha256") == MANIFEST_SHA,
                "Own Train900 preflight receipt differs from the frozen job.")
        return True
    path = folder / ("training_result.json" if phase == "train" else "evaluation_test_result.json")
    if not path.is_file():
        return False
    r = read(path)
    require(r.get("state") == "completed" and r.get("job_id") == job["job_id"] and
            r.get("B") == job["B"] and r.get("seed") == job["seed"], "Own receipt identity/state mismatch.")
    if phase == "train":
        require(r.get("actual_timesteps") == FINAL_STEPS and r.get("status", {}).get("ppo_epoch_counter") == 19532,
                "Own training receipt did not finish the matched protocol.")
        require(Path(r["final_model"]).resolve().is_relative_to(folder.resolve()) and
                checked_sha(r["final_model"]) == r["final_model_sha256"], "Own checkpoint is missing or changed.")
    else:
        require(r.get("n_maps") == 1220 and r.get("split") == "test" and r.get("optimizer_updates") == 0,
                "Own evaluation is not the final full Test.")
        t = read(folder / "training_result.json")
        require(r.get("checkpoint", {}).get("sha256") == t.get("final_model_sha256") and
                r.get("checkpoint", {}).get("num_timesteps") == FINAL_STEPS,
                "Own evaluation is not bound to this job's completed 40M checkpoint.")
        require(r.get("device") == "cpu" and r.get("torch_threads") == 4,
                "Own evaluation CPU/thread protocol changed.")
        require({"raw_per_map.csv", "refined_per_map.csv", "refinement_audit_per_map.csv", "summary.json",
                 "identity.json", "budget_guard_audit.json"}.issubset(r.get("files", {})),
                "Own evaluation receipt omits required Raw/Refined audit files.")
        for name, checksum in r["files"].items():
            require(checked_sha(owned(folder / "evaluation" / "test" / name, folder)) == checksum,
                    "Own evaluated artifact changed: " + name)
    return True


UPLOAD_PRUNED_DIRECTORIES = frozenset({"resume", "maps", "tensorboard", "__pycache__"})


def _read_upload_source(base, relative, tail=False):
    """Open every path component without following symlinks (Linux server)."""
    base, relative = Path(base), Path(relative)
    require(not relative.is_absolute() and ".." not in relative.parts,
            "Upload source escaped its base directory.")
    directory_fd = os.open(base, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for component in relative.parts[:-1]:
            next_fd = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                              dir_fd=directory_fd)
            os.close(directory_fd)
            directory_fd = next_fd
        fd = os.open(relative.name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory_fd)
        with os.fdopen(fd, "rb") as source:
            info = os.fstat(source.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise OSError("Upload source is not a regular file: " + str(relative))
            if tail:
                source.seek(max(0, info.st_size - 160_000))
                lines = source.read().decode(errors="replace").splitlines()[-240:]
                return ("\n".join(lines) + "\n").encode("utf-8")
            return source.read()
    finally:
        os.close(directory_fd)


def _upload_sources(out, omissions):
    """Prune volatile trees before descent; vanished files are observational."""
    def walk_error(exc):
        omissions.append(dict(path=str(getattr(exc, "filename", "")), type=type(exc).__name__, error=str(exc)))

    for directory, dirs, files in os.walk(out, topdown=True, followlinks=False, onerror=walk_error):
        current = Path(directory)
        try:
            if current.is_symlink():
                dirs[:] = []
                continue
            retained = []
            for name in sorted(dirs):
                if name.lower() in UPLOAD_PRUNED_DIRECTORIES or ".writing." in name:
                    continue
                path = current / name
                try:
                    if not path.is_symlink():
                        retained.append(name)
                except OSError as exc:
                    walk_error(exc)
            dirs[:] = retained
        except OSError as exc:
            dirs[:] = []
            walk_error(exc)
            continue
        for name in sorted(files):
            path = current / name
            if ".writing." in name or path.suffix not in (".json", ".csv", ".log"):
                continue
            relative = path.relative_to(out)
            try:
                if path.is_symlink():
                    continue
                data = _read_upload_source(out, relative, tail=path.suffix == ".log")
            except OSError as exc:
                omissions.append(dict(path=relative.as_posix(), type=type(exc).__name__, error=str(exc)))
                continue
            archive_name = ("console_tails/" + relative.as_posix() + ".txt"
                            if path.suffix == ".log" else relative.as_posix())
            yield archive_name, data


def make_upload(plan):
    """Best-effort atomic diagnostic ZIP; failure never changes worker state."""
    out = Path(plan["request"]["output_root"])
    target = out / "NEXT_UPLOAD.zip"
    temp = out / ("NEXT_UPLOAD.writing." + str(os.getpid()) + ".zip")
    omissions = []
    created_temp = False
    try:
        fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        created_temp = True
        with os.fdopen(fd, "wb") as destination:
            with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
                for name, data in _upload_sources(out, omissions):
                    # Output I/O is deliberately outside the per-input OSError
                    # handler: a full disk must not replace the previous good ZIP.
                    archive.writestr(name, data)
                for name in ("PACKAGE_SHA256.json", "README_KO.md", "PROTOCOL_REVIEW.md"):
                    try:
                        data = _read_upload_source(PACKAGE, Path(name))
                    except OSError as exc:
                        omissions.append(dict(path="package_reference/" + name,
                                              type=type(exc).__name__, error=str(exc)))
                        continue
                    archive.writestr("package_reference/" + name, data)
                archive.writestr("upload_inventory_notes.json", json.dumps(dict(
                    generated_at=now(), pruned_directories=sorted(UPLOAD_PRUNED_DIRECTORIES),
                    skipped_sources=omissions), indent=2, sort_keys=True) + "\n")
        os.replace(temp, target)
        if omissions:
            print(f"[UPLOAD INPUTS SKIPPED] {len(omissions)} unavailable input(s); details in upload_inventory_notes.json",
                  flush=True)
        return str(target)
    except Exception as exc:
        print("[UPLOAD SKIPPED]", type(exc).__name__ + ":", str(exc),
              "Previous NEXT_UPLOAD.zip, if present, is retained; workers continue.", flush=True)
        return None
    finally:
        try:
            if created_temp:
                temp.unlink(missing_ok=True)
        except OSError:
            pass


def safe_make_upload(plan):
    """Protect callers, including exception handling, from future ZIP changes."""
    try:
        result = make_upload(plan)
        if result:
            print("[UPLOAD]", result, flush=True)
        return result
    except Exception as exc:
        print("[UPLOAD SKIPPED]", type(exc).__name__ + ":", str(exc),
              "Archive failure does not stop training.", flush=True)
        return None


def _failure_scope(failure):
    if not isinstance(failure, dict):
        return "training"
    if failure.get("scope") in ("training", "evaluation", "gpu"):
        return failure["scope"]
    phase = str(failure.get("phase", "")).lower()
    if phase in ("test", "validation", "evaluation", "cpu_dependency", "evaluation_gate"):
        return "evaluation"
    if phase == "gpu_dependency" and failure.get("physical_gpu") in GPUS:
        return "gpu"
    return "training"


def supervise(plan):
    out, suite = Path(plan["request"]["output_root"]), Path(plan["request"]["suite_root"])
    with (out / ".run.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify_plan(plan)
        previous = read(out / "status.json") if (out / "status.json").is_file() else {}
        failed = deepcopy(previous.get("failures", []))
        require(isinstance(failed, list), "Previous failure history is malformed; preserve status.json.")
        active = adopt_existing_workers(plan)
        for failure in existing_phase_failures(plan, active):
            if failure not in failed:
                failed.append(failure)
        last_states = {}
        last_upload = 0.0
        trained, evaluated = set(), set()
        previous_errors = deepcopy(previous.get("previous_supervisor_errors", []))
        if previous.get("error"):
            previous_errors.append({k: previous.get(k) for k in
                ("state", "error", "error_type", "finished_at", "supervisor_pid")})
        status = dict(version=VERSION, state="preflight", supervisor_pid=os.getpid(),
                      started_at=previous.get("started_at", now()), supervisor_started_at=now(),
                      trained=[], evaluated=[], active=[], gates={}, failures=failed,
                      previous_supervisor_errors=previous_errors)

        def record_failure(phase, *, job=None, scope=None, error=None, **details):
            item = dict(phase=phase, scope=scope or ("evaluation" if phase == "test" else "training"),
                        recorded_at=now(), **details)
            if job is not None:
                item.update(job_id=job["job_id"], physical_gpu=job["physical_gpu"])
            if error is not None:
                item.update(error=str(error), error_type=type(error).__name__)
            signature = {k: v for k, v in item.items() if k != "recorded_at"}
            if not any(isinstance(old, dict) and
                       {k: v for k, v in old.items() if k != "recorded_at"} == signature for old in failed):
                failed.append(item)
            label = "[EVALUATION PAUSED]" if item["scope"] == "evaluation" else "[TRAINING PAUSED]"
            print(label, item.get("job_id", "dependencies"), phase, item.get("error", item.get("reason", "failed")),
                  "Existing workers are preserved.", flush=True)

        def pauses():
            unresolved = [f for f in failed if not isinstance(f, dict) or not f.get("resolved", False)]
            training = any(_failure_scope(f) == "training" for f in unresolved)
            evaluation = any(_failure_scope(f) == "evaluation" for f in unresolved)
            blocked = {f["physical_gpu"]: f for f in unresolved
                       if isinstance(f, dict) and _failure_scope(f) == "gpu" and f.get("physical_gpu") in GPUS}
            return training, evaluation, blocked

        def receipt(job, phase):
            try:
                valid = valid_own_receipt(job, phase)
                if valid and phase == "test":
                    require(job["job_id"] in trained, "Evaluation without completed own training.")
                return valid
            except Exception as exc:
                record_failure(phase, job=job, error=exc, source="receipt_validation")
                return False

        def finish_worker(process, job, phase):
            if process.returncode != 0:
                record_failure(phase, job=job, returncode=process.returncode, source="worker_exit")
                return
            before = len(failed)
            if not receipt(job, phase):
                if len(failed) == before:
                    record_failure(phase, job=job, error=RuntimeError("Worker exited without its complete receipt."),
                                   source="worker_exit")
                return
            if phase == "train":
                trained.add(job["job_id"])
            elif phase == "test":
                evaluated.add(job["job_id"])
            print("[DONE]", job["job_id"], phase, flush=True)

        def save_status(gates=None):
            training_paused, evaluation_paused, blocked = pauses()
            status.update(updated_at=now(), trained=sorted(trained), evaluated=sorted(evaluated), failures=failed,
                          training_paused=training_paused, evaluation_paused=evaluation_paused,
                          blocked_training_gpus={str(g): f for g, f in blocked.items()},
                          active=[dict(pid=p.pid, job_id=j["job_id"], phase=ph,
                                       physical_gpu=j["physical_gpu"] if ph == "train" else None)
                                  for p, (j, ph) in active.items()])
            if gates is not None:
                status["gates"] = gates
            write(out / "status.json", status)

        try:
            # A malformed evaluation receipt pauses evaluation only. Verified
            # receipts never release a still-live adopted worker's resource.
            for job in plan["jobs"]:
                if receipt(job, "train"):
                    trained.add(job["job_id"])
                if receipt(job, "test"):
                    evaluated.add(job["job_id"])
            save_status()
            # Finish any adopted check before starting another CPU preflight.
            for p, (job, phase) in list(active.items()):
                if phase != "check":
                    continue
                while p.poll() is None:
                    time.sleep(2)
                active.pop(p)
                finish_worker(p, job, phase)
            # Fresh processes avoid mutable import state between budgets. A
            # verified receipt or adopted worker must not trigger duplicate work.
            for job in plan["jobs"]:
                training_paused, _, blocked = pauses()
                if training_paused:
                    break
                if (job["physical_gpu"] in blocked or job["job_id"] in trained or
                        any(j["job_id"] == job["job_id"] for j, _ in active.values())):
                    continue
                if receipt(job, "check"):
                    continue
                if pauses()[0]:
                    break
                try:
                    p = start_worker(plan, job, "check")
                except Exception as exc:
                    record_failure("check", job=job, error=exc, source="worker_start")
                    break
                active[p] = (job, "check")
                save_status()
                while p.poll() is None:
                    time.sleep(2)
                active.pop(p)
                finish_worker(p, job, "check")
            status["state"] = "waiting_or_running"
            save_status()
            print("[QUEUED] GPU2: B1/B2/B4 seed8; GPU3: B1/B2/B4 seed77; independent training/evaluation gates", flush=True)
            while True:
                changed = False
                for p, (job, phase) in list(active.items()):
                    if p.poll() is None:
                        continue
                    active.pop(p)
                    finish_worker(p, job, phase)
                    changed = True
                training_paused, evaluation_paused, blocked = pauses()
                gates = {}
                if not training_paused:
                    for gpu in GPUS:
                        if gpu in blocked:
                            gates[f"GPU{gpu}"] = _gate("failed", "Persisted GPU dependency failure requires investigation.",
                                                        failure=blocked[gpu])
                            continue
                        if any(j["physical_gpu"] == gpu and ph == "train" for j, ph in active.values()):
                            continue
                        candidates = [j for j in plan["jobs"] if j["physical_gpu"] == gpu and j["job_id"] not in trained]
                        if not candidates:
                            continue
                        job = candidates[0]
                        if any(j["job_id"] == job["job_id"] for j, _ in active.values()):
                            continue
                        try:
                            gate = inspect_gpu_ready(suite, gpu, job["gpu_uuid"])
                            require(gate.get("state") in ("ready", "waiting", "failed"), "Unknown GPU dependency state.")
                        except Exception as exc:
                            gate = _gate("failed", str(exc), error_type=type(exc).__name__)
                        gates[f"GPU{gpu}"] = gate
                        if gate["state"] == "failed":
                            record_failure("gpu_dependency", scope="gpu", physical_gpu=gpu, reason=gate["reason"], gate=gate)
                            changed = True
                            continue
                        if gate["state"] == "ready":
                            try:
                                active[start_worker(plan, job, "train")] = (job, "train")
                            except Exception as exc:
                                record_failure("train", job=job, error=exc, source="worker_start")
                                changed = True
                                break
                            changed = True
                # Evaluation failures are not training failures. Conversely,
                # completed jobs can still be evaluated after training pauses.
                _, evaluation_paused, _ = pauses()
                if evaluation_paused:
                    gates["CPU"] = _gate("paused", "Evaluation failure is retained; no further CPU evaluation will start.")
                elif not any(ph in ("test", "check") for _, ph in active.values()):
                    active_ids = {j["job_id"] for j, _ in active.values()}
                    candidates = [j for j in plan["jobs"] if j["job_id"] in trained and
                                  j["job_id"] not in evaluated and j["job_id"] not in active_ids]
                    if candidates:
                        try:
                            gate = inspect_cpu_dependencies(suite)
                            require(gate.get("state") in ("ready", "waiting", "failed"), "Unknown CPU dependency state.")
                        except Exception as exc:
                            gate = _gate("failed", str(exc), error_type=type(exc).__name__)
                        gates["CPU"] = gate
                        if gate["state"] == "failed":
                            record_failure("cpu_dependency", scope="evaluation", reason=gate["reason"], gate=gate)
                            changed = True
                        elif gate["state"] == "ready":
                            job = candidates[0]
                            try:
                                active[start_worker(plan, job, "test")] = (job, "test")
                            except Exception as exc:
                                record_failure("test", job=job, error=exc, source="worker_start")
                            changed = True
                for name, gate in gates.items():
                    identity = json.dumps(gate, sort_keys=True)
                    if last_states.get(name) != identity:
                        print("[DEPENDENCY]", name, gate["state"], gate["reason"],
                              ("pending=" + str(gate["pending"])) if "pending" in gate else "", flush=True)
                        last_states[name] = identity
                training_paused, evaluation_paused, blocked = pauses()
                terminal = None
                if not active:
                    if len(trained) == len(plan["jobs"]):
                        if len(evaluated) == len(plan["jobs"]):
                            terminal = "completed" if not (training_paused or evaluation_paused or blocked) else "completed_with_recorded_failures"
                        elif evaluation_paused:
                            terminal = "training_completed_evaluation_pending"
                    else:
                        pending = [j for j in plan["jobs"] if j["job_id"] not in trained]
                        cannot_train = training_paused or all(j["physical_gpu"] in blocked for j in pending)
                        no_evaluation_work = evaluation_paused or trained.issubset(evaluated)
                        if cannot_train and no_evaluation_work:
                            terminal = "training_blocked"
                if terminal:
                    status.update(state=terminal, finished_at=now())
                else:
                    status["state"] = ("training_running_evaluation_paused" if evaluation_paused
                                       else "waiting_or_running")
                save_status(gates)
                if changed or time.monotonic() - last_upload > 600:
                    safe_make_upload(plan)
                    last_upload = time.monotonic()
                if terminal:
                    if terminal == "completed":
                        print("[ALL DONE] All six training jobs and final CPU evaluations have verified receipts.", flush=True)
                    else:
                        print("[QUEUE PAUSED]", terminal, "Failure history and completed outputs are retained.", flush=True)
                    safe_make_upload(plan)
                    return
                time.sleep(10)
        except BaseException as exc:
            # Deliberately leave all child processes untouched. Their own locks prevent duplicates.
            status.update(state="failed", error=str(exc), error_type=type(exc).__name__, finished_at=now(), failures=failed,
                          still_running=[dict(pid=p.pid, job_id=j["job_id"], phase=ph)
                                         for p, (j, ph) in active.items() if p.poll() is None])
            write(out / "status.json", status)
            safe_make_upload(plan)
            print("[STOP]", str(exc), flush=True)
            raise


def manager_scripts():
    return [PACKAGE / "run_b124_gpu23.py", PACKAGE.parent / "b124_same_schedule_v1" / "run_b124_gpu23.py"]


def adopt_existing_workers(plan):
    from b124_handoff import adopt_workers
    return adopt_workers(plan, manager_scripts(), valid_own_receipt)


def existing_phase_failures(plan, active):
    from b124_handoff import orphaned_phase_failures
    failures = orphaned_phase_failures(plan, active, valid_own_receipt)
    handoff_path = Path(plan["request"]["output_root"]) / "manager_handoff_v2.json"
    if handoff_path.is_file():
        report = read(handoff_path)
        jobs = {j["job_id"]: j for j in plan["jobs"]}
        running = {(j["job_id"], phase) for j, phase in active.values()}
        observed = report.get("observed_workers", []) + report.get("adopted_workers", [])
        for old in observed:
            key = (old.get("job_id"), old.get("phase"))
            if key in running or key[0] not in jobs or key[1] not in ("check", "train", "test"):
                continue
            try:
                if valid_own_receipt(jobs[key[0]], key[1]):
                    continue
                error = "Worker observed during handoff exited without a valid receipt. No automatic rerun."
            except Exception as exc:
                error = str(exc)
            failure = dict(job_id=key[0], phase=key[1], source="observed_handoff_attempt", error=error)
            if failure not in failures:
                failures.append(failure)
    return failures


def launch(suite_root, foreground=False, upgrade_v1=False):
    from b124_handoff import discover_owned, stop_exact_supervisor, require_run_lock_released
    suite_root = Path(suite_root).resolve()
    require(suite_root.is_dir(), "The original server suite directory is unavailable.")
    verify_package()
    out = suite_root / DEFAULT_OUT
    owned(out, out).mkdir(exist_ok=True)
    with (out / ".launch.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        plan = prepare(suite_root, out)
        original_plan_sha = sha(out / "plan.json")
        records = discover_owned(plan, manager_scripts())
        supervisors = [p for p in records if p["role"] == "supervise"]
        require(len(supervisors) <= 1, "Multiple supervisors found for this plan; no process was signalled.")
        if supervisors and supervisors[0]["script"] == str(PACKAGE / "run_b124_gpu23.py"):
            print("[MANAGER V2 ALREADY RUNNING] supervisor PID:", supervisors[0]["pid"])
            print("Status:", out / "status.json")
            return
        # Validate current live worker identities before signalling the old manager.
        # Reconcile again after it exits: it might launch a worker during handoff.
        observed = adopt_existing_workers(plan)
        handoff = dict(version=VERSION, requested_at=now(), original_plan_sha256=original_plan_sha,
                       v2_package_sha256=sha(PACKAGE / "PACKAGE_SHA256.json"),
                       workers_signalled=0, original_plan_modified=False,
                       observed_workers=[dict(pid=p.pid, job_id=j["job_id"], phase=ph)
                                         for p, (j, ph) in observed.items()])
        if supervisors:
            require(upgrade_v1, "The original v1 supervisor is running. Use UPGRADE_OR_START_GPU23.sh for identity-checked handoff.")
            old = supervisors[0]
            require(old["script"] == str(PACKAGE.parent / "b124_same_schedule_v1" / "run_b124_gpu23.py"),
                    "Unexpected supervisor source; no process was signalled.")
            handoff["state"] = "prepared"
            write(out / "manager_handoff_v2.json", handoff)
            handoff["old_supervisor"] = stop_exact_supervisor(old, old["script"], out / "plan.json")
            print("[HANDOFF] stopped only verified v1 supervisor PID", old["pid"],
                  "; training/evaluation workers were not signalled", flush=True)
        require_run_lock_released(out)
        adopted = adopt_existing_workers(plan)
        require(sha(out / "plan.json") == original_plan_sha, "Frozen plan changed during handoff; no replacement started.")
        handoff.update(state="ready", reconciled_at=now(),
                       adopted_workers=[dict(pid=p.pid, job_id=j["job_id"], phase=ph)
                                        for p, (j, ph) in adopted.items()],
                       orphaned_phase_failures=existing_phase_failures(plan, adopted))
        write(out / "manager_handoff_v2.json", handoff)
        if foreground:
            supervise(plan)
            return
        console = out / ("console_v2_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + str(os.getpid()) + ".log")
        with console.open("ab", buffering=0) as log:
            p = subprocess.Popen([sys.executable, str(PACKAGE / "run_b124_gpu23.py"), "--supervise",
                                  "--plan", str(out / "plan.json")], cwd=str(PACKAGE), env=worker_env(),
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True, close_fds=True)
        write(out / "launch_v2.json", dict(pid=p.pid, console=str(console), started_at=now(), plan_sha256=original_plan_sha,
                                            manager_version=VERSION, package_sha256=sha(PACKAGE / "PACKAGE_SHA256.json")))
        print("[MANAGER V2 STARTED] B124 supervisor PID:", p.pid)
        print("Physical GPUs: 2, 3 only; one training job per GPU. Original experiment output and frozen plan are retained.")
        print("Queue: GPU2 B1/B2/B4 seed8; GPU3 B1/B2/B4 seed77.")
        print("Each GPU waits for all its controls training receipts and no active compute process.")
        print("New CPU evaluations wait for controls and beta evaluations, then run one at a time.")
        print("Console:", console)
        print("Inspect progress: tail -n 80 -f", console)
        print("Next upload:", out / "NEXT_UPLOAD.zip")
        print("Active old workers are adopted; no completed training is repeated.")
        print("[START] ... check is in this console; [CHECK PASS] is in each job's check.log.")
        print("[QUEUED] confirms preflights/retained workers are reconciled. Evaluation failures pause only evaluations.")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite-root", default=str(PACKAGE.parent))
    p.add_argument("--foreground", action="store_true")
    p.add_argument("--upgrade-v1", action="store_true", help="Replace only the verified v1 supervisor, preserve/adopt its workers and frozen plan")
    p.add_argument("--supervise", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--worker", choices=("check", "train", "test"), help=argparse.SUPPRESS)
    p.add_argument("--job", help=argparse.SUPPRESS)
    p.add_argument("--plan", help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.worker:
        require(args.plan is not None and args.job is not None, "Worker requires a frozen plan and job.")
        run_worker(read(args.plan), args.job, args.worker)
    elif args.supervise:
        require(args.plan is not None, "Supervisor requires a frozen plan.")
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        supervise(read(args.plan))
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        launch(args.suite_root, args.foreground, args.upgrade_v1)


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        print("[STOP]", type(exc).__name__ + ":", str(exc), file=sys.stderr, flush=True)
        traceback.print_exc()
        sys.exit(1)
