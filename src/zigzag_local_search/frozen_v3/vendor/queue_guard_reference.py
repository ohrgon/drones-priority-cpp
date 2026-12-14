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
import subprocess
import sys
import time
import traceback
import zipfile

VERSION = "b124_matched_seed8_77_gpu23_after_controls_v1_20261129"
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


def package_hashes():
    result = {}
    for path in sorted(PACKAGE.rglob("*")):
        if not path.is_file() or path.suffix not in (".py", ".json", ".sh"):
            continue
        rel = path.relative_to(PACKAGE)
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
        for name in ("launcher_progress.json", "experiment_status.json"):
            p = root / name
            if p.is_file():
                for failure in read(p).get("failures", []):
                    jid = failure.get("job", failure.get("job_id")) if isinstance(failure, dict) else None
                    if jid in job_ids or jid is None:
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
            return _gate("waiting", "Waiting for controls receipts.", pending=waiting, physical_gpu=physical_gpu)
        return _gate("ready", "All assigned controls receipts verified.", physical_gpu=physical_gpu,
                     evaluation_required=bool(require_evaluation))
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
    require(plan["version"] == VERSION and plan["request"]["package_hashes"] == package_hashes(), "Frozen package/plan changed.")
    out = Path(plan["request"]["output_root"])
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


def make_upload(plan):
    out = Path(plan["request"]["output_root"])
    target = out / "NEXT_UPLOAD.zip"
    temp = out / ("NEXT_UPLOAD.writing." + str(os.getpid()) + ".zip")
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(out.rglob("*")):
            if not p.is_file() or p.is_symlink():
                continue
            rel = p.relative_to(out)
            if "maps" in rel.parts or "__pycache__" in rel.parts or ".writing." in p.name:
                continue
            if p.suffix in (".json", ".csv"):
                z.write(p, rel.as_posix())
            elif p.suffix == ".log":
                # Bounded tail; do not copy ever-growing TensorBoard/training consoles.
                with p.open("rb") as f:
                    f.seek(max(0, p.stat().st_size - 160_000))
                    tail = f.read().decode(errors="replace").splitlines()[-240:]
                z.writestr("console_tails/" + rel.as_posix() + ".txt", "\n".join(tail) + "\n")
        for name in ("PACKAGE_SHA256.json", "README_KO.md", "PROTOCOL_REVIEW.md"):
            z.write(PACKAGE / name, "package_reference/" + name)
    os.replace(temp, target)
    return str(target)


def supervise(plan):
    out, suite = Path(plan["request"]["output_root"]), Path(plan["request"]["suite_root"])
    with (out / ".run.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        existing = process_records("run_b124_gpu23.py", out)
        require(not any("--worker" in p["args"] for p in existing),
                "A previous B worker is still running. Wait for it to exit before resuming this supervisor.")
        verify_plan(plan)
        active = {}
        failed = []
        last_states = {}
        last_upload = 0.0
        trained, evaluated = set(), set()
        status = dict(version=VERSION, state="preflight", supervisor_pid=os.getpid(), started_at=now(),
                      trained=[], evaluated=[], active=[], gates={}, failures=[])
        write(out / "status.json", status)
        try:
            # Six fresh processes prevent mutable native import/guard state from leaking between budgets.
            for job in plan["jobs"]:
                p = start_worker(plan, job, "check")
                while p.poll() is None:
                    time.sleep(2)
                require(p.returncode == 0, "Preflight failed: " + job["job_id"] + "; preserve its check.log.")
            for job in plan["jobs"]:
                if valid_own_receipt(job, "train"):
                    trained.add(job["job_id"])
                if valid_own_receipt(job, "test"):
                    require(job["job_id"] in trained, "Evaluation without completed own training.")
                    evaluated.add(job["job_id"])
            status["state"] = "waiting_or_running"
            write(out / "status.json", status)
            print("[QUEUED] GPU2: B1/B2/B4 seed8; GPU3: B1/B2/B4 seed77; final-only CPU Raw+Refined", flush=True)
            while len(evaluated) < len(plan["jobs"]):
                changed = False
                for p, (job, phase) in list(active.items()):
                    if p.poll() is None:
                        continue
                    active.pop(p)
                    if p.returncode == 0:
                        require(valid_own_receipt(job, phase), "Worker exited without its complete receipt.")
                        (trained if phase == "train" else evaluated).add(job["job_id"])
                        print("[DONE]", job["job_id"], phase, flush=True)
                    else:
                        failed.append(dict(job_id=job["job_id"], phase=phase, returncode=p.returncode, finished_at=now()))
                        print("[STOP NEW WORK]", job["job_id"], phase, "failed; other already running B workers are preserved", flush=True)
                    changed = True
                if failed and not active:
                    raise RuntimeError("A new B worker failed. No remaining job was started; existing outputs are retained.")
                gates = {}
                if not failed:
                    for gpu in GPUS:
                        if any(j["physical_gpu"] == gpu and ph == "train" for j, ph in active.values()):
                            continue
                        candidates = [j for j in plan["jobs"] if j["physical_gpu"] == gpu and j["job_id"] not in trained]
                        if not candidates:
                            continue
                        job = candidates[0]
                        gate = inspect_gpu_ready(suite, gpu, job["gpu_uuid"])
                        gates[f"GPU{gpu}"] = gate
                        require(gate["state"] != "failed", f"Controls dependency failed for GPU{gpu}: " + gate["reason"])
                        if gate["state"] == "ready":
                            active[start_worker(plan, job, "train")] = (job, "train")
                            changed = True
                    if not any(ph == "test" for j, ph in active.values()):
                        candidates = [j for j in plan["jobs"] if j["job_id"] in trained and j["job_id"] not in evaluated]
                        if candidates:
                            gate = inspect_cpu_dependencies(suite)
                            gates["CPU"] = gate
                            require(gate["state"] != "failed", "CPU dependency failed: " + gate["reason"])
                            if gate["state"] == "ready":
                                job = candidates[0]
                                active[start_worker(plan, job, "test")] = (job, "test")
                                changed = True
                for name, gate in gates.items():
                    identity = json.dumps(gate, sort_keys=True)
                    if last_states.get(name) != identity:
                        print("[DEPENDENCY]", name, gate["state"], gate["reason"],
                              ("pending=" + str(gate["pending"])) if "pending" in gate else "", flush=True)
                        last_states[name] = identity
                status.update(updated_at=now(), trained=sorted(trained), evaluated=sorted(evaluated),
                              active=[dict(pid=p.pid, job_id=j["job_id"], phase=ph, physical_gpu=j["physical_gpu"] if ph == "train" else None)
                                      for p, (j, ph) in active.items()], gates=gates, failures=failed)
                write(out / "status.json", status)
                if changed or time.monotonic() - last_upload > 600:
                    print("[UPLOAD]", make_upload(plan), flush=True)
                    last_upload = time.monotonic()
                if len(evaluated) < len(plan["jobs"]):
                    time.sleep(10)
            status.update(state="completed", finished_at=now(), active=[])
            write(out / "status.json", status)
            print("[ALL DONE]", make_upload(plan), flush=True)
        except BaseException as exc:
            # Deliberately leave all child processes untouched. Their own locks prevent duplicates.
            status.update(state="failed", error=str(exc), error_type=type(exc).__name__, finished_at=now(), failures=failed,
                          still_running=[dict(pid=p.pid, job_id=j["job_id"], phase=ph)
                                         for p, (j, ph) in active.items() if p.poll() is None])
            write(out / "status.json", status)
            make_upload(plan)
            print("[STOP]", str(exc), flush=True)
            raise


def launch(suite_root, foreground=False):
    suite_root = Path(suite_root).resolve()
    require(suite_root.is_dir(), "The original server suite directory is unavailable.")
    out = suite_root / DEFAULT_OUT
    owned(out, out).mkdir(exist_ok=True)
    with (out / ".launch.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        active = process_records("run_b124_gpu23.py", out)
        supervisors = [p for p in active if "--supervise" in p["args"]]
        if supervisors:
            print("Already running; supervisor PID:", supervisors[0]["pid"])
            print("Status:", out / "status.json")
            return
        require(not any("--worker" in p["args"] for p in active), "A previous own worker is still running; do not launch a duplicate.")
        plan = prepare(suite_root, out)
        if foreground:
            supervise(plan)
            return
        console = out / ("console_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + str(os.getpid()) + ".log")
        with console.open("ab", buffering=0) as log:
            p = subprocess.Popen([sys.executable, str(PACKAGE / "run_b124_gpu23.py"), "--supervise",
                                  "--plan", str(out / "plan.json")], cwd=str(PACKAGE), env=worker_env(),
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True, close_fds=True)
        write(out / "launch.json", dict(pid=p.pid, console=str(console), started_at=now(), plan_sha256=sha(out / "plan.json")))
        print("Started B124 waiting launcher PID:", p.pid)
        print("Physical GPUs: 2, 3 only; one training job per GPU; existing controls are not modified.")
        print("Queue: GPU2 B1/B2/B4 seed8; GPU3 B1/B2/B4 seed77.")
        print("Each GPU waits for all its controls training receipts and no active compute process.")
        print("New CPU evaluations wait for controls and beta evaluations, then run one at a time.")
        print("Console:", console)
        print("Inspect progress: tail -n 80 -f", console)
        print("Next upload:", out / "NEXT_UPLOAD.zip")
        print("[QUEUED] in the console confirms all six Train900 preflights passed. [STOP] needs investigation.")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite-root", default=str(PACKAGE.parent))
    p.add_argument("--foreground", action="store_true")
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
        launch(args.suite_root, args.foreground)


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        print("[STOP]", type(exc).__name__ + ":", str(exc), file=sys.stderr, flush=True)
        traceback.print_exc()
        sys.exit(1)
