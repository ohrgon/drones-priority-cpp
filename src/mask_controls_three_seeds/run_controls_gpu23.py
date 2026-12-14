#!/usr/bin/env python3
"""Matched-schedule No-mask/Boundary-only, seeds 8/42/77, physical GPUs 2/3.

Default phase is check: no policy construction, optimizer update or old-model load.
--phase all verifies all jobs, trains the six fresh models, and evaluates final
40M checkpoints on Test1220. Each GPU runs one training job at a time. Completed
jobs can be evaluated on CPU while the next training job uses that GPU.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import zipfile

import controls_continuation as ref

VERSION = "drones_matched_masks_3seed_gpu23_v1_20261128"
PACKAGE = Path(__file__).resolve().parent
SEEDS = (8, 42, 77)
METHODS = ("none", "boundary")
TARGETS = (5_000_000, 20_000_000, 40_000_000)
ACTUAL_STEPS = (5_005_312, 20_004_864, 40_001_536)
DEFAULT_ROOT = Path("<ORIGINAL_WORKSPACE>/uav_chapter4_suite_v2")
DEFAULT_OUT = "exp_MASKS_MATCHED_40M_seed8_42_77_gpu23_v1"
MANIFEST_SHA = "6c3853577b5a8b96178e89caa81311091b6aa17c37f6cb11dfdeb4f24a77e68a"
COUNTS = {("synthetic", "train"): 900, ("synthetic", "validation"): 180,
          ("synthetic", "test"): 720, ("osm", "test"): 500}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def absolute(path, root):
    path = Path(path).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


def owned_path(path, root):
    """Reject symlinked job/output parents before any write or model access."""
    path, root = Path(path).absolute(), Path(root).absolute()
    require(path == root or root in path.parents, "Path escaped experiment output: " + str(path))
    current = path
    while True:
        require(not current.is_symlink(), "Symlink within experiment output: " + str(current))
        if current == root:
            break
        current = current.parent
    require(path.resolve() == root.resolve() or root.resolve() in path.resolve().parents,
            "Resolved path escaped experiment output: " + str(path))
    return path


def package_hashes():
    result = {}
    for path in sorted(PACKAGE.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts and path.suffix in (".py", ".json"):
            rel = path.relative_to(PACKAGE)
            if rel.parts[0] not in ("tests", "verification") and path.name != "PACKAGE_SHA256.json":
                require(not path.is_symlink(), "Symlink in program: " + str(path))
                result[rel.as_posix()] = ref.sha(path)
    return result


def templates():
    output = {}
    for method in METHODS:
        item = ref.read_json(PACKAGE / "templates" / (method + ".json"))
        require(item["method"] == method and item["spec"]["seed"] == 42,
                "Original control template identity changed.")
        require(item["source_weights_in_package"] is False and item["manifest_sha256"] == MANIFEST_SHA,
                "Template weights/split contract changed.")
        require(item["runtime_hashes"] == ref.RUNTIME_HASHES, "Runtime pin set changed.")
        for name, checksum in item["runtime_hashes"].items():
            path = PACKAGE / "runtime" / method / name
            require(path.is_file() and ref.sha(path) == checksum, "Runtime changed: " + str(path))
        require(item["spec"]["environment"]["mask_mode"] == method,
                "Template mask changed.")
        output[method] = item
    return output


def description():
    return dict(version=VERSION, methods=list(METHODS), seeds=list(SEEDS),
                physical_gpus=[2, 3], independent_fresh_runs=6,
                cumulative_stage_targets=list(TARGETS), actual_stage_steps=list(ACTUAL_STEPS),
                first_stage_lr="max(5e-5, 2.5e-4 * (1 - n/5_000_000))",
                continuation_lr=5e-5, same_job_policy_and_adam=True,
                stage_boundary="continue sampler; restart unfinished episodes and global RNG as MAIN",
                previous_control_or_main_weights_used=False,
                checkpoint_selection="final40M only; no test-based selection",
                evaluation_seed=42, initial_seed=20260907,
                evaluation_default="Test1220 raw only; Validation180 separate optional diagnostic",
                state="configuration_only")


def locate_manifest(args):
    candidates = ([absolute(args.manifest, args.root)] if args.manifest else [
        args.root / "chapter4_relaxedB6_C3NT_COST_SWEEP_seed42/cost11/manifest.csv",
        args.root / "chapter4_C3NT_COST11_STRICT_BETA_0_05_1_seed42/beta0p5/manifest.csv",
        args.root / "chapter4_5m_seed42/manifest.csv"])
    matches = [p for p in candidates if p.is_file() and not p.is_symlink() and ref.sha(p) == MANIFEST_SHA]
    require(matches, "The original audited manifest is unavailable or changed: " + ", ".join(map(str, candidates)))
    manifest = matches[0].resolve()
    rows = ref.rows(manifest)
    require(Counter((r["source"], r["split"]) for r in rows) == COUNTS, "Manifest split counts changed.")
    for field in ("map_id", "sha256", "path"):
        require(len({r[field] for r in rows}) == 2300, "Duplicate/cross-split manifest identity: " + field)
    require(all(Path(r["path"]).is_absolute() for r in rows), "Original map paths must be absolute.")
    missing = [r["path"] for r in rows if not Path(r["path"]).is_file()]
    require(not missing, "Missing original map files: " + ", ".join(missing[:5]))
    return manifest


def gpu_inventory(gpus):
    command = ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu",
               "--format=csv,noheader,nounits"]
    try:
        completed = subprocess.run(command, check=True, text=True, capture_output=True, timeout=20)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError("Cannot inspect physical GPUs. Use the original CUDA training server/environment.") from exc
    rows = []
    for fields in csv.reader(io.StringIO(completed.stdout)):
        require(len(fields) == 6, "Unexpected nvidia-smi output.")
        fields = [s.strip() for s in fields]
        rows.append(dict(index=int(fields[0]), uuid=fields[1], name=fields[2],
                         memory_total_MiB=fields[3], memory_used_MiB=fields[4], utilization_pct=fields[5]))
    selected = {r["index"]: r for r in rows if r["index"] in gpus}
    require(set(selected) == set(gpus), "Requested physical GPU index is unavailable: " + str(gpus))
    require(all(r["uuid"].startswith("GPU-") for r in selected.values()), "Unsupported GPU UUID mapping.")
    return dict(observed_utc=stamp(), selected=[selected[i] for i in gpus],
                note="A read-only device snapshot; no process is stopped or reserved.")


def build_job(method, seed, template, out, physical_gpu, gpu_uuid):
    require(method in METHODS and seed in SEEDS, "Unexpected experiment condition.")
    folder = out / f"{method}_seed{seed}"
    spec = deepcopy(template["spec"])
    for key in ("nrg1_protocol_sha256", "cost_sweep", "cost_scale_ablation", "strict_beta_sweep"):
        spec.pop(key, None)
    rid = f"ppo_{method}_COST11_MATCHED_FULL_H5_b0.5_seed{seed}"
    spec.update(seed=seed, run_id=rid, configuration_id=rid.rsplit("_seed", 1)[0],
                stage="exp_matched_mask_schedule", fresh_weights=True, source_weights_used=False,
                matched_schedule=dict(version=VERSION, training_seed=seed, paired_seeds=list(SEEDS),
                                      stage_targets=list(TARGETS), old_weights_used=False))
    settings = deepcopy(template["settings"])
    settings["device"] = "cuda:0"
    settings["retain_completed_resume"] = True
    require(settings["total_timesteps"] == TARGETS[0] and
            settings["checkpoint_every_timesteps"] == 200_000, "Original first-stage cadence changed.")
    return dict(version=VERSION, job_id=folder.name, job_dir=str(folder), method=method, seed=seed,
                effective_B=None, budget_observation=0, device="cuda:0", physical_gpu=physical_gpu,
                gpu_uuid=gpu_uuid, snapshot=str(folder / "source_snapshot"),
                manifest=str(folder / "manifest.csv"), manifest_sha256=MANIFEST_SHA,
                spec=spec, settings=settings, runtime_hashes=deepcopy(template["runtime_hashes"]),
                native_version=template["native_version"], software=deepcopy(template["software"]),
                checkpoint_interval=1_000_000,
                evaluation=dict(seed=42, initial_seed=20260907, deterministic=True,
                                checkpoint="own_final40M_only", raw_only=True, cpu_threads=4),
                source_weights_used=False, source_provenance=template["provenance"])


def prepare(args):
    ts = templates()
    manifest = locate_manifest(args)
    require(args.out != PACKAGE and PACKAGE not in args.out.parents and args.out not in PACKAGE.parents,
            "Output must be separate from the delivered program directory.")
    require(args.out != args.root and args.out not in manifest.parents,
            "Output must be a new experiment directory, separate from the existing data.")
    inventory = gpu_inventory(args.gpus)
    identities = {r["index"]: r["uuid"] for r in inventory["selected"]}
    jobs = []
    for seed in SEEDS:
        for method in METHODS:
            gpu = args.gpus[len(jobs) % len(args.gpus)]
            jobs.append(build_job(method, seed, ts[method], args.out, gpu, identities[gpu]))
    request = dict(version=VERSION, seeds=list(SEEDS), methods=list(METHODS), gpus=args.gpus,
                   source_manifest=str(manifest), manifest_sha256=MANIFEST_SHA,
                   output=str(args.out), package_hashes=package_hashes(), job_definitions=jobs)
    plan_path = args.out / "plan.json"
    if plan_path.exists():
        plan = ref.read_json(plan_path)
        require(plan["request"] == request, "Frozen plan changed. Resume with identical code, output and GPU list.")
        verify_plan(plan)
        ref.write_json(args.out / "gpu_latest.json", inventory)
        return plan
    known = {".launcher.lock", "initializing.json"} | {j["job_id"] for j in jobs}
    require(not any(p.name not in known for p in args.out.iterdir()),
            "Output contains unrelated files. Choose a NEW empty experiment directory.")
    ref.freeze(args.out / "initializing.json", request)
    prepared = []
    for job in jobs:
        folder = owned_path(job["job_dir"], args.out)
        folder.mkdir(exist_ok=True)
        definition_path = owned_path(folder / "job_definition.json", args.out)
        require(definition_path.exists() or not any(folder.iterdir()),
                "Unrecognized existing job directory; use a NEW output: " + str(folder))
        ref.freeze(definition_path, job)
        snapshot = owned_path(job["snapshot"], args.out)
        snapshot.mkdir(exist_ok=True)
        for name, checksum in job["runtime_hashes"].items():
            dst = owned_path(snapshot / name, args.out)
            if not dst.exists():
                shutil.copy2(PACKAGE / "runtime" / job["method"] / name, dst)
            require(not dst.is_symlink() and ref.sha(dst) == checksum, "Changed job source: " + str(dst))
        mf = owned_path(job["manifest"], args.out)
        if not mf.exists():
            shutil.copy2(manifest, mf)
        require(not mf.is_symlink() and ref.sha(mf) == MANIFEST_SHA, "Changed job manifest.")
        frozen = deepcopy(job)
        frozen["spec"]["nrg1_protocol_sha256"] = ref.sha(definition_path)
        frozen["job_definition_sha256"] = ref.sha(definition_path)
        prepared.append(frozen)
    plan = dict(version=VERSION, request=request, jobs=prepared, experiment=description())
    ref.freeze(plan_path, plan)
    ref.write_json(args.out / "gpu_latest.json", inventory)
    return plan


def verify_plan(plan):
    require(plan["version"] == VERSION and plan["request"]["package_hashes"] == package_hashes(),
            "Delivered code changed after the plan was frozen.")
    require([(j["method"], j["seed"]) for j in plan["jobs"]] ==
            [(m, s) for s in SEEDS for m in METHODS], "Six-job matrix changed.")
    for job in plan["jobs"]:
        out = Path(plan["request"]["output"])
        require(Path(job["job_dir"]) == out / job["job_id"], "Job directory identity changed.")
        require(Path(job["snapshot"]) == Path(job["job_dir"]) / "source_snapshot" and
                Path(job["manifest"]) == Path(job["job_dir"]) / "manifest.csv", "Job source paths changed.")
        owned_path(job["job_dir"], out)
        owned_path(job["snapshot"], out)
        owned_path(job["manifest"], out)
        definition_path = owned_path(Path(job["job_dir"]) / "job_definition.json", out)
        require(ref.sha(definition_path) == job["job_definition_sha256"], "Job definition changed.")
        expected = ref.read_json(definition_path)
        expected["spec"]["nrg1_protocol_sha256"] = ref.sha(definition_path)
        expected["job_definition_sha256"] = ref.sha(definition_path)
        require(expected == job and ref.sha(job["manifest"]) == MANIFEST_SHA, "Frozen job/manifest changed.")
        for name, checksum in job["runtime_hashes"].items():
            require(ref.sha(Path(job["snapshot"]) / name) == checksum, "Frozen runtime changed: " + name)


def worker(args):
    plan = ref.read_json(args._plan)
    verify_plan(plan)
    matches = [j for j in plan["jobs"] if j["job_id"] == args._job]
    require(len(matches) == 1, "Unknown worker job.")
    job = matches[0]
    folder = Path(job["job_dir"])
    if args._worker == "check":
        from controls_training import verify_job
        result = verify_job(job)
        ref.write_json(folder / "preflight.json", result)
        print("[CHECK PASS] " + job["job_id"] + "; optimizer updates=0", flush=True)
    elif args._worker == "train":
        from controls_training import train_job
        train_job(job)
    else:
        from controls_evaluation import evaluate_job
        result_path = folder / "training_result.json"
        require(result_path.is_file(), "Train this job to 40M before evaluating it.")
        result = evaluate_job(job, ref.read_json(result_path), split=args._worker)
        ref.write_json(folder / ("evaluation_" + args._worker + "_result.json"), result)


def start_worker(args, job, phase):
    env = os.environ.copy()
    # Exact physical GPU identity, independent of inherited CUDA visibility/order.
    env["CUDA_VISIBLE_DEVICES"] = job["gpu_uuid"]
    env["PYTHONHASHSEED"] = str(job["seed"])
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    cmd = [sys.executable, str(Path(__file__).resolve()), "--_worker", phase,
           "--_plan", str(args.out / "plan.json"), "--_job", job["job_id"]]
    proc = subprocess.Popen(cmd, env=env, start_new_session=True)
    print(f"[START] {job['job_id']} phase={phase} physical_GPU={job['physical_gpu']} pid={proc.pid}", flush=True)
    return proc


def stop_workers(active):
    for proc in active:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
    for proc in active:
        proc.wait()


def launch(args, plan, phase):
    pending = [(j, "train" if phase == "all" else phase) for j in plan["jobs"]]
    evaluation_queue = []
    active = {}
    failures = []
    try:
        while pending or evaluation_queue or active:
            busy = {j["physical_gpu"] for j, p in active.values() if p in ("train", "check")}
            eval_count = sum(p in ("test", "validation") for _, p in active.values())
            for item in list(pending):
                job, current = item
                if current in ("train", "check") and job["physical_gpu"] in busy:
                    continue
                if current in ("test", "validation") and eval_count >= 2:
                    continue
                proc = start_worker(args, job, current)
                active[proc] = item
                pending.remove(item)
                if current in ("train", "check"):
                    busy.add(job["physical_gpu"])
                else:
                    eval_count += 1
            while evaluation_queue and eval_count < 2:
                item = evaluation_queue.pop(0)
                active[start_worker(args, *item)] = item
                eval_count += 1
            for proc, (job, current) in list(active.items()):
                code = proc.poll()
                if code is None:
                    continue
                del active[proc]
                if code != 0:
                    failure = dict(job=job["job_id"], phase=current, exit_code=code, observed_utc=stamp())
                    failures.append(failure)
                    print("[FAILED] " + json.dumps(failure) + "; other independent jobs continue", flush=True)
                else:
                    print(f"[DONE] {job['job_id']} phase={current}", flush=True)
                    if phase == "all" and current == "train":
                        evaluation_queue.append((job, "test"))
                ref.write_json(args.out / "launcher_progress.json", dict(updated_utc=stamp(), phase=phase,
                    active=[dict(job=j["job_id"], phase=p) for j, p in active.values()],
                    pending=[dict(job=j["job_id"], phase=p) for j, p in pending + evaluation_queue], failures=failures))
                if phase == "all":
                    report(plan, failures)
            if active:
                time.sleep(.5)
    except BaseException:
        stop_workers(active)
        raise
    return failures


def report(plan, failures=None):
    out = Path(plan["request"]["output"])
    rows = []
    include = [out / n for n in ("plan.json", "gpu_latest.json", "launcher_progress.json")]
    for job in plan["jobs"]:
        folder = Path(job["job_dir"])
        item = dict(job_id=job["job_id"], method=job["method"], seed=job["seed"],
                    physical_gpu=job["physical_gpu"], planned_nominal_steps=TARGETS[-1])
        for name in ("preflight", "training_result", "evaluation_test_result", "evaluation_validation_result"):
            path = folder / (name + ".json")
            item[name] = ref.read_json(path) if path.is_file() else None
            include.append(path)
        include.extend(folder / "evaluation" / split / name for split in ("test", "validation")
                       for name in ("raw_per_map.csv", "summary.json", "summary.csv"))
        include.extend(folder / "stages" / f"stage{target // 1_000_000:02d}M" / "stage_protocol.json" for target in TARGETS)
        rows.append(item)
    status = out / "experiment_status.json"
    ref.write_json(status, dict(version=VERSION, updated_utc=stamp(), jobs=rows, failures=failures or [],
        seeds_per_method=list(SEEDS), report_scope="server_run_status",
        uncertainty="Report each seed; map-by-seed rows are not independent replicates.",
        original_main_models="Six audited Strict/Relaxed40M files remain unchanged."))
    include.append(status)
    archive = out / "NEXT_UPLOAD.zip"
    temporary = out / "NEXT_UPLOAD.zip.writing"
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(set(include)):
            if path.is_file() and not path.is_symlink() and path.stat().st_size < 40 * 1024 * 1024:
                z.write(path, path.relative_to(out).as_posix())
    os.replace(temporary, archive)
    print("[REPORT] " + str(status), flush=True)
    print("[UPLOAD] " + str(archive), flush=True)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--gpus", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--phase", choices=("describe", "check", "train", "all", "evaluate", "validation", "report"), default="check")
    parser.add_argument("--_worker", choices=("check", "train", "test", "validation"), help=argparse.SUPPRESS)
    parser.add_argument("--_plan", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--_job", help=argparse.SUPPRESS)
    args = parser.parse_args()
    require(args.gpus and len(args.gpus) == len(set(args.gpus)) and all(g >= 0 for g in args.gpus),
            "GPU indices must be distinct nonnegative integers.")
    args.root = args.root.expanduser().resolve()
    raw_out = Path(args.out or DEFAULT_OUT).expanduser()
    raw_out = raw_out if raw_out.is_absolute() else args.root / raw_out
    require(not raw_out.is_symlink(), "Refusing a symlink as output directory.")
    for parent in raw_out.parents:
        if parent == args.root:
            break
        require(not parent.is_symlink(), "Refusing symlink output ancestor: " + str(parent))
    args.out = raw_out.resolve()
    return args


def main():
    args = arguments()
    if args._worker:
        require(args._plan is not None and args._job is not None, "Incomplete worker options.")
        worker(args)
        return
    if args.phase == "describe":
        templates()
        print(json.dumps(description(), indent=2, ensure_ascii=False))
        return
    require(args.root.is_dir(), "Original suite root is unavailable: " + str(args.root))
    require(not args.out.is_symlink(), "Refusing symlink output.")
    args.out.mkdir(parents=True, exist_ok=True)
    with ref.lock(args.out / ".launcher.lock"):
        if args.phase == "report":
            plan = ref.read_json(args.out / "plan.json")
            verify_plan(plan)
            report(plan)
            return
        plan = prepare(args)
        print("[PLAN] No-mask and Boundary-only x seeds8/42/77; physical GPUs " + str(args.gpus), flush=True)
        if args.phase in ("all", "train"):
            failures = launch(args, plan, "check")
            if failures:
                report(plan, failures)
                raise RuntimeError("Preflight failed; no training has been started. Upload NEXT_UPLOAD.zip and the console error.")
        phase = "test" if args.phase == "evaluate" else args.phase
        failures = launch(args, plan, phase)
        report(plan, failures)
        require(not failures, "Some jobs failed. Completed jobs are retained; rerun the identical command after resolving the error.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("[STOP] Original checkpoints are preserved. Rerun the identical command for supported full-state recovery.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"[STOP] {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
