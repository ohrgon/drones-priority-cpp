"""Queue/resource gates with real temporary receipts and mocked processes.

No training, CUDA initialization, NVIDIA query, or existing output mutation.
"""
from __future__ import annotations

from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
import run_b124_gpu23 as L


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


class ExistingReceipts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.controls = self.root / L.CONTROLS_OUT
        self.jobs = []
        for gpu, method in ((2, "none"), (3, "boundary")):
            for seed in (8, 42, 77):
                job_id = f"{method}_seed{seed}"
                folder = self.controls / job_id
                folder.mkdir(parents=True)
                cp = folder / "last_model.zip"
                cp.write_bytes((job_id + " fixture checkpoint").encode())
                job = dict(job_id=job_id, method=method, seed=seed,
                           physical_gpu=gpu, gpu_uuid=f"GPU-fixture-{gpu}", job_dir=str(folder))
                self.jobs.append(job)
                result = dict(state="completed", method=method, seed=seed,
                    actual_timesteps=L.FINAL_STEPS, final_model=str(cp), final_model_sha256=L.sha(cp),
                    status=dict(ppo_epoch_counter=19532))
                dump(folder / "training_result.json", result)
                raw = folder / "evaluation" / "test" / "raw_per_map.csv"
                raw.parent.mkdir(parents=True)
                raw.write_text("map_id,is_success\n" + "".join(f"fixture_{i},1\n" for i in range(1220)))
                dump(folder / "evaluation_test_result.json", dict(state="completed", method=method,
                    seed=seed, split="test", n_maps=1220, optimizer_updates=0,
                    checkpoint=dict(sha256=L.sha(cp)), files={"raw_per_map.csv": L.sha(raw)}))
        pp = self.controls / "plan.json"
        dump(pp, dict(jobs=self.jobs))
        self.addCleanup(patch.stopall)
        patch.object(L, "CONTROLS_PLAN_SHA", L.sha(pp)).start()

    def test_complete_receipts_release_each_physical_gpu(self):
        for gpu in (2, 3):
            with self.subTest(gpu=gpu):
                self.assertEqual(L.inspect_controls_dependency(self.root, gpu)["state"], "ready")
                self.assertEqual(L.inspect_controls_dependency(self.root, gpu, True)["state"], "ready")

    def test_pending_cpu_evaluation_does_not_hold_training_gpu(self):
        (self.controls / "none_seed77" / "evaluation_test_result.json").unlink()
        self.assertEqual(L.inspect_controls_dependency(self.root, 2)["state"], "ready")
        gate = L.inspect_controls_dependency(self.root, 2, True)
        self.assertEqual(gate["state"], "waiting")
        self.assertEqual(gate["pending"], ["none_seed77:test"])

    def test_all_three_previous_training_receipts_are_required(self):
        (self.controls / "none_seed77" / "training_result.json").unlink()
        self.assertEqual(L.inspect_controls_dependency(self.root, 2)["state"], "waiting")
        self.assertEqual(L.inspect_controls_dependency(self.root, 3)["state"], "ready")

    def test_missing_plan_waits_instead_of_assuming_idle(self):
        (self.controls / "plan.json").unlink()
        self.assertEqual(L.inspect_controls_dependency(self.root, 2)["state"], "waiting")

    def test_failure_is_not_mistaken_for_released_gpu(self):
        dump(self.controls / "launcher_progress.json", dict(failures=[
            dict(job="none_seed77", phase="train", exit_code=1)]))
        self.assertEqual(L.inspect_controls_dependency(self.root, 2)["state"], "failed")
        self.assertEqual(L.inspect_controls_dependency(self.root, 3)["state"], "ready")

    def test_known_evaluation_failure_releases_verified_training_but_blocks_cpu(self):
        self.beta()
        for phase in ("test", "validation"):
            with self.subTest(phase=phase):
                dump(self.controls / "launcher_progress.json", dict(failures=[
                    dict(job="none_seed77", phase=phase, exit_code=1)]))
                self.assertEqual(L.inspect_controls_dependency(self.root, 2)["state"], "ready")
                with patch.object(L, "process_records", return_value=[]):
                    self.assertEqual(L.inspect_cpu_dependencies(self.root)["state"], "failed")
        (self.controls / "none_seed77" / "training_result.json").unlink()
        self.assertEqual(L.inspect_controls_dependency(self.root, 2)["state"], "waiting")

    def test_unknown_phase_remains_conservative_even_with_complete_receipts(self):
        for failure in (dict(job_id="none_seed77", error="unknown"),
                        dict(job_id="none_seed77", phase="unknown", error="unknown"), "legacy failure"):
            with self.subTest(failure=failure):
                dump(self.controls / "experiment_status.json", dict(failures=[failure]))
                self.assertEqual(L.inspect_controls_dependency(self.root, 2)["state"], "failed")

    def test_complete_receipt_with_wrong_step_or_hash_blocks(self):
        path = self.controls / "none_seed77" / "training_result.json"
        original = L.read(path)
        wrong_step = dict(original, actual_timesteps=20_004_864)
        dump(path, wrong_step)
        self.assertEqual(L.inspect_controls_dependency(self.root, 2)["state"], "failed")
        dump(path, original)
        Path(original["final_model"]).write_bytes(b"changed checkpoint")
        self.assertEqual(L.inspect_controls_dependency(self.root, 2)["state"], "failed")

    def test_changed_plan_or_evaluation_csv_blocks(self):
        raw = self.controls / "boundary_seed77" / "evaluation" / "test" / "raw_per_map.csv"
        raw.write_text("changed\n")
        self.assertEqual(L.inspect_controls_dependency(self.root, 3, True)["state"], "failed")
        with (self.controls / "plan.json").open("a") as f:
            f.write(" ")
        self.assertEqual(L.inspect_controls_dependency(self.root, 2)["state"], "failed")

    def test_dependency_inspection_does_not_modify_existing_files(self):
        before = {p.relative_to(self.controls): L.sha(p) for p in self.controls.rglob("*") if p.is_file()}
        for gpu in (2, 3):
            L.inspect_controls_dependency(self.root, gpu, True)
        after = {p.relative_to(self.controls): L.sha(p) for p in self.controls.rglob("*") if p.is_file()}
        self.assertEqual(before, after)

    def test_gpu_zero_and_one_cannot_pass_receipt_gate(self):
        for gpu in (0, 1):
            with self.assertRaises(RuntimeError):
                L.inspect_controls_dependency(self.root, gpu)

    def beta(self, state="completed"):
        beta = self.root / L.BETA_OUT
        beta.mkdir(exist_ok=True)
        dump(beta / "status.json", dict(state=state))
        (beta / ".run.lock").touch()
        return beta

    def test_beta_missing_or_nonterminal_status_waits(self):
        with patch.object(L, "process_records", return_value=[]):
            self.assertEqual(L.inspect_beta_dependency(self.root)["state"], "waiting")
            self.beta("running")
            self.assertEqual(L.inspect_beta_dependency(self.root)["state"], "waiting")

    def test_beta_completed_or_failed_requires_released_resource(self):
        beta = self.beta()
        with patch.object(L, "process_records", return_value=[]):
            self.assertEqual(L.inspect_beta_dependency(self.root)["state"], "ready")
            dump(beta / "status.json", dict(state="failed", error="fixture"))
            gate = L.inspect_beta_dependency(self.root)
            self.assertEqual(gate["state"], "ready")
            self.assertEqual(gate["warning"], "beta_evaluation_failed")
        with patch.object(L, "process_records", return_value=[dict(pid=987, args=["--worker"]) ]):
            self.assertEqual(L.inspect_beta_dependency(self.root)["state"], "waiting")

    def test_beta_live_lock_is_not_released_by_probe(self):
        beta = self.beta()
        with (beta / ".run.lock").open("a+") as owner:
            fcntl.flock(owner.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            with patch.object(L, "process_records", return_value=[]):
                self.assertEqual(L.inspect_beta_dependency(self.root)["state"], "waiting")
                self.assertEqual(L.inspect_beta_dependency(self.root)["state"], "waiting")
            fcntl.flock(owner.fileno(), fcntl.LOCK_UN)
        with patch.object(L, "process_records", return_value=[]):
            self.assertEqual(L.inspect_beta_dependency(self.root)["state"], "ready")

    def test_cpu_gate_requires_both_controls_evaluations(self):
        self.beta()
        with patch.object(L, "process_records", return_value=[]):
            self.assertEqual(L.inspect_cpu_dependencies(self.root)["state"], "ready")
            (self.controls / "boundary_seed77" / "evaluation_test_result.json").unlink()
            self.assertEqual(L.inspect_cpu_dependencies(self.root)["state"], "waiting")

    def test_cpu_gate_waits_for_exiting_controls_worker(self):
        self.beta()
        def processes(script, root):
            return [dict(pid=998, args=["run_controls_gpu23.py", "--_worker", "test"])] if "controls" in script else []
        with patch.object(L, "process_records", side_effect=processes):
            self.assertEqual(L.inspect_cpu_dependencies(self.root)["state"], "waiting")


class GpuResourceTests(unittest.TestCase):
    def inventory(self):
        return {g: dict(index=g, uuid=f"GPU-fixture-{g}") for g in (2, 3)}

    def test_only_frozen_physical_uuid_can_be_released(self):
        with patch.object(L, "inspect_controls_dependency", return_value=dict(state="ready")), \
             patch.object(L, "gpu_inventory", return_value=self.inventory()), \
             patch.object(L, "compute_processes", return_value=[]):
            self.assertEqual(L.inspect_gpu_ready("/fixture", 2, "GPU-fixture-2")["state"], "ready")
            self.assertNotEqual(L.inspect_gpu_ready("/fixture", 2, "GPU-fixture-3")["state"], "ready")

    def test_existing_compute_pid_blocks_only_its_assigned_gpu(self):
        with patch.object(L, "inspect_controls_dependency", return_value=dict(state="ready")), \
             patch.object(L, "gpu_inventory", return_value=self.inventory()), \
             patch.object(L, "compute_processes", return_value=[dict(gpu_uuid="GPU-fixture-2", pid=123)]):
            self.assertEqual(L.inspect_gpu_ready("/fixture", 2, "GPU-fixture-2")["state"], "waiting")
            self.assertEqual(L.inspect_gpu_ready("/fixture", 3, "GPU-fixture-3")["state"], "ready")

    def test_unverified_controls_do_not_trigger_gpu_probe(self):
        with patch.object(L, "inspect_controls_dependency", return_value=dict(state="failed", reason="fixture")), \
             patch.object(L, "gpu_inventory") as inventory:
            self.assertEqual(L.inspect_gpu_ready("/fixture", 2, "GPU-fixture-2")["state"], "failed")
            inventory.assert_not_called()

    def test_nvidia_errors_never_mean_idle(self):
        for failure in (FileNotFoundError("no nvidia-smi"), subprocess.CalledProcessError(1, "nvidia-smi")):
            with self.subTest(failure=type(failure).__name__), \
                 patch.object(L, "inspect_controls_dependency", return_value=dict(state="ready")), \
                 patch.object(L, "gpu_inventory", side_effect=failure):
                self.assertNotEqual(L.inspect_gpu_ready("/fixture", 2, "GPU-fixture-2")["state"], "ready")

    def test_nvidia_queries_are_scoped_to_physical_two_and_three(self):
        response = subprocess.CompletedProcess([], 0,
            "2, GPU-fixture-2, RTX, 24576, 0, 0\n3, GPU-fixture-3, RTX, 24576, 0, 0\n")
        with patch.object(L.subprocess, "run", return_value=response) as call:
            self.assertEqual(set(L.gpu_inventory()), {2, 3})
            self.assertIn("--id=2,3", call.call_args.args[0])
        response = subprocess.CompletedProcess([], 0, "GPU-fixture-2, 123\n")
        with patch.object(L.subprocess, "run", return_value=response) as call:
            self.assertEqual(L.compute_processes(), [dict(gpu_uuid="GPU-fixture-2", pid=123)])
            self.assertIn("--id=2,3", call.call_args.args[0])

    def test_workers_override_inherited_visibility(self):
        job = dict(gpu_uuid="GPU-fixture-2", seed=8)
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0,1"):
            self.assertEqual(L.worker_env(job, "train")["CUDA_VISIBLE_DEVICES"], "GPU-fixture-2")
            for phase in ("check", "test"):
                env = L.worker_env(job, phase)
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
                self.assertEqual(env["OMP_NUM_THREADS"], "4")


class SupervisorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.out = self.root / L.DEFAULT_OUT
        self.out.mkdir()
        jobs = []
        for B in (1, 2, 4):
            for gpu, seed in ((2, 8), (3, 77)):
                folder = self.out / f"B{B}_seed{seed}"
                folder.mkdir()
                jobs.append(dict(B=B, seed=seed, job_id=folder.name, job_dir=str(folder),
                                 physical_gpu=gpu, gpu_uuid=f"GPU-fixture-{gpu}"))
        self.plan = dict(jobs=jobs, request=dict(output_root=str(self.out), suite_root=str(self.root)))

    def stack(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(L, "verify_plan"))
        stack.enter_context(patch.object(L, "process_records", return_value=[]))
        stack.enter_context(patch.object(L, "adopt_existing_workers", return_value={}, create=True))
        stack.enter_context(patch.object(L, "existing_phase_failures", return_value=[], create=True))
        stack.enter_context(patch.object(L, "make_upload", return_value=str(self.out / "fixture.zip")))
        return stack

    def test_queue_keeps_gpu_assignment_order_and_one_cpu_evaluator(self):
        stack = self.stack()
        done = {"train": set(), "test": set()}
        running = {}
        launched = []
        owner = self
        class Process:
            serial = 500
            def __init__(self, job, phase):
                Process.serial += 1
                self.pid, self.job, self.phase = Process.serial, job, phase
                self.returncode = 0 if phase == "check" else None
                self.polls = 0
            def poll(self):
                if self.returncode is not None:
                    return self.returncode
                self.polls += 1
                if self.polls >= 2:
                    self.returncode = 0
                    done[self.phase].add(self.job["job_id"])
                    running.pop(self.pid)
                return self.returncode
        def start(plan, job, phase):
            if phase != "check":
                if phase == "train":
                    owner.assertIn(job["physical_gpu"], (2, 3))
                    owner.assertFalse(any(p.phase == "train" and p.job["physical_gpu"] == job["physical_gpu"] for p in running.values()))
                else:
                    owner.assertFalse(any(p.phase == "test" for p in running.values()))
                launched.append((job["job_id"], phase, job["physical_gpu"]))
            p = Process(job, phase)
            if phase != "check":
                running[p.pid] = p
            return p
        stack.enter_context(patch.object(L, "start_worker", side_effect=start))
        stack.enter_context(patch.object(L, "valid_own_receipt", side_effect=lambda j, ph: ph == "check" or j["job_id"] in done[ph]))
        stack.enter_context(patch.object(L, "inspect_gpu_ready", return_value=dict(state="ready", reason="fixture")))
        stack.enter_context(patch.object(L, "inspect_cpu_dependencies", return_value=dict(state="ready", reason="fixture")))
        stack.enter_context(patch.object(L.time, "sleep"))
        L.supervise(self.plan)
        self.assertEqual(L.read(self.out / "status.json")["state"], "completed")
        for gpu, seed in ((2, 8), (3, 77)):
            self.assertEqual([jid for jid, phase, g in launched if phase == "train" and g == gpu],
                             [f"B{B}_seed{seed}" for B in (1, 2, 4)])
        self.assertEqual(len([x for x in launched if x[1] == "test"]), 6)

    def test_failed_controls_dependencies_block_training_without_crashing(self):
        stack = self.stack()
        class Done:
            pid = 432
            returncode = 0
            def poll(self): return 0
        def start(plan, job, phase):
            self.assertEqual(phase, "check", "No train/eval may start after an explicit dependency failure.")
            return Done()
        stack.enter_context(patch.object(L, "start_worker", side_effect=start))
        stack.enter_context(patch.object(L, "valid_own_receipt", side_effect=lambda j, ph: ph == "check"))
        stack.enter_context(patch.object(L, "inspect_gpu_ready", return_value=dict(state="failed", reason="controls failed fixture")))
        polls = 0
        def sleep(seconds):
            nonlocal polls
            polls += 1
            if polls > 2:
                raise AssertionError("Failed dependency was polled forever instead of stopping.")
        stack.enter_context(patch.object(L.time, "sleep", side_effect=sleep))
        L.supervise(self.plan)
        status = L.read(self.out / "status.json")
        self.assertEqual(status["state"], "training_blocked")
        self.assertEqual(set(status["blocked_training_gpus"]), {"2", "3"})

    def test_restart_refuses_to_duplicate_an_orphaned_own_worker(self):
        stack = self.stack()
        stack.enter_context(patch.object(L, "adopt_existing_workers",
                                        side_effect=RuntimeError("Unverified previous B worker")))
        starter = stack.enter_context(patch.object(L, "start_worker"))
        with self.assertRaisesRegex(RuntimeError, "previous B worker"):
            L.supervise(self.plan)
        starter.assert_not_called()

    def test_dependency_failure_preserves_already_running_child(self):
        stack = self.stack()
        started = []
        class Process:
            pid = 451
            def __init__(self, phase):
                self.returncode = 0 if phase == "check" else None
            def poll(self): return self.returncode
            def terminate(self): raise AssertionError("Existing child must not be terminated.")
            def kill(self): raise AssertionError("Existing child must not be killed.")
            def send_signal(self, signal): raise AssertionError("Existing child must not be signalled.")
        def start(plan, job, phase):
            if phase != "check": started.append((job["job_id"], phase))
            return Process(phase)
        def gate(suite, gpu, uuid):
            return dict(state="ready" if gpu == 2 else "failed", reason="fixture")
        stack.enter_context(patch.object(L, "start_worker", side_effect=start))
        stack.enter_context(patch.object(L, "valid_own_receipt", side_effect=lambda j, ph: ph == "check"))
        stack.enter_context(patch.object(L, "inspect_gpu_ready", side_effect=gate))
        stack.enter_context(patch.object(L.time, "sleep", side_effect=RuntimeError("fixture supervisor interruption")))
        with self.assertRaisesRegex(RuntimeError, "fixture supervisor interruption"):
            L.supervise(self.plan)
        self.assertEqual(started, [("B1_seed8", "train")])
        status = L.read(self.out / "status.json")
        self.assertEqual(status["state"], "failed")
        self.assertEqual([p["pid"] for p in status["still_running"]], [451])
        self.assertEqual(status["failures"][0]["physical_gpu"], 3)

    def test_restart_evaluation_receipt_is_bound_to_own_final_checkpoint(self):
        job = self.plan["jobs"][0]
        folder = Path(job["job_dir"])
        cp = folder / "last_model.zip"
        cp.write_bytes(b"fixture checkpoint")
        dump(folder / "training_result.json", dict(state="completed", job_id=job["job_id"], B=job["B"],
            seed=job["seed"], actual_timesteps=L.FINAL_STEPS, final_model=str(cp), final_model_sha256=L.sha(cp),
            status=dict(ppo_epoch_counter=19532)))
        base = folder / "evaluation" / "test"
        base.mkdir(parents=True)
        files = {}
        for name in ("raw_per_map.csv", "refined_per_map.csv", "refinement_audit_per_map.csv",
                     "summary.json", "identity.json", "budget_guard_audit.json"):
            file = base / name
            file.write_text("{}\n" if name.endswith(".json") else "fixture\n")
            files[name] = L.sha(file)
        receipt = dict(state="completed", job_id=job["job_id"], B=job["B"], seed=job["seed"],
            n_maps=1220, split="test", optimizer_updates=0, device="cpu", torch_threads=4,
            checkpoint=dict(path=str(cp), num_timesteps=L.FINAL_STEPS, sha256=L.sha(cp)), files=files)
        dump(folder / "evaluation_test_result.json", receipt)
        self.assertTrue(L.valid_own_receipt(job, "test"))
        receipt["checkpoint"]["sha256"] = "0" * 64
        dump(folder / "evaluation_test_result.json", receipt)
        with self.assertRaises(RuntimeError):
            L.valid_own_receipt(job, "test")


if __name__ == "__main__":
    unittest.main()
