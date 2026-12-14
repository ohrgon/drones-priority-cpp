"""Race and phase-isolation regressions; temporary files and fake workers only."""
from contextlib import ExitStack, redirect_stdout
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
import run_b124_gpu23 as L


def dump(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data) + "\n", encoding="utf-8")


class UploadRaces(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.out = self.root / "output"
        self.out.mkdir()
        self.plan = {"request": {"output_root": str(self.out)}}
        dump(self.out / "status.json", {"state": "running"})
        self.target = self.out / "NEXT_UPLOAD.zip"
        with zipfile.ZipFile(self.target, "w") as archive:
            archive.writestr("previous.txt", "last known good upload")
        self.previous = self.target.read_bytes()

    def test_actual_deleted_file_is_skipped_and_other_data_survives(self):
        victim = self.out / "vanishing.csv"
        victim.write_text("value\n1\n")
        original = L._read_upload_source
        def read_with_deletion(base, relative, tail=False):
            if Path(base) == self.out and str(relative) == "vanishing.csv":
                victim.unlink()
            return original(base, relative, tail)
        with patch.object(L, "_read_upload_source", side_effect=read_with_deletion):
            self.assertEqual(L.make_upload(self.plan), str(self.target))
        with zipfile.ZipFile(self.target) as archive:
            self.assertIsNone(archive.testzip())
            self.assertIn("status.json", archive.namelist())
            self.assertNotIn("vanishing.csv", archive.namelist())
            notes = json.loads(archive.read("upload_inventory_notes.json"))
            self.assertTrue(any(row["path"] == "vanishing.csv" for row in notes["skipped_sources"]))

    def test_resume_rotation_is_pruned_before_actual_directory_deletion(self):
        for name in ("resume", "maps", "tensorboard", "__pycache__"):
            dump(self.out / "job" / name / "nested" / "metadata.json", {"large": "excluded"})
        dump(self.out / "job" / "kept" / "report.json", {"keep": True})
        outside = self.root / "outside"
        dump(outside / "secret.json", {"secret": True})
        (self.out / "linked_directory").symlink_to(outside, target_is_directory=True)
        real_walk = os.walk
        visited = []
        def rotating_walk(top, **kwargs):
            self.assertTrue(kwargs["topdown"])
            self.assertFalse(kwargs["followlinks"])
            for directory, dirs, files in real_walk(top, **kwargs):
                visited.append(Path(directory))
                yield directory, dirs, files
                if Path(directory) == self.out / "job":
                    shutil.rmtree(self.out / "job" / "resume")
        with patch.object(L.os, "walk", side_effect=rotating_walk):
            self.assertEqual(L.make_upload(self.plan), str(self.target))
        self.assertFalse(any("resume" in p.parts for p in visited))
        self.assertFalse(any("linked_directory" in p.parts for p in visited))
        with zipfile.ZipFile(self.target) as archive:
            self.assertIn("job/kept/report.json", archive.namelist())
            for name in archive.namelist():
                self.assertFalse(any(part in L.UPLOAD_PRUNED_DIRECTORIES for part in Path(name).parts))
                self.assertNotIn("secret", name)

    def test_file_replaced_by_symlink_during_read_is_not_followed(self):
        victim = self.out / "changed.json"
        dump(victim, {"original": True})
        outside = self.root / "secret.json"
        dump(outside, {"secret": "must not be archived"})
        original = L._read_upload_source
        def swap_to_symlink(base, relative, tail=False):
            if Path(base) == self.out and str(relative) == "changed.json":
                victim.unlink()
                victim.symlink_to(outside)
            return original(base, relative, tail)
        with patch.object(L, "_read_upload_source", side_effect=swap_to_symlink):
            self.assertEqual(L.make_upload(self.plan), str(self.target))
        with zipfile.ZipFile(self.target) as archive:
            self.assertNotIn("changed.json", archive.namelist())
            self.assertFalse(any(b"must not be archived" in archive.read(name) for name in archive.namelist()))

    def test_disk_full_archive_write_preserves_previous_zip(self):
        output = io.StringIO()
        with patch.object(L.zipfile.ZipFile, "writestr", side_effect=OSError(28, "fixture no space left")), redirect_stdout(output):
            self.assertIsNone(L.make_upload(self.plan))
        self.assertEqual(self.target.read_bytes(), self.previous)
        self.assertIn("[UPLOAD SKIPPED]", output.getvalue())
        self.assertEqual(list(self.out.glob("NEXT_UPLOAD.writing.*.zip")), [])

    def test_failed_atomic_replace_preserves_previous_zip(self):
        with patch.object(L.os, "replace", side_effect=OSError("fixture replace failure")):
            self.assertIsNone(L.make_upload(self.plan))
        self.assertEqual(self.target.read_bytes(), self.previous)

    def test_existing_temporary_symlink_is_not_opened_or_deleted(self):
        external = self.root / "unrelated.bin"
        external.write_bytes(b"untouched")
        temp = self.out / f"NEXT_UPLOAD.writing.{os.getpid()}.zip"
        temp.symlink_to(external)
        self.assertIsNone(L.make_upload(self.plan))
        self.assertEqual(external.read_bytes(), b"untouched")
        self.assertTrue(temp.is_symlink())
        self.assertEqual(self.target.read_bytes(), self.previous)


class PhaseIsolation(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.out = self.root / "b124"
        self.out.mkdir()
        self.jobs = []
        for budget in (1, 2, 4):
            for gpu, seed in ((2, 8), (3, 77)):
                folder = self.out / f"B{budget}_seed{seed}"
                folder.mkdir()
                self.jobs.append(dict(B=budget, seed=seed, physical_gpu=gpu, gpu_uuid=f"GPU-fixture-{gpu}",
                                      job_id=folder.name, job_dir=str(folder)))
        self.plan = dict(request=dict(output_root=str(self.out), suite_root=str(self.root)), jobs=self.jobs)
        self.done = {"train": set(), "test": set()}
        self.started = []
        self.running = {}
        self.failed_phases = set()
        self.start_errors = set()
        self.receipt_errors = set()
        self.adopted = {}
        self.orphan_failures = []
        self.owner = self
        self.poll_sleep_count = 0
        self.next_pid = 700

    def process(self, job, phase):
        owner = self
        owner.next_pid += 1
        class Process:
            def __init__(self):
                self.pid = owner.next_pid
                self.job, self.phase = job, phase
                self.returncode = None
                self.polls = 0
            def poll(self):
                if self.returncode is not None:
                    return self.returncode
                self.polls += 1
                if self.polls >= 2:
                    self.returncode = 1 if (job["job_id"], phase) in owner.failed_phases else 0
                    if self.returncode == 0 and phase in owner.done:
                        owner.done[phase].add(job["job_id"])
                    owner.running.pop(self.pid, None)
                return self.returncode
            def terminate(self):
                raise AssertionError("Supervisor must preserve existing workers")
            kill = terminate
            def send_signal(self, *_):
                self.terminate()
        return Process()

    def start(self, plan, job, phase):
        self.started.append((job["job_id"], phase, job["physical_gpu"]))
        if (job["job_id"], phase) in self.start_errors:
            raise OSError("fixture late start failure")
        if phase == "train":
            self.assertFalse(any(p.phase == "train" and p.job["physical_gpu"] == job["physical_gpu"]
                                 for p in self.running.values()))
        if phase == "test":
            self.assertFalse(any(p.phase == "test" for p in self.running.values()))
        process = self.process(job, phase)
        self.running[process.pid] = process
        return process

    def receipt(self, job, phase):
        if (job["job_id"], phase) in self.receipt_errors:
            raise ValueError("fixture malformed receipt")
        return phase == "check" or job["job_id"] in self.done[phase]

    def sleep(self, *_):
        self.poll_sleep_count += 1
        self.assertLess(self.poll_sleep_count, 100, "Queue failed to terminate in the fixture")

    def run_supervisor(self, *, cpu=None, gpu=None, upload_error=False, interruption=None):
        output = io.StringIO()
        with ExitStack() as stack:
            stack.enter_context(patch.object(L, "verify_plan"))
            stack.enter_context(patch.object(L, "adopt_existing_workers", return_value=self.adopted, create=True))
            stack.enter_context(patch.object(L, "existing_phase_failures", return_value=self.orphan_failures, create=True))
            stack.enter_context(patch.object(L, "start_worker", side_effect=self.start))
            stack.enter_context(patch.object(L, "valid_own_receipt", side_effect=self.receipt))
            stack.enter_context(patch.object(L, "inspect_gpu_ready", side_effect=gpu or
                                            (lambda *args: dict(state="ready", reason="fixture"))))
            stack.enter_context(patch.object(L, "inspect_cpu_dependencies", side_effect=cpu or
                                            (lambda *args: dict(state="ready", reason="fixture"))))
            stack.enter_context(patch.object(L.time, "sleep", side_effect=interruption or self.sleep))
            stack.enter_context(patch.object(L, "make_upload", side_effect=OSError("fixture archive failure")
                                            if upload_error else None, return_value="fixture.zip"))
            with redirect_stdout(output):
                L.supervise(self.plan)
        self.log = output.getvalue()
        return L.read(self.out / "status.json")

    def train_starts(self):
        return [entry for entry in self.started if entry[1] == "train"]

    def test_evaluation_failure_does_not_stop_any_of_six_training_jobs(self):
        self.failed_phases.add(("B1_seed8", "test"))
        status = self.run_supervisor()
        self.assertEqual(len(self.train_starts()), 6)
        self.assertEqual(len(status["trained"]), 6)
        self.assertEqual([phase for _, phase, _ in self.started].count("test"), 1)
        self.assertFalse(status["training_paused"])
        self.assertTrue(status["evaluation_paused"])
        self.assertEqual(status["state"], "training_completed_evaluation_pending")
        self.assertNotIn("[ALL DONE]", self.log)

    def test_cpu_dependency_failure_pauses_only_evaluation(self):
        status = self.run_supervisor(cpu=lambda *args: dict(state="failed", reason="controls test failed"))
        self.assertEqual(len(self.train_starts()), 6)
        self.assertEqual(status["state"], "training_completed_evaluation_pending")
        self.assertFalse(any(phase == "test" for _, phase, _ in self.started))
        self.assertEqual(len([f for f in status["failures"] if f["phase"] == "cpu_dependency"]), 1)

    def test_malformed_evaluation_receipt_during_restart_does_not_stop_training(self):
        self.receipt_errors.add(("B1_seed8", "test"))
        status = self.run_supervisor()
        self.assertEqual(len(self.train_starts()), 6)
        self.assertEqual(status["state"], "training_completed_evaluation_pending")
        self.assertEqual(status["failures"][0]["source"], "receipt_validation")

    def test_previous_evaluation_failure_is_retained_and_not_retried_on_restart(self):
        failure = dict(job_id="B1_seed8", phase="test", returncode=1, finished_at="earlier")
        dump(self.out / "status.json", dict(state="failed", failures=[failure]))
        status = self.run_supervisor()
        self.assertIn(failure, status["failures"])
        self.assertEqual(len(self.train_starts()), 6)
        self.assertFalse(any(phase == "test" for _, phase, _ in self.started))

    def test_training_failure_stops_new_training_but_preserves_other_worker(self):
        self.failed_phases.add(("B1_seed8", "train"))
        status = self.run_supervisor()
        self.assertEqual([jid for jid, _, _ in self.train_starts()], ["B1_seed8", "B1_seed77"])
        self.assertIn("B1_seed77", status["trained"])
        self.assertIn("B1_seed77", status["evaluated"])
        self.assertEqual(status["state"], "training_blocked")
        self.assertTrue(status["training_paused"])
        self.assertFalse(status["evaluation_paused"])

    def test_gpu_dependency_failure_blocks_only_affected_gpu(self):
        def gate(suite, gpu, uuid):
            return dict(state="failed" if gpu == 2 else "ready", reason="fixture controls train failure")
        status = self.run_supervisor(gpu=gate)
        self.assertEqual([jid for jid, _, _ in self.train_starts()], ["B1_seed77", "B2_seed77", "B4_seed77"])
        self.assertEqual(status["state"], "training_blocked")
        self.assertEqual(set(status["blocked_training_gpus"]), {"2"})
        self.assertEqual(len(status["evaluated"]), 3)

    def test_late_evaluation_start_error_does_not_stop_training(self):
        self.start_errors.add(("B1_seed8", "test"))
        status = self.run_supervisor()
        self.assertEqual(len(self.train_starts()), 6)
        self.assertEqual(status["state"], "training_completed_evaluation_pending")
        self.assertEqual(status["failures"][0]["source"], "worker_start")

    def test_late_training_start_error_preserves_already_started_worker(self):
        self.start_errors.add(("B1_seed77", "train"))
        status = self.run_supervisor()
        self.assertEqual(status["trained"], ["B1_seed8"])
        self.assertEqual(len(self.train_starts()), 2)
        self.assertEqual(status["state"], "training_blocked")

    def test_repeated_archive_errors_do_not_stop_queue(self):
        status = self.run_supervisor(upload_error=True)
        self.assertEqual(status["state"], "completed")
        self.assertEqual(len(status["trained"]), 6)
        self.assertEqual(len(status["evaluated"]), 6)
        self.assertIn("[UPLOAD SKIPPED]", self.log)

    def test_exception_branch_archive_error_does_not_mask_original_exception(self):
        with self.assertRaisesRegex(RuntimeError, "fixture original supervisor interruption"):
            self.run_supervisor(upload_error=True,
                interruption=RuntimeError("fixture original supervisor interruption"))
        status = L.read(self.out / "status.json")
        self.assertEqual(status["error"], "fixture original supervisor interruption")
        self.assertEqual(len(status["still_running"]), 2)

    def test_dead_worker_record_is_not_silently_retried(self):
        failure = dict(job_id="B1_seed8", phase="train", error="orphaned worker exited without receipt")
        self.orphan_failures = [failure]
        status = self.run_supervisor()
        self.assertEqual(self.train_starts(), [])
        self.assertIn(failure, status["failures"])
        self.assertEqual(status["state"], "training_blocked")

    def test_live_adopted_worker_with_receipt_still_holds_gpu_until_exit(self):
        job = self.jobs[0]
        process = self.process(job, "train")
        self.running[process.pid] = process
        self.adopted = {process: (job, "train")}
        self.done["train"].add(job["job_id"])
        status = self.run_supervisor()
        self.assertEqual(status["state"], "completed")
        self.assertNotIn("B1_seed8", [jid for jid, _, _ in self.train_starts()])
        self.assertEqual(len(self.train_starts()), 5)


if __name__ == "__main__":
    unittest.main()
