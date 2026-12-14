"""Launcher contracts with stdlib mocks; no model, optimizer or GPU execution.

Fixtures live only in temporary directories. The real frozen templates/runtime
are read for the matrix checks, while subprocess execution is always mocked.
"""
from contextlib import ExitStack, contextmanager, nullcontext, redirect_stdout
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import io
import json
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch


PACKAGE = Path(__file__).resolve().parents[1]
if str(PACKAGE) not in sys.path:
    sys.path.insert(0, str(PACKAGE))
import run_controls_gpu23 as L


class LauncherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.templates = L.templates()

    @contextmanager
    def fixture(self):
        with tempfile.TemporaryDirectory(prefix="controls-launcher-qa-") as tmp:
            base = Path(tmp)
            root, out = base / "source", base / "output"
            root.mkdir()
            out.mkdir()
            manifest = root / "manifest.csv"
            manifest.write_text("mock manifest, not actual training data\n")
            args = SimpleNamespace(root=root, out=out, gpus=[2, 3], manifest=None)
            real_sha = L.ref.sha

            def checksum(path):
                p = Path(path)
                if p.name == "manifest.csv" and p.is_file():
                    return L.MANIFEST_SHA
                return real_sha(path)

            inventory = {"selected": [{"index": 2, "uuid": "GPU-physical-two"},
                                       {"index": 3, "uuid": "GPU-physical-three"}]}
            with ExitStack() as stack:
                stack.enter_context(patch.object(L, "locate_manifest", return_value=manifest))
                stack.enter_context(patch.object(L, "gpu_inventory", return_value=inventory))
                stack.enter_context(patch.object(L, "package_hashes", return_value={"launcher.py": "pinned"}))
                stack.enter_context(patch.object(L.ref, "sha", side_effect=checksum))
                yield args, manifest, base

    def test_real_templates_freeze_original_environment_and_runtime(self):
        self.assertEqual(set(self.templates), {"none", "boundary"})
        a = deepcopy(self.templates["none"])
        b = deepcopy(self.templates["boundary"])
        self.assertEqual(a["runtime_hashes"], b["runtime_hashes"])
        self.assertEqual(len(a["runtime_hashes"]), 12)
        a["spec"]["environment"].pop("mask_mode")
        b["spec"]["environment"].pop("mask_mode")
        self.assertEqual(a["spec"]["environment"], b["spec"]["environment"])
        self.assertEqual(a["settings"], b["settings"])
        self.assertEqual(a["settings"]["ppo"]["learning_rate_initial"], .00025)
        self.assertEqual(a["settings"]["ppo"]["learning_rate_floor"], .00005)

    def test_six_fresh_jobs_physical_gpu_assignment_and_template_immutability(self):
        before = deepcopy(self.templates)
        with self.fixture() as (args, _, _):
            plan = L.prepare(args)
            self.assertEqual([(j["method"], j["seed"]) for j in plan["jobs"]],
                             [(m, s) for s in (8, 42, 77) for m in ("none", "boundary")])
            self.assertEqual([j["physical_gpu"] for j in plan["jobs"]], [2, 3, 2, 3, 2, 3])
            self.assertEqual(len({j["job_dir"] for j in plan["jobs"]}), 6)
            for job in plan["jobs"]:
                self.assertEqual(job["spec"]["seed"], job["seed"])
                self.assertEqual(job["spec"]["environment"]["mask_mode"], job["method"])
                self.assertTrue(job["spec"]["fresh_weights"])
                self.assertFalse(job["source_weights_used"])
                self.assertNotIn("continuation", job["settings"])
                self.assertNotIn("continuation", job["spec"])
                self.assertEqual(job["settings"]["total_timesteps"], 5_000_000)
                self.assertEqual(job["device"], "cuda:0")
                self.assertEqual(job["evaluation"]["initial_seed"], 20260907)
                self.assertEqual(job["evaluation"]["seed"], 42)
            L.verify_plan(plan)
        self.assertEqual(self.templates, before)

    def test_identical_prepare_resumes_without_changing_frozen_files(self):
        with self.fixture() as (args, manifest, _):
            source_before = manifest.read_bytes()
            first = L.prepare(args)
            frozen = {str(p): p.read_bytes() for p in args.out.rglob("*") if p.is_file()}
            second = L.prepare(args)
            self.assertEqual(first, second)
            self.assertEqual(source_before, manifest.read_bytes())
            for path, contents in frozen.items():
                self.assertEqual(Path(path).read_bytes(), contents)

    def test_frozen_plan_rejects_device_and_source_changes(self):
        with self.fixture() as (args, _, _):
            plan = L.prepare(args)
            with patch.object(L, "package_hashes", return_value={"launcher.py": "changed"}):
                with self.assertRaisesRegex(RuntimeError, "code changed"):
                    L.verify_plan(plan)
            args.gpus = [3, 2]
            with self.assertRaisesRegex(RuntimeError, "Frozen plan changed"):
                L.prepare(args)
            source = Path(plan["jobs"][0]["snapshot"]) / "cost11_fourway_core.py"
            source.write_text(source.read_text() + "\n# changed in test fixture only\n")
            with self.assertRaisesRegex(RuntimeError, "Frozen runtime changed"):
                L.verify_plan(plan)

    def test_unrelated_existing_output_is_rejected(self):
        with self.fixture() as (args, manifest, _):
            protected = args.out / "existing_model.zip"
            protected.write_bytes(b"existing content")
            before = manifest.read_bytes()
            with self.assertRaisesRegex(RuntimeError, "unrelated"):
                L.prepare(args)
            self.assertEqual(protected.read_bytes(), b"existing content")
            self.assertEqual(manifest.read_bytes(), before)
            self.assertFalse((args.out / "none_seed8").exists())

    def test_job_directory_symlink_cannot_write_outside_output(self):
        with self.fixture() as (args, _, base):
            outside = base / "protected"
            outside.mkdir()
            (args.out / "none_seed8").symlink_to(outside, target_is_directory=True)
            with self.assertRaisesRegex(RuntimeError, "[Ss]ymlink"):
                L.prepare(args)
            self.assertEqual(list(outside.iterdir()), [])

    def test_dangling_manifest_symlink_rejected_before_copy(self):
        with self.fixture() as (args, _, base):
            folder = args.out / "none_seed8"
            folder.mkdir()
            L.ref.write_json(folder / "job_definition.json",
                             L.build_job("none", 8, self.templates["none"], args.out, 2, "GPU-physical-two"))
            outside = base / "must-not-be-created.csv"
            (folder / "manifest.csv").symlink_to(outside)
            with self.assertRaisesRegex(RuntimeError, "[Ss]ymlink"):
                L.prepare(args)
            self.assertFalse(outside.exists(), "Refusal must precede copying through a dangling symlink.")

    def test_dangling_runtime_symlink_rejected_before_copy(self):
        with self.fixture() as (args, _, base):
            folder = args.out / "none_seed8" / "source_snapshot"
            folder.mkdir(parents=True)
            L.ref.write_json(folder.parent / "job_definition.json",
                             L.build_job("none", 8, self.templates["none"], args.out, 2, "GPU-physical-two"))
            outside = base / "must-not-be-created.py"
            (folder / "cost11_fourway_core.py").symlink_to(outside)
            with self.assertRaisesRegex(RuntimeError, "[Ss]ymlink"):
                L.prepare(args)
            self.assertFalse(outside.exists(), "Refusal must precede copying through a dangling symlink.")

    def test_argument_output_symlink_is_not_silently_resolved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            protected = root / "protected"
            protected.mkdir()
            link = root / "link"
            link.symlink_to(protected, target_is_directory=True)
            with patch.object(sys, "argv", ["runner", "--root", str(root), "--out", str(link)]):
                with self.assertRaisesRegex(RuntimeError, "[Ss]ymlink"):
                    L.arguments()
            self.assertEqual(list(protected.iterdir()), [])

    def test_worker_uses_physical_uuid_and_fresh_process(self):
        args = SimpleNamespace(out=Path("/mock/output"))
        job = {"job_id": "none_seed42", "seed": 42, "physical_gpu": 2,
               "gpu_uuid": "GPU-exact-physical-two"}
        with patch.object(L.subprocess, "Popen") as popen, redirect_stdout(io.StringIO()):
            L.start_worker(args, job, "train")
        kwargs = popen.call_args.kwargs
        self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], "GPU-exact-physical-two")
        self.assertEqual(kwargs["env"]["PYTHONHASHSEED"], "42")
        self.assertTrue(kwargs["start_new_session"])
        self.assertIn("--_worker", popen.call_args.args[0])
        self.assertIn("train", popen.call_args.args[0])

    def _schedule(self, phase, fail=None):
        jobs = [{"job_id": f"{m}_seed{s}", "method": m, "seed": s,
                 "physical_gpu": 2 if m == "none" else 3}
                for s in (8, 42, 77) for m in ("none", "boundary")]
        processes, events = [], []

        class Process:
            def __init__(self, job, step):
                self.job, self.step, self.polls, self.code = job, step, 0, None

            def poll(self):
                if self.code is None:
                    self.polls += 1
                    if self.polls >= (3 if self.step in ("test", "validation") else 2):
                        self.code = 1 if fail == (self.job["job_id"], self.step) else 0
                        events.append(("done", self.job["job_id"], self.step, self.code))
                return self.code

        def start(args, job, step):
            live = [p for p in processes if p.code is None]
            if step in ("train", "check"):
                self.assertFalse(any(p.step in ("train", "check") and
                                     p.job["physical_gpu"] == job["physical_gpu"] for p in live))
            else:
                self.assertLess(sum(p.step in ("test", "validation") for p in live), 2)
                if phase == "all":
                    self.assertIn(("done", job["job_id"], "train", 0), events)
            events.append(("start", job["job_id"], step))
            p = Process(job, step)
            processes.append(p)
            return p

        with patch.object(L, "start_worker", side_effect=start), \
             patch.object(L.ref, "write_json"), patch.object(L.time, "sleep"), \
             patch.object(L, "report"), patch.object(L, "stop_workers"), \
             redirect_stdout(io.StringIO()):
            failures = L.launch(SimpleNamespace(out=Path("/mock/output")), {"jobs": jobs}, phase)
        return jobs, events, failures

    def test_queue_one_job_per_gpu_and_final_cpu_eval_after_each_training(self):
        jobs, events, failures = self._schedule("all")
        self.assertEqual(failures, [])
        starts = [e for e in events if e[0] == "start"]
        self.assertEqual(len(starts), 12)
        for job in jobs:
            self.assertEqual(starts.count(("start", job["job_id"], "train")), 1)
            self.assertEqual(starts.count(("start", job["job_id"], "test")), 1)
        # First completed model is evaluated before all six training jobs finish.
        self.assertLess(events.index(("start", "none_seed8", "test")),
                        events.index(("done", "boundary_seed77", "train", 0)))

    def test_failed_training_is_not_evaluated_other_independent_jobs_continue(self):
        _, events, failures = self._schedule("all", fail=("none_seed8", "train"))
        self.assertEqual(len(failures), 1)
        self.assertEqual(failures[0]["job"], "none_seed8")
        self.assertNotIn(("start", "none_seed8", "test"), events)
        self.assertIn(("done", "boundary_seed77", "test", 0), events)

    def test_check_and_eval_queues_never_start_training(self):
        for phase in ("check", "test", "validation"):
            with self.subTest(phase=phase):
                _, events, failures = self._schedule(phase)
                self.assertEqual(failures, [])
                self.assertEqual([e[2] for e in events if e[0] == "start"], [phase] * 6)

    def test_interruption_stops_only_the_two_started_worker_groups(self):
        jobs = [{"job_id": f"{m}_seed{s}", "physical_gpu": 2 if m == "none" else 3}
                for s in (8, 42, 77) for m in ("none", "boundary")]
        processes = [MagicMock(), MagicMock()]
        for process in processes:
            process.poll.return_value = None
        with patch.object(L, "start_worker", side_effect=processes) as start, \
             patch.object(L.time, "sleep", side_effect=KeyboardInterrupt), \
             patch.object(L, "stop_workers") as stop, redirect_stdout(io.StringIO()):
            with self.assertRaises(KeyboardInterrupt):
                L.launch(SimpleNamespace(out=Path("/mock/output")), {"jobs": jobs}, "all")
        self.assertEqual(start.call_count, 2)
        self.assertEqual(set(stop.call_args.args[0]), set(processes))

    def test_stop_workers_signals_active_groups_then_waits_for_recovery(self):
        a, b, done = MagicMock(), MagicMock(), MagicMock()
        a.pid, b.pid, done.pid = 100001, 100002, 100003
        a.poll.return_value = b.poll.return_value = None
        done.poll.return_value = 0
        with patch.object(L.os, "killpg") as signal_group:
            L.stop_workers([a, b, done])
        self.assertEqual([c.args[0] for c in signal_group.call_args_list], [100001, 100002])
        self.assertTrue(all(c.args[1] == L.signal.SIGINT for c in signal_group.call_args_list))
        for process in (a, b, done):
            process.wait.assert_called_once()

    def test_preflight_failure_blocks_every_training_job(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(root=Path(tmp), out=Path(tmp) / "out", phase="all", _worker=None, gpus=[2, 3])
            failed = [{"job": "none_seed42", "phase": "check", "exit_code": 1}]
            with patch.object(L, "arguments", return_value=args), \
                 patch.object(L.ref, "lock", return_value=nullcontext()), \
                 patch.object(L, "prepare", return_value={"jobs": []}), \
                 patch.object(L, "launch", return_value=failed) as launch, \
                 patch.object(L, "report") as report, redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "no training has been started"):
                    L.main()
            self.assertEqual([c.args[2] for c in launch.call_args_list], ["check"])
            report.assert_called_once()

    def test_describe_is_read_only_without_server_or_gpu_access(self):
        args = SimpleNamespace(phase="describe", _worker=None)
        with patch.object(L, "arguments", return_value=args), \
             patch.object(L, "prepare") as prepare, patch.object(L, "launch") as launch, \
             patch.object(L, "gpu_inventory") as gpu, patch.object(L.ref, "write_json") as write, \
             redirect_stdout(io.StringIO()) as output:
            L.main()
        prepare.assert_not_called()
        launch.assert_not_called()
        gpu.assert_not_called()
        write.assert_not_called()
        self.assertEqual(json.loads(output.getvalue())["independent_fresh_runs"], 6)

    def test_report_phase_does_not_prepare_or_launch_workers(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(root=Path(tmp), out=Path(tmp) / "out", phase="report", _worker=None)
            with patch.object(L, "arguments", return_value=args), \
                 patch.object(L.ref, "lock", return_value=nullcontext()), \
                 patch.object(L.ref, "read_json", return_value={}), \
                 patch.object(L, "verify_plan"), patch.object(L, "report") as report, \
                 patch.object(L, "prepare") as prepare, patch.object(L, "launch") as launch:
                L.main()
            report.assert_called_once()
            prepare.assert_not_called()
            launch.assert_not_called()

    def test_manifest_exact_counts_and_cross_split_uniqueness(self):
        rows = []
        for (source, split), count in L.COUNTS.items():
            for _ in range(count):
                i = len(rows)
                rows.append(dict(source=source, split=split, map_id=f"map{i}",
                                 sha256=f"hash{i}", path=f"/mock/maps/{i}.npy"))
        args = SimpleNamespace(root=Path("/mock"), manifest=Path("manifest.csv"))
        with patch.object(Path, "is_file", return_value=True), \
             patch.object(Path, "is_symlink", return_value=False), \
             patch.object(L.ref, "sha", return_value=L.MANIFEST_SHA), \
             patch.object(L.ref, "rows", return_value=rows):
            self.assertEqual(L.locate_manifest(args), Path("/mock/manifest.csv"))
            rows[0]["split"] = "validation"
            with self.assertRaisesRegex(RuntimeError, "split counts"):
                L.locate_manifest(args)
            rows[0]["split"] = "train"
            rows[-1]["map_id"] = rows[0]["map_id"]
            with self.assertRaisesRegex(RuntimeError, "Duplicate/cross-split"):
                L.locate_manifest(args)


if __name__ == "__main__":
    unittest.main()
