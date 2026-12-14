"""Exercise an actual v1 prepare result through the v2 adoption path.

Run from the suite/build root:
    python3 -B -m unittest discover -s b124_same_schedule_v2/tests \
        -p test_legacy_plan_v2.py -v

The original sibling b124_same_schedule_v1 package must be present. Its launcher
and b124_training.py are loaded from their real paths under unique module names;
the actual v1 templates and runtime files create the temporary frozen jobs.
The v2 launcher is also loaded under a unique name, so other test modules' normal
imports cannot accidentally substitute either launcher. No package is edited.

Only fake controls/manifest hashes, manifest discovery, two GPU identities, and
the final Popen call are mocked. v2 verify_package is isolated here because the
deliverable manifest may be frozen after this integration test; verification of
v1 package hashes, v2 scientific-source equality, frozen jobs, and snapshots is
real. No training, model load, NVIDIA query or server-output access occurs.
"""
from __future__ import annotations

from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


V2_PACKAGE = Path(__file__).resolve().parents[1]
V1_PACKAGE = V2_PACKAGE.parent / "b124_same_schedule_v1"


def load_exact_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load exact test source: " + str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


class LegacyPlanAdoptionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not V1_PACKAGE.is_dir():
            raise RuntimeError("This integration test requires the unchanged sibling v1 package.")
        cls.legacy = load_exact_module("_b124_legacy_plan_fixture_v1", V1_PACKAGE / "run_b124_gpu23.py")
        cls.current = load_exact_module("_b124_legacy_plan_fixture_v2", V2_PACKAGE / "run_b124_gpu23.py")
        # Only helper imports use the path; the tested trainer itself has the
        # original v1 __file__, so its PACKAGE/templates remain the real v1 ones.
        with patch.dict(sys.modules), patch.object(sys, "path", [str(V1_PACKAGE)] + sys.path):
            cls.real_v1_training = load_exact_module(
                "_b124_legacy_plan_fixture_training_v1", V1_PACKAGE / "b124_training.py")
        cls.v1_source_before = cls.legacy.package_hashes()
        cls.scientific_files = cls.current.read(V2_PACKAGE / "provenance" / "legacy_package_v1.json")["files"]
        cls.v2_scientific_before = {
            rel: cls.current.sha(V2_PACKAGE / rel) for rel in cls.scientific_files
            if rel not in ("run_b124_gpu23.py", "START_AFTER_CONTROLS_GPU23.sh")}
        if cls.legacy.sha(V1_PACKAGE / "b124_training.py") != cls.current.sha(V2_PACKAGE / "b124_training.py"):
            raise RuntimeError("This compatibility test requires the unchanged scientific training code.")

    @classmethod
    def tearDownClass(cls):
        if cls.legacy.package_hashes() != cls.v1_source_before:
            raise AssertionError("The integration test changed an original v1 package input.")
        after = {rel: cls.current.sha(V2_PACKAGE / rel) for rel in cls.v2_scientific_before}
        if after != cls.v2_scientific_before:
            raise AssertionError("The integration test changed a v2 scientific source input.")

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="b124_legacy_plan_fixture_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.out = self.root / self.legacy.DEFAULT_OUT
        self.out.mkdir()
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.dict(sys.modules, {"b124_training": self.real_v1_training}))
        # This is the only verification boundary bypassed. The scientific-source,
        # actual legacy package and frozen output checks in verify_plan stay real.
        self.v2_delivery_check = self.stack.enter_context(patch.object(self.current, "verify_package"))
        self.inventory = {gpu: dict(index=gpu, uuid=f"GPU-legacy-fixture-{gpu}") for gpu in (2, 3)}
        controls_path = self.root / self.legacy.CONTROLS_OUT / "plan.json"
        dump(controls_path, dict(jobs=[
            dict(job_id=f"{method}_seed{seed}", physical_gpu=gpu,
                 gpu_uuid=self.inventory[gpu]["uuid"], method=method, seed=seed)
            for gpu, method in ((2, "none"), (3, "boundary")) for seed in (8, 42, 77)]))
        self.manifest = self.root / "fixture_manifest.csv"
        self.manifest.write_text("map_id,path,sha256,source,split\nfixture,/not-used,fixture,synthetic,train\n")
        for module in (self.legacy, self.current):
            self.stack.enter_context(patch.object(module, "CONTROLS_PLAN_SHA", self.legacy.sha(controls_path)))
            self.stack.enter_context(patch.object(module, "MANIFEST_SHA", self.legacy.sha(self.manifest)))
        with patch.object(self.legacy, "locate_manifest", return_value=self.manifest) as locator, \
             patch.object(self.legacy, "gpu_inventory", return_value=self.inventory) as inventory:
            # Real v1 prepare calls its real package verifier, the original job
            # builder, snapshot copying, checksums and freezing implementation.
            self.plan = self.legacy.prepare(self.root, self.out)
        locator.assert_called_once_with(self.root)
        inventory.assert_called_once_with()
        self.plan_path = self.out / "plan.json"
        self.original_plan_bytes = self.plan_path.read_bytes()
        self.frozen_files = [self.plan_path, self.out / "initializing.json"]
        for job in self.plan["jobs"]:
            folder = Path(job["job_dir"])
            self.frozen_files.extend([folder / "job_definition.json", Path(job["manifest"])])
            self.frozen_files.extend(Path(job["snapshot"]) / name for name in job["runtime_hashes"])
        self.frozen_before = {path: self.current.sha(path) for path in self.frozen_files}
        self.addCleanup(self.assert_frozen_inputs_unchanged)

    def assert_frozen_inputs_unchanged(self):
        self.assertEqual(self.plan_path.read_bytes(), self.original_plan_bytes)
        self.assertEqual({path: self.current.sha(path) for path in self.frozen_files}, self.frozen_before)

    def test_actual_v1_prepared_six_job_plan_is_accepted_by_v2_verify(self):
        self.assertEqual(self.plan["version"], self.current.LEGACY_VERSION)
        self.assertEqual(self.plan["request"]["package_hashes"], self.legacy.package_hashes())
        self.assertEqual([(j["B"], j["seed"]) for j in self.plan["jobs"]],
                         [(b, s) for b in (1, 2, 4) for s in (8, 77)])
        self.current.verify_plan(self.plan)
        self.v2_delivery_check.assert_called_once_with()

    def test_v2_prepare_returns_unchanged_legacy_plan_without_rediscovery(self):
        with patch.object(self.current, "gpu_inventory", side_effect=AssertionError("Must not rediscover GPUs")) as gpu, \
             patch.object(self.current, "locate_manifest", side_effect=AssertionError("Must not rediscover manifest")) as manifest:
            adopted = self.current.prepare(self.root, self.out)
        self.assertEqual(adopted, self.plan)
        self.assertEqual(adopted, json.loads(self.original_plan_bytes))
        gpu.assert_not_called()
        manifest.assert_not_called()
        self.assertGreaterEqual(self.v2_delivery_check.call_count, 1)

    def test_changed_legacy_package_hash_in_plan_is_rejected(self):
        changed = deepcopy(self.plan)
        changed["request"]["package_hashes"]["run_b124_gpu23.py"] = "0" * 64
        with self.assertRaisesRegex(RuntimeError, "Original v1 plan source hashes changed"):
            self.current.verify_plan(changed)

    def test_tampered_temporary_frozen_job_definition_is_rejected(self):
        definition = Path(self.plan["jobs"][0]["job_dir"]) / "job_definition.json"
        before = definition.read_bytes()
        try:
            changed = self.current.read(definition)
            changed["spec"]["beta"] = 0.25
            dump(definition, changed)
            with self.assertRaisesRegex(RuntimeError, "Job definition hash changed"):
                self.current.verify_plan(self.plan)
        finally:
            definition.write_bytes(before)

    def test_tampered_temporary_runtime_snapshot_is_rejected(self):
        job = self.plan["jobs"][0]
        path = Path(job["snapshot"]) / next(iter(job["runtime_hashes"]))
        before = path.read_bytes()
        try:
            path.write_bytes(before + b"\n# temporary fixture tamper\n")
            with self.assertRaisesRegex(RuntimeError, "Frozen native runtime differs"):
                self.current.verify_plan(self.plan)
        finally:
            path.write_bytes(before)

    def test_v2_worker_command_keeps_plan_job_and_gpu_assignment(self):
        for job in self.plan["jobs"]:
            for phase in ("check", "train", "test"):
                with self.subTest(job=job["job_id"], phase=phase), \
                     patch.object(self.current.subprocess, "Popen", return_value=SimpleNamespace(pid=123456)) as popen, \
                     patch.dict(self.current.os.environ, {"CUDA_VISIBLE_DEVICES": "0,1"}), \
                     redirect_stdout(io.StringIO()):
                    process = self.current.start_worker(self.plan, job, phase)
                    self.assertEqual(process.pid, 123456)
                    command = popen.call_args.args[0]
                    self.assertEqual(command, [sys.executable, str(V2_PACKAGE / "run_b124_gpu23.py"),
                        "--worker", phase, "--job", job["job_id"], "--plan", str(self.plan_path)])
                    self.assertEqual(popen.call_args.kwargs["cwd"], str(V2_PACKAGE))
                    env = popen.call_args.kwargs["env"]
                    self.assertEqual(env["CUDA_VISIBLE_DEVICES"], job["gpu_uuid"] if phase == "train" else "")
                    self.assertEqual(env["PYTHONHASHSEED"], str(job["seed"]))
                    self.assertEqual(job["physical_gpu"], 2 if job["seed"] == 8 else 3)
                    if phase != "train":
                        self.assertEqual(env["OMP_NUM_THREADS"], "4")
        self.current.verify_plan(self.plan)


if __name__ == "__main__":
    unittest.main()
