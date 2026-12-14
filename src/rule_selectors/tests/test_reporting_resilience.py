"""Regression tests for startup reporting and atomic compact uploads.

Fixtures use only this test's temporary suite and package metadata. They do not
read server experiment outputs, wait for real workers, or require a finalized
package manifest.
"""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import zipfile


PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
import run_mask_only as R


class FixtureWaitStopped(RuntimeError):
    pass


class ReportingResilienceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "suite"
        self.root.mkdir()
        self.out = self.root / R.OUT
        self.out.mkdir()
        self.package = Path(self.temp.name) / "package"
        self.package.mkdir()
        (self.package / "PROTOCOL.json").write_text(
            '{"fixture": true}\n', encoding="utf-8"
        )
        (self.package / "PACKAGE_SHA256.json").write_text(
            '{"files": {}}\n', encoding="utf-8"
        )
        package_patch = mock.patch.object(R, "PACKAGE", self.package)
        package_patch.start()
        self.addCleanup(package_patch.stop)

    def upload_json(self, name):
        with zipfile.ZipFile(self.out / "NEXT_UPLOAD.zip") as archive:
            self.assertIsNone(archive.testzip())
            return json.loads(archive.read(name))

    def make_previous_upload(self):
        target = self.out / "NEXT_UPLOAD.zip"
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("previous.txt", "Last complete upload remains usable.")
        return target.read_bytes()

    def test_first_wait_has_current_launch_snapshot_before_any_rollout(self):
        observed = []

        def wait_fixture(root, callback, **kwargs):
            self.assertEqual(Path(root), self.root)
            self.assertEqual(kwargs["poll_seconds"], 30.0)
            # The startup snapshot is already available before the first gate.
            observed.append(self.upload_json("status.json"))
            callback({"state": "waiting", "reason": "Fixture baseline still running"}, 0.0)
            # The first waiting observation must immediately replace that ZIP.
            observed.append(self.upload_json("status.json"))
            raise FixtureWaitStopped("fixture wait ends without a rollout")

        record = {"map_id": "fixture_validation_map", "source": "synthetic", "split": "validation"}
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(R, "verify_package", return_value={"fixture.py": "frozen"}))
            stack.enter_context(mock.patch.object(R, "records", return_value=[record]))
            stack.enter_context(mock.patch.object(R, "independent_refs", return_value={}))
            stack.enter_context(mock.patch.object(R, "csv_read", return_value=[]))
            tasks=[dict(record=record,policy="original_random",rule_run_seed=42,mask_family="strict",reference_rows={})]*16
            stack.enter_context(mock.patch("original_selector_gate.frozen_gate_records", return_value=tasks))
            stack.enter_context(mock.patch.object(R, "PHASES", ("strict_validation",)))
            stack.enter_context(mock.patch.object(R, "PHASE_COUNTS", {"strict_validation": 1}))
            stack.enter_context(mock.patch.object(R, "PLAN", (("straight", (0,)),)))
            stack.enter_context(mock.patch.object(R, "cached_route", return_value=None))
            stack.enter_context(mock.patch.object(R, "wait_until_ready", side_effect=wait_fixture))
            validate = stack.enter_context(mock.patch.object(R, "validate_map"))
            rollout = stack.enter_context(mock.patch.object(R, "native_rollout"))
            stack.enter_context(mock.patch.object(R, "export_results"))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            with self.assertRaisesRegex(FixtureWaitStopped, "without a rollout"):
                R.run(self.root, "fixture-first-wait")
            validate.assert_not_called()
            rollout.assert_not_called()

        self.assertEqual(len(observed), 2)
        self.assertEqual(observed[0]["state"], "running")
        self.assertEqual(observed[1]["state"], "waiting_cpu")
        self.assertEqual(observed[1]["cpu_reason"], "Fixture baseline still running")
        self.assertEqual(observed[1]["cpu_wait_seconds_current"], 0.0)
        for snapshot in observed:
            self.assertEqual(snapshot["launch_id"], "fixture-first-wait")
            self.assertEqual(snapshot["completed_maps_total"], 0)
            self.assertEqual(snapshot["completed_routes_total"], 0)
        self.assertEqual(self.upload_json("status.json")["state"], "stopped")

    def test_unreadable_optional_input_is_skipped_but_upload_is_valid(self):
        R.write_json(self.out / "status.json", {"launch_id": "read-fixture", "state": "waiting_cpu"})
        missing_during_read = self.out / "summary.csv"
        missing_during_read.write_text("fixture input\n", encoding="utf-8")
        original_read_bytes = Path.read_bytes

        def read_bytes(path):
            if path == missing_during_read:
                raise FileNotFoundError("fixture input disappeared before its read")
            return original_read_bytes(path)

        with mock.patch.object(Path, "read_bytes", new=read_bytes):
            R.make_upload(self.out)

        self.assertEqual(self.upload_json("status.json")["launch_id"], "read-fixture")
        with zipfile.ZipFile(self.out / "NEXT_UPLOAD.zip") as archive:
            self.assertNotIn("summary.csv", archive.namelist())
            self.assertIn("package/PROTOCOL.json", archive.namelist())
            self.assertIn("package/PACKAGE_SHA256.json", archive.namelist())
            self.assertIn("TRACE_LOCATION.txt", archive.namelist())

    def test_output_write_error_is_not_swallowed_and_keeps_previous_upload(self):
        previous_bytes = self.make_previous_upload()
        R.write_json(self.out / "status.json", {"state": "running", "launch_id": "write-fixture"})
        original_writestr = zipfile.ZipFile.writestr

        def writestr(archive, name, data, *args, **kwargs):
            if name == "status.json":
                raise OSError("fixture ZIP output device full")
            return original_writestr(archive, name, data, *args, **kwargs)

        with mock.patch.object(zipfile.ZipFile, "writestr", new=writestr):
            with self.assertRaisesRegex(OSError, "ZIP output device full"):
                R.make_upload(self.out)
            self.assertEqual((self.out / "NEXT_UPLOAD.zip").read_bytes(), previous_bytes)
            console = io.StringIO()
            with contextlib.redirect_stdout(console):
                R.upload_safely(self.out)

        self.assertIn("[UPLOAD SKIPPED] OSError fixture ZIP output device full", console.getvalue())
        self.assertEqual((self.out / "NEXT_UPLOAD.zip").read_bytes(), previous_bytes)
        with zipfile.ZipFile(self.out / "NEXT_UPLOAD.zip") as archive:
            self.assertEqual(archive.read("previous.txt"), b"Last complete upload remains usable.")
            self.assertIsNone(archive.testzip())

    def test_initial_verify_failure_records_this_launch_as_stopped(self):
        R.write_json(self.out / "status.json", {"state": "completed", "launch_id": "old-completed-launch"})
        self.make_previous_upload()
        with mock.patch.object(R, "verify_package", side_effect=RuntimeError("fixture frozen manifest mismatch")), \
             mock.patch.object(R, "records") as records, \
             mock.patch.object(R, "export_results") as export, \
             contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "frozen manifest mismatch"):
                R.run(self.root, "new-failed-launch")
        records.assert_not_called()
        export.assert_called_once_with(self.out, [], [], [])

        status = R.read_json(self.out / "status.json")
        self.assertEqual(status["state"], "stopped")
        self.assertEqual(status["launch_id"], "new-failed-launch")
        self.assertEqual(status["error_type"], "RuntimeError")
        self.assertEqual(status["error"], "fixture frozen manifest mismatch")
        error = R.read_json(self.out / "error.json")
        self.assertEqual(error["launch_id"], "new-failed-launch")
        self.assertIn("fixture frozen manifest mismatch", error["traceback"])
        self.assertEqual(self.upload_json("status.json"), status)
        self.assertEqual(self.upload_json("error.json"), error)


if __name__ == "__main__":
    unittest.main()
