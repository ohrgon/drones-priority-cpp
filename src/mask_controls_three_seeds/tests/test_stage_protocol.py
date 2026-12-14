"""Portable stage-protocol checks; no Torch, model loading or optimizer updates.

Run from the package directory:
    python -B -m unittest discover -s tests -p test_stage_protocol.py -v
"""
from __future__ import annotations

import ast
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
import controls_continuation as C
import controls_training as T

UNCHANGED_MAIN_FUNCTIONS = (
    "_own", "_version_check", "verify_job", "_restore_native_train_function",
    "_completed_stage", "_merged_sampler_logs", "_freeze_stage",
)


def functions(path):
    return {node.name: ast.dump(node, include_attributes=False)
            for node in ast.parse(path.read_text(encoding="utf-8")).body
            if isinstance(node, ast.FunctionDef)}


class StageProtocolTests(unittest.TestCase):
    def test_seven_main_helpers_have_identical_ast(self):
        original = functions(PACKAGE / "provenance" / "original_seed_training.py")
        adapted = functions(PACKAGE / "controls_training.py")
        self.assertEqual(len(UNCHANGED_MAIN_FUNCTIONS), 7)
        for name in UNCHANGED_MAIN_FUNCTIONS:
            with self.subTest(function=name):
                self.assertEqual(adapted[name], original[name])

    def test_actual_cumulative_steps(self):
        self.assertEqual(T.TARGETS, (5_000_000, 20_000_000, 40_000_000))
        rollout = 8 * 1024
        actual = [((target + rollout - 1) // rollout) * rollout for target in T.TARGETS]
        self.assertEqual(actual, [5_005_312, 20_004_864, 40_001_536])

    def test_real_patch_keeps_guards_and_recovery(self):
        for method in ("none", "boundary"):
            with self.subTest(method=method):
                path = PACKAGE / "runtime" / method / (C.TRAINER + ".py")
                self.assertEqual(C.sha(path), C.TRAINER_SHA256)
                patched, _ = C.patch_train_sb3(path.read_text(encoding="utf-8"))
                tree = ast.parse(patched)
                guards = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                          and isinstance(n.func, ast.Name) and n.func.id == "_ext_assert"]
                self.assertEqual(len(guards), 2)
                self.assertEqual({tuple(a.id for a in n.args) for n in guards},
                                 {("self", "spec", "settings"), ("model", "spec", "settings")})
                learns = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                          and isinstance(n.func, ast.Attribute) and n.func.attr == "learn"]
                self.assertEqual(len(learns), 1)
                reset = [k.value for k in learns[0].keywords if k.arg == "reset_num_timesteps"]
                self.assertEqual(len(reset), 1)
                self.assertIsInstance(reset[0], ast.Constant)
                self.assertIs(reset[0].value, False)
                called = {n.func.id for n in ast.walk(tree)
                          if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
                self.assertTrue({"save_model", "save_resume", "restore_rng", "_ext_after_update"} <= called)
                self.assertNotIn("model = SaveAfterUpdate(**common)", patched)

    def test_six_jobs_twelve_continuation_boundaries(self):
        """Exercise the actual stage loop; mock only runtime/model execution."""
        self.assertEqual(len(T.INVARIANT_SPEC_FIELDS), 19)
        boundaries = 0
        with tempfile.TemporaryDirectory(prefix="controls_stage_protocol_") as tmp:
            root = Path(tmp)
            manifest = root / "manifest.csv"
            manifest.write_text("fixture metadata only; no maps or models loaded\n", encoding="utf-8")
            for method in ("none", "boundary"):
                template = json.loads((PACKAGE / "templates" / (method + ".json")).read_text())
                for seed in (8, 42, 77):
                    with self.subTest(method=method, seed=seed):
                        job = deepcopy(template)
                        job.update(method=method, seed=seed, device="cpu",
                                   job_dir=str(root / (method + "_" + str(seed))),
                                   manifest=str(manifest), snapshot=str(PACKAGE / "runtime" / method),
                                   checkpoint_interval=1_000_000)
                        job["spec"].update(seed=seed, run_id=f"control_{method}_seed{seed}",
                                           fresh_weights=True, source_weights_used=False)
                        job["settings"]["device"] = "cpu"
                        calls = []

                        def fake_train(spec, settings, records, run):
                            run = Path(run)
                            run.mkdir(parents=True, exist_ok=True)
                            (run / "last_model.zip").write_bytes(b"fixture: never loaded")
                            calls.append((deepcopy(spec), deepcopy(settings), run))

                        def fake_completed(stage, rt, records, assigned_seed):
                            actual = ((stage["nominal_target"] + 8191) // 8192) * 8192
                            model = Path(stage["run_dir"]) / "last_model.zip"
                            return dict(**stage, model_path=str(model), model_sha256=C.sha(model),
                                        status=dict(actual_timesteps=actual, episodes=100,
                                                    ppo_epoch_counter=actual // 8192 * 4))

                        rt = SimpleNamespace(trainer=SimpleNamespace(
                            __file__=str(PACKAGE / "runtime" / method / (C.TRAINER + ".py")),
                            train_run=fake_train))
                        report = {"manifest_sha256": C.sha(manifest)}
                        with patch.object(T, "_verified_runtime", return_value=(rt, [], report)), \
                             patch.object(T, "_restore_native_train_function"), \
                             patch.object(T, "_merged_sampler_logs", return_value=[]), \
                             patch.object(T, "_completed_stage", side_effect=fake_completed), \
                             patch.object(C, "install_continuation") as install, \
                             redirect_stdout(io.StringIO()):
                            result = T.train_job(job)
                        self.assertEqual(len(calls), 3)
                        self.assertEqual(install.call_count, 2)
                        self.assertEqual(result["actual_timesteps"], 40_001_536)
                        self.assertFalse(result["preexisting_model_weights_used"])
                        for index, (spec, settings, run) in enumerate(calls):
                            self.assertEqual(settings["total_timesteps"], T.TARGETS[index])
                            for field in T.INVARIANT_SPEC_FIELDS:
                                self.assertEqual(spec.get(field), job["spec"].get(field), field)
                            if index:
                                boundaries += 1
                                self.assertEqual(settings["ppo"]["learning_rate_initial"], 5e-5)
                                self.assertEqual(settings["ppo"]["learning_rate_floor"], 5e-5)
                                source = settings["continuation"]
                                self.assertEqual(Path(source["source_model"]), calls[index - 1][2] / "last_model.zip")
                                self.assertEqual(source["source_seed"], seed)
                                self.assertEqual(source["source_method"], method)
                            else:
                                self.assertEqual(settings["ppo"]["learning_rate_initial"], 2.5e-4)
                                self.assertNotIn("continuation", settings)
        self.assertEqual(boundaries, 12)


if __name__ == "__main__":
    unittest.main()
