"""Native NumPy integration and protocol checks. No torch/model load/training."""
from __future__ import annotations

import ast
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
sys.path.insert(0, str(PACKAGE / "runtime" / "relaxed"))

import b124_training as T
import b124_core_guard as G
import core_ch4_bounded_b6 as bounded
import full_v2_utils as U

SERIAL = 0


def native(B, seed=8, patch=True):
    global SERIAL
    SERIAL += 1
    path = PACKAGE / "runtime" / "relaxed" / "c3nt_cost_sweep_generated_core.py"
    name = f"_b124_native_training_test_{SERIAL}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    if patch:
        G.install_budget_guard(module, B, T.C.sha(path))
    factory = module.wrap_factory(bounded.make_core)
    rt = SimpleNamespace(core=module, trainer=SimpleNamespace(
        ExperimentEnvConfig=bounded.ExperimentEnvConfig, make_core=factory))
    job = T.build_job_template(1, seed)
    job["spec"]["environment"]["detour_budget_max"] = B
    return rt, job["spec"]


class TrainingProtocolTests(unittest.TestCase):
    def test_runtime_and_guard_authentication(self):
        evidence = T.C.read_json(PACKAGE / "provenance" / "training_sources.json")
        self.assertEqual(len(evidence["runtime_hashes"]), 9)
        for name, sha in evidence["runtime_hashes"].items():
            self.assertEqual(T.C.sha(PACKAGE / "runtime" / "relaxed" / name), sha)
        self.assertEqual(T.C.sha(PACKAGE / "b124_core_guard.py"), T.GUARD_SHA256)
        self.assertEqual(T.C.sha(T.C.__file__), evidence["continuation_reference_sha256"])

    def test_all_six_jobs_retain_matched_learning_protocol(self):
        for B in (1, 2, 4):
            for seed in (8, 77):
                job = T.build_job_template(B, seed)
                self.assertEqual(T.validate_job_configuration(job), (B, seed))
                self.assertEqual(job["spec"]["environment"]["mask_mode"], "relaxed")
                self.assertEqual(job["spec"]["reward_definition"]["cost_multiplier"], 11.0)
                self.assertEqual(job["spec"]["environment"]["step_budget_factor"], 5.0)
                self.assertEqual(job["spec"]["environment"]["tradeoff_beta"], .5)
                self.assertEqual(job["settings"]["checkpoint_every_timesteps"], 5_000_000)
                self.assertTrue(job["settings"]["retain_completed_resume"])
        self.assertEqual([((n + 8191) // 8192) * 8192 for n in T.TARGETS], list(T.ACTUAL_TARGETS))
        self.assertEqual([n // 8192 * 4 for n in T.ACTUAL_TARGETS], [2444, 9768, 19532])

    def test_protocol_drift_rejected(self):
        for B, seed in ((0, 8), (6, 8), (1, 42), (True, 8)):
            with self.assertRaises(RuntimeError):
                T.build_job_template(B, seed)
        mutations = [lambda j: j.update(B=2),
                     lambda j: j["settings"]["ppo"].update(learning_rate_initial=5e-5),
                     lambda j: j["spec"]["environment"].update(detour_budget_max=6),
                     lambda j: j["spec"]["reward_definition"].update(cost_multiplier=5),
                     lambda j: j["settings"].update(total_timesteps=40_000_000),
                     lambda j: j["settings"].update(map_sequence_seed=123),
                     lambda j: j["settings"].update(continuation={"source_model":"external.zip"})]
        for change in mutations:
            job = T.build_job_template(1, 8)
            change(job)
            with self.assertRaises(RuntimeError):
                T.validate_job_configuration(job)

    def test_real_native_B_transitions_all_assigned_seeds(self):
        for B in (1, 2, 4):
            for seed in (8, 77):
                rt, spec = native(B, seed)
                receipt = T._native_budget_check(rt, spec, seed)
                self.assertEqual(receipt["B"], B)
                self.assertTrue(all(receipt["events"].values()))
                self.assertEqual(receipt["optimizer_updates"], 0)
                self.assertEqual(receipt["test_or_validation_arrays_loaded"], 0)

    def test_original_B6_guard_is_required_for_B1(self):
        rt, spec = native(1, patch=False)
        with self.assertRaisesRegex(RuntimeError, "B must remain 6"):
            T._native_budget_check(rt, spec, 8)

    def test_guard_is_idempotent_and_one_B_per_worker(self):
        rt, _ = native(2)
        receipt = G.install_budget_guard(rt.core, 2, G.NATIVE_SHA256)
        self.assertEqual(receipt["assigned_B"], 2)
        with self.assertRaises(RuntimeError):
            G.install_budget_guard(rt.core, 4, G.NATIVE_SHA256)

    def test_native_B6_patched_and_original_trace_equal(self):
        patched, spec = native(6)
        original, _ = native(6, patch=False)
        cfg = bounded.ExperimentEnvConfig(**spec["environment"])
        a = np.zeros((50, 50), dtype=np.uint8)
        a[20:24, 20:24] = np.arange(16, dtype=np.uint8).reshape(4, 4) % 5 + 1
        c = patched.trainer.make_core(cfg)
        d = original.trainer.make_core(cfg)
        o1, _ = c.reset(a, start=(20, 20), heading=0, seed=8)
        o2, _ = d.reset(a, start=(20, 20), heading=0, seed=8)
        while not c._done:
            for key in o1:
                np.testing.assert_array_equal(o1[key], o2[key])
            np.testing.assert_array_equal(c.action_masks(), d.action_masks())
            action = int(np.flatnonzero(c.action_masks())[c.steps % int(sum(c.action_masks()))])
            o1, r1, te1, tr1, _ = c.step(action)
            o2, r2, te2, tr2, _ = d.step(action)
            self.assertEqual((r1, te1, tr1), (r2, te2, tr2))
            self.assertEqual(c.elapsed_time_sec, d.elapsed_time_sec)
        self.assertTrue(d._done)

    def test_both_continuation_targets_use_fixed_LR_and_own_source(self):
        job = T.build_job_template(4, 77)
        base = job["spec"]
        base["nrg1_protocol_sha256"] = "source-protocol"
        for index, target in enumerate(T.TARGETS[1:], 1):
            previous = T.TARGETS[index - 1]
            actual = T.ACTUAL_TARGETS[index - 1]
            source = dict(case_dir="/diagnostic/own-stage", spec=base, settings=job["settings"],
                          status=dict(actual_timesteps=actual, episodes=10,
                                      ppo_epoch_counter=actual // 8192 * 4),
                          source_model_sha256="own-source-hash")
            sp, st = T.C.extension_config(source, target, 5_000_000)
            self.assertEqual(st["total_timesteps"], target)
            self.assertEqual(st["ppo"]["learning_rate_initial"], 5e-5)
            self.assertEqual(st["ppo"]["learning_rate_floor"], 5e-5)
            self.assertEqual(st["continuation"]["source_step"], actual)
            self.assertEqual(sp["seed"], 77)
            self.assertEqual(sp["environment"]["detour_budget_max"], 4)
            self.assertFalse(sp["fresh_weights"])
            self.assertEqual(st["continuation"]["source_model_sha256"], "own-source-hash")

    def test_native_continuation_patch_has_no_evaluation_hook(self):
        source = (PACKAGE / "runtime" / "relaxed" / (T.C.TRAINER + ".py")).read_text()
        patch, diff = T.C.patch_train_sb3(source)
        tree = ast.parse(patch)
        calls = [n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
        self.assertIn("_ext_load_5m", calls)
        self.assertIn("_ext_after_update", calls)
        self.assertNotIn("_b124_boundary", calls)
        self.assertNotIn("run_worker", calls)
        self.assertIn("reset_num_timesteps=False", patch)

    def test_sampler_replay_uses_assigned_seed_and_preserves_rng(self):
        records = [SimpleNamespace(map_id=f"m{i}", sha256=f"fixture{i}", pattern="fixture", tier=1,
                                   source="synthetic") for i in range(4)]
        rt = SimpleNamespace(utils=U)
        settings = dict(num_envs=2, map_sequence_seed=20260506)
        for seed in (8, 77):
            with tempfile.TemporaryDirectory() as folder:
                expected = []
                for rank in range(2):
                    order = U.BalancedMapOrder(records, settings["map_sequence_seed"] + seed * 1009 + rank)
                    rows = []
                    for episode in range(1, 8):
                        rec = records[order.next_index()]
                        rows.append(dict(rank=rank, episode=episode, sequence_position=episode,
                                         map_id=rec.map_id, pattern=rec.pattern, tier=rec.tier, source=rec.source))
                    T.C.write_csv(Path(folder) / f"map_order_rank{rank}.csv", rows)
                    expected.append(order.state_dict())
                before = np.random.get_state()
                states, evidence = T.C.rebuild_orders(rt, records, folder, settings, seed)
                after = np.random.get_state()
                self.assertEqual(T.C.digest([s["order"] for s in states]), T.C.digest(expected))
                self.assertEqual([s["episode"] for s in states], [7, 7])
                self.assertEqual(T.C.digest(before), T.C.digest(after))
                self.assertEqual(len(evidence), 2)


if __name__ == "__main__":
    unittest.main()
