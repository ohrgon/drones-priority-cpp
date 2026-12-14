"""Status-callback regression and native one-map queue integration.

No server dataset or running experiment is used. Dataset discovery, dependency
observations, package identity and the local NumPy version check are fixtures;
R.run, its real observed callback, G.wait_until_ready, native replay, the search
engine, route cache and status writes remain real.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
import run_local_search as R
import launch_local_search as L
import numpy as np

TEST_HASHES = {'fixture': 'unchanged'}


class StatusMergeTests(unittest.TestCase):
    def test_duplicate_timestamp_and_phase_state_are_authoritatively_merged(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            p = out/'auto_status.json'
            R.B.write(p, dict(queue_pid=os.getpid(), launch_id='fixture', state='running'))
            with patch.object(R.B, 'now', return_value='current-observation'):
                R.update_auto(out, 'pilot', 'waiting_cpu', updated_at='copied-old-time',
                              phase_state='copied-old-phase-state', completed_maps=0,
                              cpu_reason='Waiting for selectors')
            value = R.B.read(p)
            self.assertEqual(value['updated_at'], 'current-observation')
            self.assertEqual(value['phase_state'], 'waiting_cpu')
            self.assertEqual(value['phase'], 'pilot')
            self.assertEqual(value['launch_id'], 'fixture')
            self.assertEqual(value['state'], 'running')
            self.assertEqual(value['completed_maps'], 0)

    def test_foreign_queue_and_absent_queue_are_untouched(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            R.update_auto(out, 'pilot', 'running', updated_at='old')
            self.assertFalse((out/'auto_status.json').exists())
            p = out/'auto_status.json'
            R.B.write(p, dict(queue_pid=os.getpid()+1000000, marker='foreign'))
            before = p.read_bytes()
            R.update_auto(out, 'pilot', 'running', updated_at='old')
            self.assertEqual(p.read_bytes(), before)


class LegacyGuardTests(unittest.TestCase):
    def test_missing_and_released_legacy_locks_do_not_change_old_bytes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            R.ensure_legacy_queue_idle(root)
            self.assertFalse((root/R.LEGACY_OUT).exists())
            old = root/R.LEGACY_OUT
            old.mkdir()
            paths = [old/name for name in ('.auto_queue.lock', '.run.lock', 'status.json')]
            for p in paths:
                p.write_bytes(b'preserve original bytes\n')
            before = {p: p.read_bytes() for p in paths}
            R.ensure_legacy_queue_idle(root)
            self.assertEqual(before, {p: p.read_bytes() for p in paths})

    def test_each_held_legacy_lock_blocks_run_before_new_output_or_discovery(self):
        for name in ('.auto_queue.lock', '.run.lock'):
            with self.subTest(lock=name), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                old = root/R.LEGACY_OUT
                old.mkdir()
                p = old/name
                p.write_bytes(b'old lock content stays unchanged')
                before = p.read_bytes()
                with p.open('rb') as held:
                    fcntl.flock(held.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    with patch.object(R, 'package_identity') as identity:
                        with self.assertRaisesRegex(RuntimeError, 'Previous JLS v2 lock'):
                            R.run(argparse.Namespace(suite_root=str(root), phase='check'))
                        identity.assert_not_called()
                    self.assertEqual(p.read_bytes(), before)
                    self.assertFalse((root/R.OUT).exists())
                R.ensure_legacy_queue_idle(root)

    def test_symlink_legacy_lock_is_rejected_without_following(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            old = root/R.LEGACY_OUT
            old.mkdir()
            target = root/'unrelated.txt'
            target.write_text('not a lock')
            (old/'.auto_queue.lock').symlink_to(target)
            with self.assertRaisesRegex(RuntimeError, 'Previous JLS v2 lock'):
                R.ensure_legacy_queue_idle(root)
            self.assertEqual(target.read_text(), 'not a lock')


class RealCallbackIntegrationTests(unittest.TestCase):
    def fixture(self, root):
        a = np.zeros((50, 50), np.uint8)
        a[:2, :2] = [[1, 5], [1, 1]]
        sha = R.B.array_hash(a)
        ic = R.B.initial_condition(a, sha)
        rec = dict(map_id='fixture_validation_2x2', sha256=sha, source='synthetic',
                   split='validation', pattern='fixture', tier='tier_1')
        source = root/'source'
        source.mkdir()
        # Actual frozen baseline generation produces its 18 native warm starts.
        R.V.evaluate_map(rec, a, ic, source, 'source-id', search=False)
        return a, ic, rec, source

    @contextmanager
    def environment(self, root, gates):
        a, ic, rec, source = self.fixture(root)
        real_write = R.B.write
        observations = []

        def recording_write(path, value):
            real_write(path, value)
            if Path(path).name == 'auto_status.json':
                observations.append(dict(value))

        with ExitStack() as stack:
            stack.enter_context(patch.object(R, 'package_identity', return_value=TEST_HASHES))
            stack.enter_context(patch.object(R.importlib.metadata, 'version', return_value='2.2.6'))
            stack.enter_context(patch.object(R.B, 'locate_manifest', return_value=(root/'unused.csv', [rec])))
            stack.enter_context(patch.object(R.B, 'reference_rows', return_value={}))
            stack.enter_context(patch.object(R.B, 'validate_map', return_value=(a, ic)))
            stack.enter_context(patch.object(R.B, 'select_pilot', return_value=[rec]))
            stack.enter_context(patch.object(R, 'source_plan', return_value=(source, 'source-id')))
            stack.enter_context(patch.object(R.V, 'lower_cpu_priority'))
            stack.enter_context(patch.object(R, 'safe_upload'))
            stack.enter_context(patch.object(L, 'upload_safely'))
            stack.enter_context(patch.object(R.B, 'write', side_effect=recording_write))
            stack.enter_context(patch.dict(R.PHASE_BUDGETS, {'pilot': (.01, .02), 'search-validation': (.01, .02)}))
            inspector = stack.enter_context(patch.object(R, 'cpu_inspector', side_effect=gates))
            # Keep the genuine polling loop and callback; only the wait is tiny.
            yield rec, observations, inspector

    def args(self, root, phase='pilot'):
        return argparse.Namespace(suite_root=str(root), phase=phase, cpu_poll_seconds=.001)

    def owned_status(self, root):
        out = root/R.OUT
        out.mkdir()
        R.B.write(out/'auto_status.json', dict(queue_pid=os.getpid(), launch_id='fixture', state='running'))
        return out

    def test_real_waiting_then_ready_callback_native_search_and_cache_restart(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out = self.owned_status(root)
            gates = [dict(state='waiting', reason='fixture selectors running'),
                     dict(state='ready', reason='fixture selectors finished')]
            with self.environment(root, gates) as (rec, observations, inspector):
                with patch.object(R, 'evaluate_map', wraps=R.evaluate_map) as evaluate:
                    R.run(self.args(root))
                    self.assertEqual(evaluate.call_count, 1)
                self.assertEqual(inspector.call_count, 2)
                self.assertTrue(any(v.get('phase_state') == 'waiting_cpu' for v in observations))
                self.assertTrue(any(v.get('phase_state') == 'running' for v in observations))
                self.assertTrue(any(v.get('phase_state') == 'map_completed' for v in observations))
                receipt = R.B.read(out/'pilot/status.json')
                self.assertEqual(receipt['state'], 'completed')
                self.assertEqual(receipt['maps'], 1)
                rows = R.B.read(R.V.map_folder(out/'pilot', rec)/'rows.json')
                self.assertEqual(len(rows), 6)
                self.assertTrue(all(row['is_success'] for row in rows))
                before = (R.V.map_folder(out/'pilot', rec)/'complete.json').read_bytes()
                with patch.object(R, 'evaluate_map') as evaluate:
                    R.run(self.args(root))
                    evaluate.assert_not_called()
                self.assertEqual(inspector.call_count, 2, 'Cache restart must not run a new wait/search')
                self.assertEqual((R.V.map_folder(out/'pilot', rec)/'complete.json').read_bytes(), before)

    def test_first_observation_ready_uses_same_real_callback(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out = self.owned_status(root)
            with self.environment(root, [dict(state='ready', reason='fixture ready')]) as (_, observations, inspector):
                R.run(self.args(root))
                self.assertEqual(inspector.call_count, 1)
                self.assertTrue(any(v.get('phase_state') == 'running' for v in observations))
                self.assertEqual(R.B.read(out/'pilot/status.json')['state'], 'completed')

    def test_dependency_failure_reports_stopped_and_releases_run_lock(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out = self.owned_status(root)
            with self.environment(root, [dict(state='failed', reason='fixture dependency failed')]):
                with patch.object(R, 'evaluate_map') as evaluate:
                    with self.assertRaisesRegex(R.G.DependencyError, 'fixture dependency failed'):
                        R.run(self.args(root))
                    evaluate.assert_not_called()
                stopped = R.B.read(out/'pilot/status.json')
                self.assertEqual(stopped['state'], 'stopped')
                self.assertEqual(stopped['completed_maps'], 0)
                self.assertEqual(stopped['error_type'], 'DependencyError')
                self.assertEqual(R.G.probe_existing_lock(out/'.run.lock')['state'], 'released')

    def test_real_supervisor_pilot_to_validation_keeps_real_phase_runner(self):
        # One native fixture per phase; no 180-map or 1220-map benchmark is run.
        phases = ('pilot', 'search-validation')
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out = root/R.OUT
            out.mkdir()
            fd = os.open(out/'.auto_queue.lock', os.O_CREAT | os.O_RDWR, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            plan = dict(launch_id='fixture', suite_root=str(root), version=R.VERSION,
                        phases=list(phases), console='fixture.log', seed_budget_sec=1.,
                        cpu_poll_seconds=.001, package_hashes=TEST_HASHES)
            R.B.write(out/'auto_launch_plan.json', plan)
            gates = [dict(state='waiting', reason='fixture waiting'),
                     dict(state='ready', reason='fixture ready'),
                     dict(state='ready', reason='fixture ready')]
            with self.environment(root, gates), patch.object(L, 'PHASES', phases):
                L.supervise(root, fd, 'fixture')
            status = R.B.read(out/'auto_status.json')
            self.assertEqual(status['state'], 'completed')
            self.assertEqual(status['completed_phases'], list(phases))
            self.assertEqual(R.B.read(out/'pilot/status.json')['state'], 'completed')
            self.assertEqual(R.B.read(out/'search-validation/status.json')['state'], 'completed')
            self.assertEqual(R.G.probe_existing_lock(out/'.auto_queue.lock')['state'], 'released')
            self.assertEqual(R.G.probe_existing_lock(out/'.run.lock')['state'], 'released')

    def test_real_supervisor_dependency_failure_records_stop_and_unlocks(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out = root/R.OUT
            out.mkdir()
            fd = os.open(out/'.auto_queue.lock', os.O_CREAT | os.O_RDWR, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            R.B.write(out/'auto_launch_plan.json', dict(launch_id='fixture', suite_root=str(root),
                       version=R.VERSION, phases=list(L.PHASES), console='fixture.log',
                       seed_budget_sec=1., cpu_poll_seconds=.001, package_hashes=TEST_HASHES))
            with self.environment(root, [dict(state='failed', reason='fixture failed')]):
                with self.assertRaisesRegex(R.G.DependencyError, 'fixture failed'):
                    L.supervise(root, fd, 'fixture')
            status = R.B.read(out/'auto_status.json')
            self.assertEqual(status['state'], 'stopped')
            self.assertEqual(status['error_type'], 'DependencyError')
            self.assertEqual(status['completed_phases'], [])
            self.assertEqual(R.G.probe_existing_lock(out/'.auto_queue.lock')['state'], 'released')
            self.assertEqual(R.G.probe_existing_lock(out/'.run.lock')['state'], 'released')


if __name__ == '__main__':
    unittest.main()
