from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'vendor'))

import cpu_wait as C
import queue_guard_reference as G


class CpuWaitTests(unittest.TestCase):
    def test_waiting_rechecks_then_continues_without_restarting_work(self):
        gates = [
            {'state': 'waiting', 'reason': 'Controls receipts pending.'},
            {'state': 'waiting', 'reason': 'B evaluator running.'},
            {'state': 'ready', 'reason': 'Released.'},
        ]
        inspector = Mock(side_effect=gates)
        observations = []
        sleeper = Mock()
        result = C.wait_until_ready('/suite', lambda g, t: observations.append((g, t)),
                                    wait=True, poll_seconds=30, inspector=inspector, sleeper=sleeper)
        self.assertIs(result, gates[-1])
        self.assertEqual(inspector.call_count, 3)
        self.assertEqual(sleeper.call_count, 2)
        self.assertEqual([x.args for x in sleeper.call_args_list], [(30,), (30,)])
        self.assertEqual([g for g, _ in observations], gates)
        self.assertTrue(all(t >= 0 for _, t in observations))
        self.assertTrue(all(c.args == (Path('/suite'),) for c in inspector.call_args_list))

    def test_failed_or_unknown_gate_never_retries(self):
        for gate in ({'state': 'failed', 'reason': 'Checkpoint hash differs.'},
                     {'state': 'surprise'}, {'reason': 'missing state'}, None):
            with self.subTest(gate=gate):
                inspector = Mock(return_value=gate)
                sleeper = Mock()
                with self.assertRaises(C.DependencyError):
                    C.wait_until_ready('/suite', lambda *_: None, wait=True,
                                       inspector=inspector, sleeper=sleeper)
                inspector.assert_called_once()
                sleeper.assert_not_called()

    def test_unexpected_inspector_error_is_not_retried(self):
        inspector = Mock(side_effect=OSError('permission denied in dependency inspection'))
        sleeper = Mock()
        with self.assertRaisesRegex(OSError, 'permission denied'):
            C.wait_until_ready('/suite', lambda *_: None, wait=True,
                               inspector=inspector, sleeper=sleeper)
        inspector.assert_called_once()
        sleeper.assert_not_called()

    def test_manual_busy_run_stops_without_sleep(self):
        sleeper = Mock()
        gate = {'state': 'waiting', 'reason': 'CPU worker active.'}
        observer = Mock()
        with self.assertRaisesRegex(C.CpuBusy, 'CPU worker active'):
            C.wait_until_ready('/suite', observer, wait=False,
                               inspector=lambda _: gate, sleeper=sleeper)
        observer.assert_called_once()
        sleeper.assert_not_called()

    def test_poll_interval_rejects_nonpositive_nonfinite_and_over_sixty(self):
        for interval in (0, -1, 60.01, float('inf'), float('-inf'), float('nan')):
            with self.subTest(interval=interval):
                inspector = Mock()
                with self.assertRaises(ValueError):
                    C.wait_until_ready('/suite', lambda *_: None, poll_seconds=interval,
                                       inspector=inspector, sleeper=Mock())
                inspector.assert_not_called()
        gate = {'state': 'ready'}
        self.assertIs(C.wait_until_ready('/suite', lambda *_: None, poll_seconds=60,
                                        inspector=lambda _: gate, sleeper=Mock()), gate)

    def test_b_test_worker_blocks_but_training_and_supervisor_do_not(self):
        training = {'pid': 11, 'args': ['python', 'run_b124_gpu23.py', '--worker', 'train']}
        supervisor = {'pid': 12, 'args': ['python', 'run_b124_gpu23.py', '--supervise']}
        evaluator = {'pid': 13, 'args': ['python', 'run_b124_gpu23.py', '--worker', 'test']}
        ready = {'state': 'ready', 'reason': 'Controls and beta released.'}
        with patch.object(G, 'inspect_cpu_dependencies', return_value=ready), \
             patch.object(G, 'process_records', return_value=[training, supervisor, evaluator]) as processes:
            blocked = C.inspect_cpu_work('/suite')
        self.assertEqual(blocked['state'], 'waiting')
        self.assertEqual(blocked['active_b_cpu_workers'], [evaluator])
        self.assertFalse(blocked['exclusive_cpu_reservation'])
        processes.assert_called_once_with('run_b124_gpu23.py', Path('/suite') / G.DEFAULT_OUT)
        self.assertEqual(ready['state'], 'ready')
        self.assertNotIn('active_b_cpu_workers', ready)
        with patch.object(G, 'inspect_cpu_dependencies', return_value=ready), \
             patch.object(G, 'process_records', return_value=[training, supervisor]):
            released = C.inspect_cpu_work('/suite')
        self.assertEqual(released['state'], 'ready')
        self.assertEqual(released['active_b_cpu_workers'], [])

    def test_dependency_wait_or_failure_preserved_without_extra_process_query(self):
        for state in ('waiting', 'failed'):
            gate = {'state': state, 'reason': 'Existing dependency needs attention.',
                    'checks': [{'state': state, 'pending': ['none_seed77:evaluation']}]}
            with self.subTest(state=state), \
                 patch.object(G, 'inspect_cpu_dependencies', return_value=gate), \
                 patch.object(G, 'process_records') as processes:
                result = C.inspect_cpu_work('/suite')
                self.assertEqual(result['state'], state)
                self.assertEqual(result['checks'], gate['checks'])
                self.assertFalse(result['exclusive_cpu_reservation'])
                processes.assert_not_called()

    def test_unknown_dependency_response_is_an_error(self):
        for gate in ({'state': 'unknown'}, {}, None, []):
            with self.subTest(gate=gate), \
                 patch.object(G, 'inspect_cpu_dependencies', return_value=gate), \
                 patch.object(G, 'process_records') as processes:
                with self.assertRaises(C.DependencyError):
                    C.inspect_cpu_work('/suite')
                processes.assert_not_called()

    def test_real_beta_failed_but_released_warning_is_preserved(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            beta = root / G.BETA_OUT
            beta.mkdir()
            (beta / '.run.lock').write_bytes(b'')
            (beta / 'status.json').write_text(json.dumps({'state': 'failed', 'error': 'diagnostic failure'}))
            before = {p.name: p.read_bytes() for p in beta.iterdir()}
            with patch.object(G, 'inspect_controls_dependency', return_value={'state': 'ready'}), \
                 patch.object(G, 'process_records', return_value=[]):
                gate = C.inspect_cpu_work(root)
            self.assertEqual(gate['state'], 'ready')
            warnings = [x for x in gate['checks'] if x.get('warning') == 'beta_evaluation_failed']
            self.assertEqual(len(warnings), 1)
            self.assertEqual(warnings[0]['error'], 'diagnostic failure')
            observations = []
            returned = C.wait_until_ready(root, lambda g, _: observations.append(g),
                                         wait=True, inspector=lambda _: gate, sleeper=Mock())
            self.assertIs(returned, gate)
            self.assertIs(observations[0], gate)
            self.assertEqual(before, {p.name: p.read_bytes() for p in beta.iterdir()})

    def test_native_process_scan_observes_own_fixture_without_signalling(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            marker = root / 'unchanged.txt'
            marker.write_bytes(b'original marker')
            child = subprocess.Popen([
                sys.executable, '-u', '-c',
                'import time; print("ready", flush=True); time.sleep(1.0)',
                'run_b124_gpu23.py', '--worker', 'test', str(root / G.DEFAULT_OUT),
            ], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                self.assertEqual(child.stdout.readline().strip(), 'ready')
                with patch.object(G, 'inspect_cpu_dependencies', return_value={'state': 'ready'}):
                    observed = C.inspect_cpu_work(root)
                self.assertEqual(observed['state'], 'waiting')
                self.assertIn(child.pid, [p['pid'] for p in observed['active_b_cpu_workers']])
                self.assertIsNone(child.poll())
                self.assertEqual(marker.read_bytes(), b'original marker')
                self.assertEqual(set(p.name for p in root.iterdir()), {'unchanged.txt'})
                self.assertEqual(child.wait(timeout=5), 0)
            finally:
                if child.poll() is None:
                    child.terminate()
                    child.wait(timeout=5)
                child.stdout.close()
                child.stderr.close()


if __name__ == '__main__':
    unittest.main()
