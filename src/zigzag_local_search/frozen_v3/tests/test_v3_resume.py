"""R.run cache/wait integration with small native maps and mocked dataset lookup."""
from __future__ import annotations

from argparse import Namespace
from contextlib import ExitStack, contextmanager, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'vendor'))
import numpy as np
import cpu_wait as C
import run_validation as R


class ResumeIntegrationTests(unittest.TestCase):
    @contextmanager
    def environment(self, root):
        fixtures = {}
        records = []
        for index in range(2):
            a = np.zeros((50, 50), np.uint8)
            a[:2, :2] = [[1, 2 + index], [5, 1]]
            rec = dict(map_id=f'local_resume_fixture_{index}', sha256=R.B.array_hash(a),
                       source='synthetic', split='validation', pattern='uniform_random', tier='tier_5')
            ic = dict(start=[0, 0], heading=1, pair_id=f'fixture_pair_{index}')
            records.append(rec)
            fixtures[rec['map_id']] = (a, ic)
        args = Namespace(suite_root=str(root), phase='sweep-validation', seed_budget_sec=5.,
                         wait_cpu=True, cpu_poll_seconds=12.5)
        patches = [
            patch.object(R, 'package_identity', return_value={'fixture.py': 'sha'}),
            patch.object(R.importlib.metadata, 'version', return_value='2.2.6'),
            patch.object(R.B, 'locate_manifest', return_value=(root / 'manifest.csv', records)),
            patch.object(R.B, 'reference_rows', return_value={r['map_id']: {} for r in records}),
            patch.object(R.B, 'validate_map', side_effect=lambda rec, _: fixtures[rec['map_id']]),
            patch.object(R, 'make_upload'),
            patch.object(R.os, 'nice', return_value=0),
        ]
        with ExitStack() as stack:
            mocks = [stack.enter_context(p) for p in patches]
            yield args, records, fixtures, mocks[4]

    def complete_two_native_maps(self, args):
        def ready(root, observer, **kwargs):
            gate = {'state': 'ready', 'reason': 'Local test fixture slot.'}
            observer(gate, 0.)
            return gate
        with patch.object(R, 'wait_until_ready', side_effect=ready), redirect_stdout(io.StringIO()):
            R.run(args)

    @staticmethod
    def snapshot(folder):
        return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in folder.rglob('*') if p.is_file()}

    def test_all_complete_maps_validate_and_reuse_before_any_cpu_gate(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with self.environment(root) as (args, records, fixtures, validation):
                self.complete_two_native_maps(args)
                phase = root / R.OUT / args.phase
                before = self.snapshot(phase / 'maps')
                validation.reset_mock()
                with patch.object(R, 'wait_until_ready', side_effect=AssertionError('cache must not wait')) as gate, \
                     patch.object(R, 'evaluate_map', side_effect=AssertionError('cache must not regenerate')) as evaluation, \
                     redirect_stdout(io.StringIO()):
                    R.run(args)
                gate.assert_not_called()
                evaluation.assert_not_called()
                self.assertEqual(validation.call_count, 4)  # preflight + per-map identity/array validation
                self.assertEqual(before, self.snapshot(phase / 'maps'))
                status = R.B.read(phase / 'status.json')
                self.assertEqual(status['state'], 'completed')
                self.assertEqual(status['maps'], 2)
                self.assertEqual(status['rows'], 92)

    def test_first_incomplete_map_receives_wait_options_and_reuses_prior_cache(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with self.environment(root) as (args, records, fixtures, _):
                self.complete_two_native_maps(args)
                phase = root / R.OUT / args.phase
                first = R.map_folder(phase, records[0])
                second = R.map_folder(phase, records[1])
                before = self.snapshot(first)
                (second / 'complete.json').unlink()
                observed = []
                sleep = Mock()
                gates = iter([{'state': 'waiting', 'reason': 'B test fixture active.'},
                              {'state': 'ready', 'reason': 'B test fixture finished.'}])
                def wait(root_arg, observer, **kwargs):
                    self.assertEqual(self.snapshot(first), before)
                    self.assertEqual(root_arg, root)
                    self.assertEqual(kwargs, {'wait': True, 'poll_seconds': 12.5})
                    def capture(gate, elapsed):
                        observer(gate, elapsed)
                        if gate['state'] == 'waiting':
                            observed.append(R.B.read(phase / 'status.json'))
                    return C.wait_until_ready(root_arg, capture, inspector=lambda _: next(gates),
                                              sleeper=sleep, **kwargs)
                original = R.evaluate_map
                evaluated = []
                def record_evaluation(rec, *positional, **keywords):
                    evaluated.append(rec['map_id'])
                    return original(rec, *positional, **keywords)
                with patch.object(R, 'wait_until_ready', side_effect=wait) as gate, \
                     patch.object(R, 'evaluate_map', side_effect=record_evaluation), \
                     redirect_stdout(io.StringIO()):
                    R.run(args)
                gate.assert_called_once()
                sleep.assert_called_once_with(12.5)
                self.assertEqual(evaluated, [records[1]['map_id']])
                self.assertEqual(before, self.snapshot(first))
                self.assertEqual(len(observed), 1)
                self.assertEqual(observed[0]['state'], 'waiting_cpu')
                self.assertEqual(observed[0]['map_index'], 2)
                self.assertEqual(observed[0]['completed_maps'], 1)
                self.assertTrue(observed[0]['auto_wait_enabled'])
                self.assertEqual(R.B.read(phase / 'status.json')['state'], 'completed')

    def test_failed_gate_stops_once_after_cached_map_without_regeneration(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with self.environment(root) as (args, records, fixtures, _):
                self.complete_two_native_maps(args)
                phase = root / R.OUT / args.phase
                first = R.map_folder(phase, records[0])
                before = self.snapshot(first)
                (R.map_folder(phase, records[1]) / 'complete.json').unlink()
                inspector = Mock(return_value={'state': 'failed', 'reason': 'Diagnostic checkpoint mismatch.'})
                sleeper = Mock()
                def fail(root_arg, observer, **kwargs):
                    return C.wait_until_ready(root_arg, observer, inspector=inspector, sleeper=sleeper, **kwargs)
                with patch.object(R, 'wait_until_ready', side_effect=fail) as gate, \
                     patch.object(R, 'evaluate_map', side_effect=AssertionError('failed gate must not compute')) as evaluation, \
                     redirect_stdout(io.StringIO()):
                    with self.assertRaisesRegex(C.DependencyError, 'Diagnostic checkpoint mismatch'):
                        R.run(args)
                gate.assert_called_once()
                inspector.assert_called_once()
                sleeper.assert_not_called()
                evaluation.assert_not_called()
                self.assertEqual(before, self.snapshot(first))
                status = R.B.read(phase / 'status.json')
                self.assertEqual(status['state'], 'stopped')
                self.assertEqual(status['completed_maps'], 1)
                self.assertEqual(status['error_type'], 'DependencyError')

    def test_corrupt_completed_cache_is_rejected_before_cpu_gate(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with self.environment(root) as (args, records, fixtures, _):
                self.complete_two_native_maps(args)
                phase = root / R.OUT / args.phase
                first = R.map_folder(phase, records[0])
                trace = first / 'traces.npz'
                trace.write_bytes(trace.read_bytes() + b'injected-corruption')
                with patch.object(R, 'wait_until_ready', side_effect=AssertionError('cache check must precede gate')) as gate, \
                     patch.object(R, 'evaluate_map', side_effect=AssertionError('do not silently overwrite corruption')) as evaluation, \
                     redirect_stdout(io.StringIO()):
                    with self.assertRaisesRegex(RuntimeError, 'Cached map artifact changed: traces.npz'):
                        R.run(args)
                gate.assert_not_called()
                evaluation.assert_not_called()
                status = R.B.read(phase / 'status.json')
                self.assertEqual(status['state'], 'stopped')
                self.assertEqual(status['completed_maps'], 0)
                self.assertTrue(trace.read_bytes().endswith(b'injected-corruption'))


if __name__ == '__main__':
    unittest.main()
