import fcntl
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SPEC=importlib.util.spec_from_file_location('mask_cpu_gate',Path(__file__).resolve().parents[1]/'mask_cpu_gate.py')
G=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(G)


class CpuGateTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        self.baseline=self.root/G.BASELINE_OUT
        self.write(self.root/G.BETA_OUT/'status.json',{'state':'completed'})
        self.write(self.baseline/'auto_status.json',{'state':'completed','completed_phases':list(G.PHASE_COUNTS)})
        for phase,n in G.PHASE_COUNTS.items():
            self.write(self.baseline/phase/'status.json',{'state':'completed','maps':n})
        for name in ('.auto_queue.lock','.run.lock'):
            (self.baseline/name).write_text('preserved-lock-contents')

    def tearDown(self):
        self.temp.cleanup()

    def write(self,path,value):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(value))

    def inspect(self,**kwargs):
        return G.inspect_mask_cpu_work(self.root,
            dependency_inspector=kwargs.pop('dependency_inspector',lambda root:{'state':'ready'}),
            process_scanner=kwargs.pop('process_scanner',lambda root:[]),**kwargs)

    def test_completed_records_and_released_locks_ready_without_creating_b_locks(self):
        self.assertEqual(self.inspect()['state'],'ready')
        self.assertFalse((self.root/G.B_OUT).exists())
        self.assertEqual((self.baseline/'.run.lock').read_text(),'preserved-lock-contents')

    def test_baseline_queue_held_after_completed_status_still_waits(self):
        with (self.baseline/'.auto_queue.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            self.assertEqual(self.inspect()['state'],'waiting')
        self.assertEqual(self.inspect()['state'],'ready')

    def test_running_baseline_waits_and_stopped_baseline_fails(self):
        self.write(self.baseline/'auto_status.json',{'state':'running','phase':'sweep-test'})
        self.assertEqual(self.inspect()['state'],'waiting')
        self.write(self.baseline/'auto_status.json',{'state':'stopped','error':'map replay mismatch'})
        self.assertEqual(self.inspect()['state'],'failed')

    def test_completed_baseline_wrong_map_count_fails(self):
        self.write(self.baseline/'sweep-test/status.json',{'state':'completed','maps':690})
        self.assertEqual(self.inspect()['state'],'failed')

    def test_missing_lock_waits_without_creation(self):
        p=self.baseline/'.run.lock'
        p.unlink()
        self.assertEqual(self.inspect()['state'],'waiting')
        self.assertFalse(p.exists())

    def test_symlink_lock_is_not_followed(self):
        p=self.baseline/'.run.lock'
        p.unlink()
        target=self.root/'unrelated'
        target.write_text('untouched')
        p.symlink_to(target)
        self.assertEqual(self.inspect()['state'],'failed')
        self.assertEqual(target.read_text(),'untouched')

    def test_b_test_process_and_lock_each_wait(self):
        self.assertEqual(self.inspect(process_scanner=lambda root:[{'kind':'b_cpu','phase':'test','pid':123}])['state'],'waiting')
        p=self.root/G.B_OUT/'B1_seed8/.test.lock'
        p.parent.mkdir(parents=True)
        p.write_text('old B bytes')
        with p.open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            self.assertEqual(self.inspect()['state'],'waiting')
        self.assertEqual(p.read_text(),'old B bytes')

    def test_b_training_does_not_block_cpu_only_evaluator(self):
        self.assertEqual(self.inspect(process_scanner=lambda root:[{'kind':'b_training','phase':'train','pid':123}])['state'],'ready')

    def test_beta_failure_is_not_completed(self):
        self.write(self.root/G.BETA_OUT/'status.json',{'state':'failed','error':'prior beta error'})
        self.assertEqual(self.inspect()['state'],'failed')

    def test_controls_wait_and_failure_propagate(self):
        for state in ('waiting','failed'):
            self.assertEqual(self.inspect(dependency_inspector=lambda root:{'state':state,'reason':'controls gate'})['state'],state)

    def test_wait_is_bounded_and_stops_on_unknown_or_failed_states(self):
        seq=iter([{'state':'waiting'},{'state':'ready'}])
        observations=[]; sleeps=[]
        G.wait_until_ready(self.root,lambda gate,elapsed:observations.append(gate['state']),
                           poll_seconds=30,inspector=lambda root:next(seq),sleeper=sleeps.append)
        self.assertEqual(observations,['waiting','ready'])
        self.assertEqual(sleeps,[30])
        with self.assertRaises(ValueError):
            G.wait_until_ready(self.root,lambda *_:None,poll_seconds=61)
        with self.assertRaises(G.DependencyError):
            G.wait_until_ready(self.root,lambda *_:None,inspector=lambda root:{'state':'failed','reason':'retained error'},sleeper=sleeps.append)


if __name__=='__main__':
    unittest.main()
