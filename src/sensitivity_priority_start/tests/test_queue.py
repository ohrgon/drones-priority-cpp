import json
import os
import sys
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import fcntl
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from queue_io import TIMING, TIMING_CODE, timing_gate,store_route,load_route

class QueueTests(unittest.TestCase):
    def test_timing_gate_and_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            folder=root/TIMING;folder.mkdir()
            self.assertFalse(timing_gate(root)['ready'])
            (folder/'status.json').write_text('{"state":"waiting_cpu"}')
            self.assertFalse(timing_gate(root)['ready'])
            (folder/'status.json').write_text('{"state":"completed_with_failures"}')
            self.assertTrue(timing_gate(root)['ready'])
            with (folder/'.queue.lock').open('a+b') as f:
                fcntl.flock(f,fcntl.LOCK_EX)
                self.assertFalse(timing_gate(root)['ready'])
            code=root/TIMING_CODE;code.mkdir()
            stub=code/'timing_worker.py';stub.write_text('import time\ntime.sleep(15)\n')
            proc=subprocess.Popen([sys.executable,'-B',str(stub)],cwd=root)
            try:
                self.assertIn(proc.pid,timing_gate(root)['active_pids'])
                self.assertFalse(timing_gate(root)['ready'])
            finally:
                proc.terminate();proc.wait()
            self.assertTrue(timing_gate(root)['ready'])

    def test_corrupt_action_is_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'row.json'
            row=dict(run_id='x',candidate_id='BCD',condition='flat',map_id='m',actions=[0,1])
            store_route(p,row)
            self.assertEqual(load_route(p,'x','BCD','flat','m'),row)
            bad=json.loads(p.read_text())
            bad['row']['actions']=[1,1];p.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):load_route(p,'x','BCD','flat','m')

if __name__=='__main__': unittest.main()
