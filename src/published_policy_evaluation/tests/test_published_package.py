from pathlib import Path
import ast,hashlib,io,json,pickle,sys,tempfile,unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import common as C
import cpu_gate as G
import published_runtime as R
import run_published as U

class Policy:
    model_sha256='fixture'
    def logits(self,obs):return np.array([0.,0.,0.,0.])

def rec(a):
    core=R.N.ExperimentCore(R.N.ExperimentEnvConfig(**R.N.PHYSICS));core.reset(a,start=(0,0),heading=1,seed=42)
    return dict(map_id='fixture/test',map_sha256=R.N.array_hash(a),source='synthetic',split='test',pattern='fixture',tier='tier_1',
        initial_pair_id='fixture',start_r=0,start_c=0,start_heading=1,active_cells=int(np.count_nonzero(a)),max_steps=core.max_steps,
        time_straight_sec=core.time_straight_sec,time_turn_sec=core.time_turn_sec)

class Tests(unittest.TestCase):
    def test_network_same_as_frozen_reference(self):
        result=R.selftest_policy(ROOT/'models/ppo_grid_model.zip');self.assertLess(result['maximum_logit_difference'],1e-9)
    def test_restricted_reader_blocks_arbitrary_global(self):
        class Bad:
            def __reduce__(self):return (eval,('1+1',))
        payload=pickle.dumps(Bad())
        with self.assertRaises(pickle.UnpicklingError):R.S._TorchUnpickler(io.BytesIO(payload),lambda k:b'').load()
        with self.assertRaises(pickle.UnpicklingError):R.S._NumpyUnpickler(io.BytesIO(payload)).load()
    def test_observation_shared_global_repeat_value(self):
        w=np.zeros((50,50),dtype=np.float32);w[0,0]=1;w[0,1]=5;w[w==0]=-1
        visited=np.zeros((50,50),bool);visited[0,:3]=True
        obs=R.state13(w,5.,(0,2),visited,3)
        self.assertEqual(obs.shape,(3,50,50));self.assertEqual(obs.dtype,np.float32)
        self.assertTrue(np.all(obs[1,0,:3]==np.float32(np.tanh(3/20))))
        self.assertEqual(float(obs[2,0,1]),1.);self.assertEqual(float(obs[2,0,2]),0.)
        self.assertFalse(R.state13(w,5.,(0,0),visited,0)[1].any())
    def test_noncompletion_retains_native_cap_and_refinement_prefix(self):
        a=np.zeros((50,50),np.uint8);a[0,0]=a[49,49]=1;r=rec(a)
        raw,trace=R.native_rollout(a,r,Policy());self.assertFalse(raw['is_success']);self.assertEqual(raw['steps'],10)
        self.assertIsNone(raw['T_sec']);self.assertIsNone(raw['Lw_sec']);self.assertEqual(raw['Tdagger_sec'],raw['Z_sec'])
        refined,rtrace,audit,segments=R.refine_rollout(a,raw,trace)
        np.testing.assert_array_equal(trace['actions'],rtrace['actions']);self.assertEqual(raw['Jdagger_sec'],refined['Jdagger_sec'])
        self.assertIsNone(refined['minimum_allowed_logit_gap']);self.assertEqual(refined['original13_repeat_count'],raw['original13_repeat_count'])
    def test_canonical_model_action_tie_and_success(self):
        a=np.zeros((50,50),np.uint8);a[:2,:2]=1;r=rec(a)
        row,trace=R.native_rollout(a,r,Policy());self.assertTrue(row['is_success'])
        # Initial right/down tie: original model down=1 precedes right=3.
        self.assertEqual(int(trace['actions'][0]),2);self.assertEqual(row['invalid_actions'],0)
    def test_s0_identity_survives_refinement(self):
        a=np.zeros((50,50),np.uint8);a[:3,:3]=1;r=rec(a)
        raw,trace=R.native_rollout(a,r,Policy(),condition='S0',train_seed=42)
        refined,_,_,_=R.refine_rollout(a,raw,trace)
        for row in (raw,refined):
            self.assertEqual(row['condition'],'S0');self.assertEqual(row['seed'],42)
            self.assertEqual(row['train_seed'],42);self.assertEqual(row['model_sha256'],'fixture')
    def test_committed_trace_tampering_is_detected(self):
        a=np.zeros((50,50),np.uint8);a[:2,:2]=1;r=rec(a);row,trace=R.native_rollout(a,r,Policy())
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);R.N.store_route(out,r,'P0',0,'plan',row,trace)
            self.assertIsNotNone(R.N.cached_route(out,r,'P0',0,'plan'))
            path=R.N.route_cache(out,r,'P0',0,'plan')[2];path.write_bytes(path.read_bytes()+b'x')
            with self.assertRaises(RuntimeError):R.N.cached_route(out,r,'P0',0,'plan')
    def test_b_evaluation_failed_status_without_worker_does_not_block(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            C.write(root/'exp_SELECTORS_CPU_v2/status.json',{'state':'completed'})
            for state in ('training_running_evaluation_paused','completed_with_recorded_failures','training_blocked','failed'):
                C.write(root/'exp_B124_MATCHED_40M_seed8_77_gpu23_v1/status.json',{'state':state,'active':[]})
                with patch.object(G,'inspect_mask_cpu_work',return_value={'state':'ready'}):self.assertEqual(G.prior_gate(root)['state'],'ready')
    def test_b_cpu_worker_blocks_even_when_status_completed(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);C.write(root/'exp_SELECTORS_CPU_v2/status.json',{'state':'completed'})
            C.write(root/'exp_B124_MATCHED_40M_seed8_77_gpu23_v1/status.json',{'state':'completed','active':[{'phase':'test','pid':999}]})
            with patch.object(G,'inspect_mask_cpu_work',return_value={'state':'ready'}):self.assertEqual(G.prior_gate(root)['state'],'waiting')
    def test_new900_cannot_read_arrays_before_primary_receipt(self):
        with tempfile.TemporaryDirectory() as d,patch.object(np,'load',side_effect=AssertionError('Array must not be read')):
            self.assertEqual(G.new900_gate(d)['state'],'waiting')
            with self.assertRaisesRegex(RuntimeError,'primary not complete'):U.new_records(d)
    def test_new900_receipt_requires900(self):
        with tempfile.TemporaryDirectory() as d:
            C.write(Path(d)/C.NEW_OUT/'PRIMARY_COMPLETE.json',{'state':'completed','maps':899})
            self.assertEqual(G.new900_gate(d)['state'],'waiting')
    def test_shared_map_lock_and_existing_busy_lock(self):
        import fcntl
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'lock';fd=C.lock_open(p)
            try:
                fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
                self.assertEqual(G.probe_existing_lock(p)['state'],'held')
                fcntl.flock(fd,fcntl.LOCK_UN)
                self.assertEqual(G.probe_existing_lock(p)['state'],'released')
                with G.cpu_turn(d,lambda g:None,inspector=lambda root:{'state':'ready'}):
                    self.assertEqual(G.probe_existing_lock(Path(d)/'exp_DEC01_CPU_COORDINATION_v1/.cpu.lock')['state'],'held')
            finally:__import__('os').close(fd)
    def test_python310_syntax_and_frozen_policy_math(self):
        for f in ROOT.rglob('*.py'):ast.parse(f.read_text(),filename=str(f),feature_version=(3,10))
        src=(ROOT/'original13/kjrs13_zero_shot.py').read_text();tree=ast.parse(src)
        for node in tree.body:
            if isinstance(node,ast.ClassDef) and node.name=='Fast' or isinstance(node,ast.FunctionDef) and node.name=='state13':
                self.assertIn(ast.get_source_segment(src,node),(ROOT/'policy_math.py').read_text())

if __name__=='__main__':unittest.main(verbosity=2)
