"""Manufactured physical routes and reference receipts only; no registered study maps."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from evaluate_native import NativeEvaluator, catalog, native_identity, replay, file_sha, T_STRAIGHT, T_TURN
from map_conditions import array_hash

try:
    import numpy as np
except ImportError:
    np=None

@unittest.skipUnless(np is not None,'Native simulation requires NumPy')
class NativeTests(unittest.TestCase):
    def setUp(self):
        self.a=np.zeros((50,50),np.uint8)
        self.a[10,10]=1
        self.a[10,11]=5
        self.r=dict(map_id='fixture',condition='original',split='test',source='synthetic',pattern='fixture',
                    tier='tier_1',priority_sha256=array_hash(self.a.tobytes()),start_r=10,
                    start_c=10,start_heading=1,active_cells=2,max_steps=10,original_initial_pair_id='abc')
        self.r['map_sha256']=self.r['priority_sha256']

    def test_registry_and_explicit_start(self):
        self.assertEqual((len(catalog()),len({c['candidate_id'] for c in catalog()})),(35,35))
        changed=dict(self.r,condition='opposite',start_c=11,start_heading=3)
        rec,ic=native_identity(self.a,changed)
        self.assertEqual((ic['start'],ic['heading']),([10,11],3))
        self.assertNotEqual(ic['pair_id'],self.r['original_initial_pair_id'])

    def test_failed_prefix(self):
        # Distant target is outside the ten-step horizon; visiting it is impossible here.
        self.a[10,11]=0
        self.a[10,45]=5
        native=dict(is_success=0,steps=10,turn_count=0,invalid_action_count=0,mission_time_sec=10*T_STRAIGHT)
        got=replay(self.a,dict(start=[10,10],heading=1),[1]*10,10,native)
        self.assertIsNone(got['T'])
        self.assertIsNone(got['Lw'])
        self.assertEqual(got['moves'],10)
        self.assertAlmostEqual(got['T_dagger'],10*T_TURN)
        self.assertAlmostEqual(got['L_tilde'],5/6*10*T_TURN)
        with self.assertRaisesRegex(ValueError,'incomplete before H'):
            replay(self.a,dict(start=[10,10],heading=1),[1]*9,10,native)

    def test_prior_cache_and_gate(self):
        r=self.r
        ref=dict(map_id=r['map_id'],map_sha256=r['map_sha256'],initial_pair_id='abc',
                 method='BCD',is_success=1,steps=1,turn_count=0,invalid_action_count=0,
                 mission_time_sec=T_STRAIGHT,priority_weighted_first_visit_latency_sec=T_STRAIGHT*5/6)
        rows=[dict(ref,stage=s) for s in ('raw','refined')]
        got=replay(self.a,dict(start=[10,10],heading=1),[1],10,ref)
        measured=dict(r,candidate_id='BCD',initial_pair_id='abc',raw=dict(got),**got)
        with tempfile.TemporaryDirectory() as tmp:
            e=NativeEvaluator.__new__(NativeEvaluator)
            e.root=Path(tmp);e.name=e.family='BCD'
            folder=e.root/'exp_BASELINE_SWEEPS_STRUCTURED_v3/sweep-test/maps'/hashlib.sha256(b'fixture').hexdigest()[:24]
            folder.mkdir(parents=True)
            path=folder/'rows.json'
            path.write_text(json.dumps(rows))
            ident={key:ref[key] for key in ('map_id','map_sha256','initial_pair_id')}
            (folder/'complete.json').write_text(json.dumps(dict(identity=ident,files={'rows.json':file_sha(path)})))
            self.assertEqual(e.check_original(measured,r)['stages_verified'],['Raw','Refined'])
            with self.assertRaisesRegex(ValueError,'latency mismatch'):
                e.check_original(dict(measured,Lw=1.),r)
            path.write_text('[]')
            with self.assertRaisesRegex(ValueError,'hash differs'):
                e.check_original(measured,r)

if __name__=='__main__':
    unittest.main()
