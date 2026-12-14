"""Independent original B124 artificial replay fixtures; no neural model/maps.

No Validation180/New900 experiment is executed here. Original recorded actions
replace only the network decision; real native stepping and refinement run.
"""
from __future__ import annotations
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE));sys.dont_write_bytecode=True
import common
import numpy as np
import ch5_common as C
import native_bridge as N
import b124_evaluation as E
import evaluate_worker as W
import run_abc_evaluation as Q
from b124_core_guard import install_budget_guard,NATIVE_SHA256
from cpu_coordination import prior_gate
from data_inputs import frozen_records
V=E.V
FIX=BASE/'tests/fixtures/evaluation'


def arrays(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}


def fixture(B,kind):
    expected=common.read(FIX/f'B{B}_{kind}.json');saved=arrays(FIX/f'B{B}_{kind}_raw.npz')
    snap=BASE/'tests/fixtures/runtime/relaxed'
    native=dict(key=f'B{B}_seed8',label=f'B{B} fixture',B=B,seed=8,beta=.5,kind='ppo',family='relaxed',nominal_m=40,
        spec={'environment':expected['environment']},settings={'torch_threads':1},native_version=V.RELAXED_CORE_VERSION,
        snapshot=str(snap),sources={n:{'sha256':V.sha(snap/n)} for n in C.NATIVE_FILES},
        checkpoint={'path':'fixture/no_policy_weights.zip','sha256':str(B)*64,'num_timesteps':E.FINAL_STEPS})
    rt=C.load_native(native);rt.guard=install_budget_guard(rt.core,B,NATIVE_SHA256)
    rec=dict(expected['record']);ic=expected['initial_condition']
    rec.update(start_r=ic['start'][0],start_c=ic['start'][1],start_heading=ic['heading'],initial_pair_id=ic['pair_id'])
    seq=iter(saved['actions'].tolist())
    def policy_action(model,observation,mask):
        a=int(next(seq))
        if not mask[a]:raise AssertionError('Original fixture action became masked.')
        return a,np.eye(4)[a]
    with mock.patch.object(V,'policy_action',side_effect=policy_action):
        result=N.evaluate_memory((rt,native,None),rec,saved['priority_map'])
    return rec,result,expected,native


class NativeTests(unittest.TestCase):
    def test_byte_original_native_refinement_and_guard(self):
        expected={'ch5_common.py':'fb9559c905210f83693bfd0190394d79c5c549482ef8ca59c2e78d69ebfd327e',
            'ch5_vendor/test8_original.py':'9df5d48ab150c77df8b05074374bcfbe9dee49def83648235b94d41cd9576ab6',
            'ch5_vendor/segment_graph_original.py':'17fae45921bf966613a7053dd8e8fcf0a8a6bc28f12359e46f1d0fdb2d6b601e'}
        for name,h in expected.items():self.assertEqual(V.sha(BASE/name),h)
        origin=common.read(FIX/'ORIGIN.json')
        self.assertTrue(origin['fixture_only_not_paper_result'])
        self.assertEqual(V.sha(BASE/'b124_core_guard.py'),origin['source_files']['b124_core_guard.py'])

    def test_original_replay_B124_completed_and_failed(self):
        before={str(p):V.sha(p) for p in (BASE/'tests/fixtures/runtime/relaxed').glob('*.py')}
        for B in (1,2,4):
            for outcome in ('complete','failure'):
                with self.subTest(B=B,outcome=outcome):
                    rec,result,expected,_=fixture(B,outcome)
                    for stage in ('raw','refined'):
                        row=result[stage];old=expected[stage]
                        for name in (V.T,V.LW,'steps','max_steps','turn_count','revisit_steps','coverage_pct','covered_priority_ratio'):
                            a,b=V.num(row.get(name)),V.num(old.get(name))
                            if a is None or b is None:self.assertEqual(a,b)
                            else:self.assertAlmostEqual(a,b,places=8)
                        self.assertEqual(row['effective_B'],B)
                        prior=arrays(FIX/f'B{B}_{outcome}_{stage}.npz')
                        np.testing.assert_array_equal(result[stage+'_trace']['actions'],prior['actions'])
                        np.testing.assert_allclose(result[stage+'_trace']['first_visit_time_sec'],prior['first_visit_time_sec'],atol=common.ATOL,equal_nan=True)
                    self.assertTrue(result['audit']['order_preserved'])
                    self.assertTrue(result['audit']['arrival_heading_preserved'])
                    self.assertTrue(result['audit']['native_raw_replay'])
                    self.assertLessEqual(result['refined'][E.FIXED_T],result['raw'][E.FIXED_T]+common.ATOL)
                    self.assertLessEqual(result['refined'][E.FIXED_LW],result['raw'][E.FIXED_LW]+common.ATOL)
                    if outcome=='failure':
                        self.assertIsNone(result['raw'][V.LW])
                        self.assertEqual(result['raw'][E.FIXED_T],result['raw']['fixed_cap_tau_sec'])
        self.assertEqual(before,{str(p):V.sha(p) for p in (BASE/'tests/fixtures/runtime/relaxed').glob('*.py')})

    def test_motion_sufficient_statistics_reconstruct_real_native_times(self):
        for kind in ('complete','failure'):
            _,result,_,_=fixture(2,kind)
            for stage in ('raw','refined'):
                row=result[stage];ts=row['time_straight_sec'];tt=row['time_turn_sec']
                self.assertAlmostEqual(row['straight_moves']*ts+row['turn_moves']*tt,row[V.T],places=8)
                A=row['weighted_first_visit_straight_moves_visited'];B=row['weighted_first_visit_turn_moves_visited'];u=row['unvisited_priority_fraction']
                self.assertAlmostEqual(A*ts+B*tt+u*row['max_steps']*tt,row[E.FIXED_LW],places=8)
                # At r=1, weighted first-visit time equals distance/(16/ts).
                if kind=='complete':self.assertAlmostEqual(row['distance_weighted_first_visit_latency_m'],16*(A+B),places=8)

    def test_reference_gate_all_stages_rejects_drift_and_identity(self):
        rec,result,expected,_=fixture(1,'complete')
        reference={'Raw':deepcopy(expected['raw']),'Refined':deepcopy(expected['refined'])}
        N.compare_reference(result,reference,rec)
        for stage in ('Raw','Refined'):
            for field,delta in ((V.T,1e-3),(V.LW,1e-3),('checkpoint_sha256','bad')):
                altered=deepcopy(reference)
                altered[stage][field]=(altered[stage][field]+delta) if isinstance(delta,float) else delta
                with self.subTest(stage=stage,field=field),self.assertRaises(RuntimeError):N.compare_reference(result,altered,rec)

    def test_committed_map_cache_and_changed_file(self):
        rec,result,_,_=fixture(4,'complete')
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td)/'map';W.commit(folder,'identity',rec,result)
            cached=W.cache(folder,'identity')
            self.assertEqual(cached['raw'][E.FIXED_T],result['raw'][E.FIXED_T])
            with self.assertRaises(RuntimeError):W.cache(folder,'different-map-identity')
            (folder/'refined_trace.npz').write_bytes(b'changed')
            with self.assertRaises(RuntimeError):W.cache(folder,'identity')


class GateTests(unittest.TestCase):
    def test_first_rollout_manifest_must_match_frozen_preflight(self):
        rows=[dict(map_id='original_fixture',sha256='a'*64,initial_pair_id='pair',split='validation')]
        parameters={'membership':{'validation':rows}}
        plan={'parameters':parameters,'identity':common.digest(parameters)}
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'validation180_manifest.csv';common.csv_write(p,rows)
            self.assertEqual(frozen_records(td,plan,'validation'),rows)
            changed=deepcopy(rows);changed[0]['initial_pair_id']='another_start';common.csv_write(p,changed)
            with self.assertRaises(RuntimeError):frozen_records(td,plan,'validation')
            plan['parameters']['membership']['validation']=changed
            with self.assertRaises(RuntimeError):frozen_records(td,plan,'validation')

    def test_policy_wait_and_failure_are_isolated(self):
        def resolve(root,key):
            if key=='B1_seed8':raise N.PolicyPending('own Test receipt pending')
            if key=='B1_seed42':raise RuntimeError('checkpoint changed')
            return {'native':{'checkpoint':{'sha256':'a'*64}}}
        with tempfile.TemporaryDirectory() as td, mock.patch.object(Q,'completed',return_value=False),mock.patch.object(N,'resolve_policy',side_effect=resolve):
            out=Path(td);states,_=Q.inspect_policies(out,out,{'identity':'fixed'},bind=True)
            self.assertEqual(states['B1_seed8']['state'],'waiting_reference')
            self.assertEqual(states['B1_seed42']['state'],'held')
            self.assertTrue(all(states[k]['state']=='ready' for k in common.POLICIES if k not in ('B1_seed8','B1_seed42')))
            self.assertEqual([p.name for p in (out/'held').iterdir()],['B1_seed42.json'])

    def test_readonly_gate_check_does_not_commit_hold(self):
        with tempfile.TemporaryDirectory() as td, mock.patch.object(Q,'completed',return_value=False),mock.patch.object(N,'resolve_policy',side_effect=RuntimeError('source differs')):
            states,_=Q.inspect_policies(td,td,{'identity':'fixed'},bind=False)
            self.assertTrue(all(s['state']=='held' for s in states.values()))
            self.assertFalse((Path(td)/'held').exists())

    def test_cpu_gate_allows_B_training_but_yields_B_evaluation(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);common.write(root/'exp_SELECTORS_CPU_v2/status.json',{'state':'completed'})
            bp=root/common.B_OUT/'status.json'
            common.write(bp,{'state':'waiting_or_running','active':[{'phase':'train','physical_gpu':2}]})
            inspector=lambda root:{'state':'ready'}
            self.assertEqual(prior_gate(root,cpu_inspector=inspector)['state'],'ready')
            common.write(bp,{'state':'waiting_or_running','active':[{'phase':'test','physical_gpu':2}]})
            self.assertEqual(prior_gate(root,cpu_inspector=inspector)['state'],'waiting')
            common.write(bp,{'state':'failed','active':[]})
            self.assertEqual(prior_gate(root,cpu_inspector=inspector)['state'],'waiting')

    def test_reference_maps_fixed_by_metadata_and_torch_not_imported(self):
        ids=N._reference_ids();self.assertEqual(len(ids),len(set(ids)));self.assertEqual(len(ids),4)
        self.assertNotIn('torch',sys.modules)

    def test_status_timestamp_merge_has_no_duplicate_keyword(self):
        with tempfile.TemporaryDirectory() as td:
            common.status(td,state='waiting_cpu',updated_at='old')
            s=common.read(Path(td)/'status.json');self.assertNotEqual(s['updated_at'],'old')
            self.assertEqual(s['state'],'waiting_cpu')

if __name__=='__main__':unittest.main(verbosity=2)
