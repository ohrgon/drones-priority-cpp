"""Local native fixtures and strict/relaxed analytical connectors; no server."""
from pathlib import Path
import json
import math
import sys
import unittest
import zipfile
import numpy as np

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(HERE))
import eval_refinement as E
sys.path.insert(0,str(HERE))
import run_mask_only as R


def diagnostic_raw(family, array, actions, start=(0,0), heading=1):
    rt=E.native_runtime(family)
    core=rt.factory(rt.cfg)
    core.reset(array,start=start,heading=heading,seed=42,map_name='diagnostic')
    for action in actions:core.step(action)
    assert core._done
    info=core.info(final=True)
    times=core.first_visit_time.copy()
    w=array[array>0].astype(float);fv=times[array>0];visited=np.isfinite(fv)
    z=core.max_steps*core.time_turn_sec;elapsed=core.elapsed_time_sec
    latency=float((np.dot(w[visited],fv[visited])+z*w[~visited].sum())/w.sum())
    success=bool(info['is_success'])
    row=dict(map_id='diagnostic_'+family,map_sha256=rt.utils.array_hash(array),initial_pair_id='diagnostic',
             source='diagnostic',split='diagnostic',pattern='diagnostic',tier='diagnostic',
             start_r=start[0],start_c=start[1],start_heading=heading,family=family,
             policy='diagnostic',stage='Raw',mask_mode='progress' if family=='strict' else 'relaxed',
             steps=len(actions),turns=info['turn_count'],is_success=int(success),
             active_cells=info['active_cells'],max_steps=info['max_steps'],coverage_pct=info['coverage_pct'],
             time_straight_sec=core.time_straight_sec,time_turn_sec=core.time_turn_sec,
             revisit_steps=info['revisit_steps'],zero_transit_steps=info['zero_transit_steps'],
             elapsed_prefix_sec=elapsed,T_sec=elapsed if success else None,Lw_sec=latency if success else None,
             Tdagger_sec=elapsed if success else z,Ltilde_sec=latency,
             Jdagger_sec=.5*((elapsed if success else z)+latency))
    return row,dict(actions=np.asarray(actions,dtype=np.uint8),first_visit_time_sec=times)


class OriginalRefinementTests(unittest.TestCase):
    def test_source_identity(self):
        E.verify_sources()
        import hashlib
        for name, expected in E.ORIGINAL_HASHES.items():
            self.assertEqual(hashlib.sha256((HERE/'refinement_original'/name).read_bytes()).hexdigest(),expected)

    def test_runtime_import_scope_preserved(self):
        E.native_runtime.cache_clear()
        before={k:sys.modules.get(k) for k in E.NATIVE_NAMES}
        E.native_runtime('strict');E.native_runtime('relaxed')
        self.assertEqual(before,{k:sys.modules.get(k) for k in E.NATIVE_NAMES})

    def test_strict_refinement_actually_changes_nonoptimal_connector(self):
        a=np.zeros((50,50),np.uint8);a[0,0]=1;a[3,3]=5
        actions=(1,2,1,2,2,1)
        row,trace=diagnostic_raw('strict',a,actions)
        refined,rt,audit,segments=E.refine_route(a,row,trace,'strict')
        self.assertTrue(audit['path_changed'])
        self.assertEqual(int(rt['actions'][-1]),1)
        self.assertEqual(refined['turns'],2)
        self.assertEqual(refined['steps'],6)
        saved=2*(row['time_turn_sec']-row['time_straight_sec'])
        self.assertAlmostEqual(refined['saved_T_sec'],saved)
        self.assertAlmostEqual(refined['saved_Lw_sec'],5*saved/6)
        self.assertEqual(segments[0]['proof'],'resource_constrained_Astar_exact')
        self.assertTrue(audit['order_preserved'] and audit['arrival_heading_preserved'])

    def test_relaxed_refinement_shortens_admissible_detour(self):
        a=np.zeros((50,50),np.uint8);a[0,0]=1;a[3,3]=5
        row,trace=diagnostic_raw('relaxed',a,(1,3,1,2,2,2,1,1))
        refined,rt,audit,segments=E.refine_route(a,row,trace,'relaxed')
        self.assertTrue(audit['path_changed'])
        self.assertEqual(int(rt['actions'][-1]),1)
        self.assertEqual(refined['turns'],2)
        self.assertEqual(refined['steps'],6)
        self.assertGreater(refined['saved_T_sec'],0)

    def test_both_failed_prefixes_remain_exact(self):
        a=np.zeros((50,50),np.uint8);a[0,0]=1;a[49,49]=5
        for family in ('strict','relaxed'):
            row,trace=diagnostic_raw(family,a,(1,)*10)
            refined,rt,audit,segments=E.refine_route(a,row,trace,family)
            self.assertEqual(audit['status'],'failed_episode_preserved_no_search')
            self.assertFalse(audit['path_changed']);self.assertEqual(segments,[])
            np.testing.assert_array_equal(rt['actions'],trace['actions'])
            np.testing.assert_array_equal(rt['first_visit_time_sec'],trace['first_visit_time_sec'])
            self.assertEqual(refined['is_success'],0)
            self.assertIsNone(refined['Lw_sec'])
            self.assertEqual(refined['Tdagger_sec'],refined['Z_sec'])
            self.assertAlmostEqual(refined['Ltilde_sec'],5*refined['Z_sec']/6)

    def test_two_original_fixtures_all_registered_rules(self):
        records=R.read_json(HERE/'tests/fixtures/records.json')
        report=[]
        for rec in records:
            rec['path']=str(HERE/'tests/fixtures'/rec['fixture_file'])
            a=R.validate_map(rec)
            for policy,seeds in R.PLAN:
                for seed in seeds:
                    raw,trace=R.native_rollout(a,rec,policy,seed)
                    refined,rt,audit,segments=E.refine_route(a,raw,trace,'strict')
                    self.assertEqual(refined['is_success'],raw['is_success'])
                    self.assertLessEqual(refined['T_sec'],raw['T_sec']+E.ATOL)
                    self.assertLessEqual(refined['Lw_sec'],raw['Lw_sec']+E.ATOL)
                    self.assertEqual(audit['first_visit_sequence_sha256'],audit['refined_first_visit_sequence_sha256'])
                    report.append(dict(map_id=rec['map_id'],policy=policy,rule_run_seed=seed,
                        raw_T=raw['T_sec'],raw_Lw=raw['Lw_sec'],refined_T=refined['T_sec'],refined_Lw=refined['Lw_sec'],
                        path_changed=audit['path_changed'],changed_segments=audit['changed_segments'],
                        expanded_states=audit['expanded_states']))
        self.assertEqual(len(report),24)
        self.assertTrue(any(r['path_changed'] for r in report))


if __name__=='__main__':unittest.main()
