import unittest
import numpy as np
from selection_abc import *

class CoreTests(unittest.TestCase):
    def test_infeasible_lower_score_never_selected(self):
        x=select([Candidate('BCD',100,60,True),Candidate('WLG',1,1,False)])
        self.assertEqual(x.selected.name,'BCD')
    def test_absolute_tolerance_not_rounding_bin(self):
        # Both J and T tie within 1e-6 despite straddling a rounding bin.
        # L differs by >1e-6: WLG must win, even though BCD is first.
        a=Candidate('BCD',10.00000049,8.0000018,True)
        b=Candidate('WLG',10.00000101,8.,True)
        self.assertEqual(select([a,b],.5).selected.name,'WLG')
    def test_no_feasible_abstains_keeps_real_diagnostic(self):
        x=select([Candidate('BCD',50,30,False),Candidate('WLG',50,20,False)])
        self.assertIsNone(x.selected);self.assertFalse(x.success)
        self.assertEqual(x.diagnostic.name,'WLG');self.assertEqual(x.diagnostic.L,20)
    def test_A_is_single_global_not_per_seed(self):
        panel={'m1':{'BCD':Candidate('BCD',20,20,True),'Strict_seed8':Candidate('Strict_seed8',4,4,True),'Strict_seed42':Candidate('Strict_seed42',50,50,True)},
               'm2':{'BCD':Candidate('BCD',20,20,True),'Strict_seed8':Candidate('Strict_seed8',6,6,True),'Strict_seed42':Candidate('Strict_seed42',50,50,True)}}
        a,_,_=fixed_selection(panel,['BCD','Strict_seed8','Strict_seed42'],.5)
        self.assertEqual(a,'Strict_seed8')
    def test_A_completion_precedes_score(self):
        panel={'m1':{'BCD':Candidate('BCD',20,20,True),'WLG':Candidate('WLG',1,1,True)},
               'm2':{'BCD':Candidate('BCD',20,20,True),'WLG':Candidate('WLG',1,1,False)}}
        self.assertEqual(fixed_selection(panel,['BCD','WLG'],.5)[0],'BCD')
    def test_missing_validation_not_silently_removed(self):
        with self.assertRaises(ValueError):fixed_selection({'m':{'BCD':Candidate('BCD',1,1,True)}},['BCD','WLG'],.5)
    def test_nested_candidate_score_bound(self):
        rng=np.random.default_rng(14)
        for _ in range(40):
            a=Candidate('BCD',float(rng.uniform(10,20)),float(rng.uniform(1,9)),True)
            b=Candidate('WLG',float(rng.uniform(10,20)),float(rng.uniform(1,9)),True)
            c=Candidate('Strict_seed8',float(rng.uniform(10,20)),float(rng.uniform(1,9)),True)
            for lam in LAMBDAS:
                self.assertLessEqual(select([a,b,c],lam).selected.J(lam),select([a,b],lam).selected.J(lam)+TOL)
    def test_C23_requires_all_nine_receipts_not_performance(self):
        rr={job:dict(state='completed',identity_gate='passed',validation_complete=180,new900_complete=900,checkpoint_sha256='a'*64) for job in EXTRAS}
        self.assertEqual(choose_primary({'policies':rr})[0],'C23')
        rr['B2_seed42']['state']='held'
        self.assertEqual(choose_primary({'policies':rr})[0],'C6')
    def test_map_bootstrap_not_seed_pseudoreplication(self):
        a={'deterministic':[Choice(Candidate('BCD',10,10,True)),Choice(Candidate('BCD',20,20,True))]}
        c={str(s):[Choice(Candidate(f'Strict_seed{s}',8,8,True)),Choice(Candidate(f'Strict_seed{s}',16,16,True))] for s in SEEDS}
        stats,_=paired(c,a,.5,['x','x'],n_boot=100)
        row=next(r for r in stats if r['metric']=='J' and r['scope']=='all_maps')
        self.assertEqual(row['n_maps'],2);self.assertEqual(row['n_seed_replicates'],3)
        self.assertAlmostEqual(row['mean_difference'],-3)
    def test_exact_affine_switch(self):
        env=lambda_segments([Candidate('BCD',10,10,True),Candidate('WLG',15,5,True)])
        self.assertEqual(env['switch_count'],1)
        self.assertIn(.5,env['equality_breakpoints'])
        self.assertAlmostEqual(env['segments'][1]['lambda_start'],.5,places=6)
    def test_identical_points_not_counted_as_switch(self):
        self.assertEqual(lambda_segments([Candidate('BCD',10,5,True),Candidate('WLG',10,5,True)])['switch_count'],0)
    def test_motion_rescore_keeps_complete_and_native_replay(self):
        e=dict(time_straight_sec=1,time_turn_sec=2,n_straight=2,n_turn=3,latency_straight_count=1,latency_turn_count=1,max_steps=10)
        a=Candidate('BCD',8,3,True,extra=e)
        b=rescore_fixed(a,4)
        self.assertEqual((b.T,b.L,b.success),(14,5,True))
        with self.assertRaises(ValueError):rescore_fixed(Candidate('BCD',8,3,True),4)
    def test_failed_rescore_uses_horizon_and_unvisited_mass(self):
        e=dict(time_straight_sec=1,time_turn_sec=2,n_straight=2,n_turn=3,latency_straight_count=1,latency_turn_count=1,max_steps=10,unvisited_weight_fraction=.2)
        a=Candidate('BCD',20,7,False,extra=e)
        b=rescore_fixed(a,4);self.assertEqual((b.T,b.L),(40,13))

if __name__=='__main__':unittest.main()
