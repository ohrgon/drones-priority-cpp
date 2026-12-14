"""Supplement-2 semantics on artificial score tables only; no real New900 files."""
import csv
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import assemble_abc_inputs as A
import selection_abc as S


def receipts(complete):
    return {'policies':{key:dict(state='completed',identity_gate='passed',validation_complete=180,
        new900_complete=900,checkpoint_sha256='a'*64) for key in S.EXTRAS}} if complete else {'policies':{}}


def score_row(mid,name,split):
    small=name=='Relaxed_B1_seed8'
    T,L=(6.,2.) if small else ((10.,4.) if name=='BCD' else (12.,5.))
    return dict(map_id=mid,source='synthetic',split=split,map_sha256='a'*64,initial_pair_id='b'*64,
        pattern='artificial_fixture',tier='tier_1',start_r=0,start_c=0,start_heading=0,
        active_cells=10,max_steps=50,time_straight_sec=1.,time_turn_sec=2.,
        name=name,stage='Refined',T=T,L=L,success=1,evidence='artificial_fixture',
        straight_moves=T,turn_moves=0,weighted_first_visit_straight_moves=L,
        weighted_first_visit_turn_moves=0,weighted_first_visit_straight_moves_visited=L,
        weighted_first_visit_turn_moves_visited=0,unvisited_priority_fraction=0.)


def fake_csv(root,primary,missing_strict42=False):
    names=S.A_candidate_names(primary)
    rows=[]
    for split,n in (('validation',180),('replication',3)):
        for i in range(n):
            for name in names:
                if missing_strict42 and split=='validation' and name=='Strict_seed42':continue
                rows.append(score_row(f'only_artificial_{split}_{i}',name,split))
    p=root/'fixture_scores.csv';S.write_csv(p,rows);return p


class Supplement2Tests(unittest.TestCase):
    def test_primary_A_has_33_or_24_and_strict42_in_both(self):
        self.assertEqual(len(S.A_candidate_names('C23')),33)
        self.assertEqual(len(S.A_candidate_names('C6')),24)
        for primary in ('C23','C6'):self.assertIn('Strict_seed42',S.A_candidate_names(primary))
        panel={'v':{n:S.Candidate(n,6 if n=='Relaxed_B1_seed8' else 10,2 if n=='Relaxed_B1_seed8' else 4,True)
                    for n in S.A_candidate_names('C23')}}
        self.assertEqual(S.fixed_selection(panel,S.A_candidate_names('C23'),.5)[0],'Relaxed_B1_seed8')
        self.assertEqual(S.fixed_selection(panel,S.A_candidate_names('C6'),.5)[0],'BCD')

    def test_readiness_same_primary_panel_and_strict42_required(self):
        contract=SimpleNamespace(old={'v':{'split':'validation'}},new={'n':{}})
        rows=[score_row('v',n,'validation') for n in S.A_candidate_names('C6')]
        rows += [score_row('n',n,'replication') for n in S.A_candidate_names('C6')]
        c6=A.analysis_readiness(rows,contract,'C6');c23=A.analysis_readiness(rows,contract,'C23')
        self.assertTrue(c6['formal_A_ready']);self.assertEqual(c6['A_candidate_count'],24)
        self.assertFalse(c23['formal_A_ready']);self.assertEqual(len(c23['missing_Validation_configurations']),9)
        for primary in ('C6','C23'):
            rows2=[r for r in rows if not(r['split']=='validation' and r['name']=='Strict_seed42')]
            self.assertIn('Strict_seed42',A.analysis_readiness(rows2,contract,primary)['missing_Validation_configurations'])

    def test_joint_complete_is_all_seeds_but_win_denominator_is_map_seed_pairs(self):
        ref={'deterministic':[S.Choice(S.Candidate('BCD',10,10,True)) for _ in range(3)]}
        states={8:((8,True),(12,True),(20,False)),42:((8,True),(20,False),(12,True)),77:((8,True),(10,True),(20,False))}
        candidate={str(seed):[S.Choice(S.Candidate(f'Strict_seed{seed}',v,v,True)) if ok else
            S.Choice(None,S.Candidate(f'Strict_seed{seed}',v,v,False)) for v,ok in pairs] for seed,pairs in states.items()}
        stats,wins=S.paired(candidate,ref,.5,['x']*3,n_boot=32)
        joint=next(r for r in stats if r['metric']=='J' and r['scope']=='joint_success_all_seeds')
        self.assertEqual(joint['n_maps'],1);self.assertEqual(joint['mean_difference'],-2)
        for seed in S.SEEDS:
            stat=next(r for r in stats if r['metric']=='J' and r['scope']=='joint_success_seed'+str(seed))
            self.assertEqual(stat['n_maps'],2)
        pooled=next(r for r in wins if r['seed']=='pooled_map_seed_pairs')
        self.assertEqual((pooled['n_maps'],pooled['n_map_seed_pairs']),(3,9))
        self.assertEqual((pooled['score_rate_denominator'],pooled['win_rate_denominator']),(6,9))
        self.assertEqual((pooled['score_better'],pooled['score_same'],pooled['score_worse']),(3,1,2))
        self.assertEqual((pooled['win'],pooled['tie'],pooled['loss']),(3,1,5))
        self.assertAlmostEqual(pooled['worse_percent'],100/3)

    def test_motion_replay_includes_A_outside_sensitivity_pool(self):
        names=('BCD','Relaxed_B2_seed8');panel={'m':{}}
        for name in names:
            row=score_row('m',name,'replication')
            panel['m'][name]=S.Candidate(name,row['T'],row['L'],True,extra=row)
        scores=S.rescore_candidates(panel,('BCD',),4.,'Relaxed_B2_seed8')
        self.assertEqual(set(scores['m']),set(names))
        self.assertEqual(scores['m']['Relaxed_B2_seed8'].T,12.)

    def test_C23_integration_retains_A33_for_C6_and_exports_rescore_wins_B_summaries(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);p=fake_csv(root,'C23');out=root/'output'
            report=S.run_analysis(p,out,receipts=receipts(True),n_boot=32,make_plots=False)
            self.assertEqual(report['A_candidate_count'],33)
            self.assertEqual(set(report['A_choices'].values()),{'Relaxed_B1_seed8'})
            self.assertEqual(report['C6_sensitivity_A'],'same_A33_as_primary')
            domain=report['domains']['replication|synthetic']['lambda']['0.5']
            d=next(r for r in domain['paired']['C6 - A']['metrics'] if r['metric']=='J' and r['scope']=='all_maps')
            self.assertGreater(d['mean_difference'],0) # A33 is not replaced by the C6-best BCD.
            self.assertTrue(report['motion_model_rescoring_available'])
            with (out/'motion_model_rescoring_wins.csv').open(encoding='utf-8-sig') as f:ww=list(csv.DictReader(f))
            self.assertEqual({float(r['turn_ratio']) for r in ww},{1.,1.5,3.,4.})
            self.assertTrue(any(r['seed']=='pooled_map_seed_pairs' and r['comparison']=='C23 - A' for r in ww))
            with (out/'type_five_family_summary.csv').open(encoding='utf-8-sig') as f:types=list(csv.DictReader(f))
            by={r['method_summary']:r for r in types}
            for B in (1,2,4,6):
                r=by[f'Relaxed-B{B}-three-seed-mean']
                self.assertEqual((int(r['n_maps']),int(r['n_map_policy_evaluations'])),(3,9))
            self.assertIn('Relaxed-best-B-three-seed-mean',by)

    def test_C6_integration_works_with_only24_but_not_without_Strict42_validation(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);p=fake_csv(root,'C6');out=root/'output'
            report=S.run_analysis(p,out,receipts=receipts(False),n_boot=32,make_plots=False)
            self.assertEqual(report['primary'],'C6');self.assertEqual(report['A_candidate_count'],24)
            self.assertEqual(set(report['A_choices'].values()),{'BCD'})
            p=fake_csv(root,'C6',missing_strict42=True)
            with self.assertRaisesRegex(ValueError,'Strict_seed42'):
                S.run_analysis(p,root/'missing',receipts=receipts(False),n_boot=32,make_plots=False)


if __name__=='__main__':unittest.main()
