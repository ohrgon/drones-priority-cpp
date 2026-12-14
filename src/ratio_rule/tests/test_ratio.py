import csv,heapq,json,sys,tempfile,unittest
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
from ratio_rule import minimum_access_time,choose_ratio,MOVES
from ratio_runtime import native_rollout,compare_independent,N
from common import csv_read,read,array_hash

def dijkstra(rows,cols,r,c,h,ts,tr):
    queue=[(0.,r,c,h)];done={}
    while queue:
        cost,r,c,h=heapq.heappop(queue)
        if (r,c,h) in done:continue
        done[r,c,h]=cost
        for a,(dr,dc) in enumerate(MOVES):
            nr,nc=r+dr,c+dc
            if 0<=nr<rows and 0<=nc<cols and (nr,nc,a) not in done:
                heapq.heappush(queue,(cost+(ts if a==h else tr),nr,nc,a))
    result=np.full((rows,cols),np.inf)
    for (r,c,h),cost in done.items():result[r,c]=min(result[r,c],cost)
    return result

class RatioTests(unittest.TestCase):
    def test_access_time_all_states_rectangles(self):
        ts,tr=16/11.462,16/5.670
        count=0
        for rows,cols in ((1,1),(1,5),(5,1),(2,3),(4,5)):
            rr,cc=np.indices((rows,cols))
            for r in range(rows):
                for c in range(cols):
                    for h in range(4):
                        np.testing.assert_allclose(minimum_access_time(h,rr-r,cc-c,ts,tr),dijkstra(rows,cols,r,c,h,ts,tr),atol=1e-9,rtol=0)
                        count+=rows*cols
        self.assertEqual(count,1948)

    def test_tie_straight_then_canonical(self):
        class C:
            drone_pos=(2,2);heading=1;time_straight_sec=1.;time_turn_sec=1.
            weight_map=np.zeros((5,5));weight_map[1,2]=2.;weight_map[2,3]=2.
            def uncovered_mask(self):return self.weight_map>0
        self.assertEqual(choose_ratio(C(),[1,1,0,0]),1)
        C.heading=2
        self.assertEqual(choose_ratio(C(),[1,1,0,0]),0)
        self.assertEqual(choose_ratio(C(),[0,0,0,1]),3)

    def test_priority_is_original_grade(self):
        class C:
            drone_pos=(2,2);heading=1;time_straight_sec=1.;time_turn_sec=2.
            weight_map=np.zeros((5,5));weight_map[1,2]=5.;weight_map[2,3]=1.
            def uncovered_mask(self):return self.weight_map>0
        self.assertEqual(choose_ratio(C(),[1,1,0,0]),0)

    def test_native_fixtures_raw_and_refined(self):
        refs={r['map_id']:r for r in csv_read(HERE/'provenance/independent_ratio_strict_synthetic720_raw_per_map.csv')}
        report=[]
        for rec in read(HERE/'tests/fixtures/records.json'):
            rec['path']=str(HERE/'tests/fixtures'/rec['fixture_file'])
            a=N.validate_map(rec)
            for family in ('strict','relaxed'):
                raw,tr=native_rollout(a,rec,family)
                refined,rt,audit,segments=N.refine_route(a,raw,tr,family)
                self.assertTrue(refined['native_replay_verified'])
                self.assertEqual(refined['is_success'],raw['is_success'])
                self.assertEqual(audit['first_visit_sequence_sha256'],audit['refined_first_visit_sequence_sha256'])
                self.assertLessEqual(refined['Tdagger_sec'],raw['Tdagger_sec']+2e-6)
                self.assertLessEqual(refined['Ltilde_sec'],raw['Ltilde_sec']+2e-6)
                if family=='strict' and rec['map_id'] in refs:self.assertTrue(all(x['matched'] for x in compare_independent(raw,refs[rec['map_id']])))
                report.append(dict(map_id=rec['map_id'],family=family,raw_T=raw['T_sec'],raw_L=raw['Lw_sec'],
                    refined_T=refined['T_sec'],refined_L=refined['Lw_sec'],steps=raw['steps'],turns=raw['turns'],
                    success=raw['is_success'],expanded_states=audit['expanded_states'],native_replay=True))
        (HERE/'verification/native_fixture.json').write_text(json.dumps(report,indent=2)+'\n')

    def test_incomplete_prefix_kept_by_native_refiner(self):
        a=np.zeros((50,50),np.uint8);a[0,0]=1;a[49,49]=5
        rec=dict(map_id='fixture/distant',map_sha256=array_hash(a),source='fixture',split='fixture',
                 pattern='fixture',tier='fixture',initial_pair_id='fixture',start_r=0,start_c=0,start_heading=1,
                 active_cells=2,max_steps=10)
        for family in ('strict','relaxed'):
            raw,tr=native_rollout(a,rec,family);refined,rt,audit,segments=N.refine_route(a,raw,tr,family)
            self.assertEqual(raw['is_success'],0);self.assertIsNone(raw['T_sec']);self.assertIsNone(refined['Lw_sec'])
            self.assertEqual(refined['Tdagger_sec'],refined['Z_sec'])
            np.testing.assert_array_equal(tr['actions'],rt['actions'])
            self.assertEqual(audit['status'],'failed_episode_preserved_no_search')

    def test_four_strict_reference_maps_sparse_and_dense(self):
        refs={r['map_id']:r for r in csv_read(HERE/'provenance/independent_ratio_strict_synthetic720_raw_per_map.csv')}
        report=[]
        for rec in read(HERE/'tests/fixtures/reference_table_records.json'):
            rec['path']=str(HERE/'tests/fixtures'/rec['fixture_file']);a=N.validate_map(rec)
            raw,tr=native_rollout(a,rec,'strict');checks=compare_independent(raw,refs[rec['map_id']])
            self.assertTrue(all(c['matched'] for c in checks),checks)
            refined,rt,audit,segments=N.refine_route(a,raw,tr,'strict')
            self.assertTrue(refined['native_replay_verified'])
            self.assertEqual(audit['first_visit_sequence_sha256'],audit['refined_first_visit_sequence_sha256'])
            report.append(dict(map_id=rec['map_id'],map_sha256=rec['map_sha256'],checks=checks,
                raw_T=raw['T_sec'],raw_Lw=raw['Lw_sec'],refined_T=refined['T_sec'],refined_Lw=refined['Lw_sec'],
                native_replay=True,arrival_headings_preserved=audit['arrival_heading_preserved']))
        self.assertEqual(len(report),4)
        (HERE/'verification/independent_four_map_parity.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':unittest.main()
