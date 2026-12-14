from pathlib import Path
import copy, importlib.util, json, tempfile, unittest, gzip, csv, sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
spec=importlib.util.spec_from_file_location('export_routes',HERE.parent/'export_routes.py')
E=importlib.util.module_from_spec(spec);spec.loader.exec_module(E)

def fixture(kind='complete',stage='raw'):
    d=E.read(HERE/'fixtures'/('B1_'+kind+'.json'))
    row=copy.deepcopy(d[stage]);row['method']='B1';row['train_seed']=42
    tr=E.load_npz(HERE/'fixtures'/('B1_'+kind+'_'+stage+'.npz'))
    rec={k:row[k] for k in ('map_id','map_sha256','source','split','initial_pair_id','start_r','start_c','start_heading','max_steps','time_straight_sec','time_turn_sec')}
    return row,tr,rec

class TestExport(unittest.TestCase):
    def test_native_complete_raw_refined_metrics(self):
        for stage in ('raw','refined'):
            row,tr,rec=fixture(stage=stage)
            result=E.audit_route(Path('.'),row,stage.title(),tr,rec,Path('fixture'))
            self.assertEqual(result['is_success'],1)
            self.assertAlmostEqual(result['T_sec'],row['mission_time_sec'],places=9)
            self.assertAlmostEqual(result['Lw_sec'],row['priority_weighted_first_visit_latency_sec'],places=9)
            self.assertEqual(result['n_actions'],len(result['actions']))
    def test_failure_keeps_prefix_distinct_from_penalty(self):
        row,tr,rec=fixture('failure')
        result=E.audit_route(Path('.'),row,'Raw',tr,rec,Path('fixture'))
        self.assertEqual(result['is_success'],0)
        self.assertEqual(result['T_sec'],'')
        self.assertEqual(result['Lw_sec'],'')
        self.assertAlmostEqual(result['Tdagger_sec'],row['max_steps']*row['time_turn_sec'])
        self.assertGreater(result['Tdagger_sec'],result['elapsed_prefix_sec'])
    def test_reject_action_convention_or_changed_action(self):
        row,tr,rec=fixture()
        tr['actions']=tr['actions'].copy();tr['actions'][0]=int((tr['actions'][0]+2)%4)
        with self.assertRaises(RuntimeError):E.audit_route(Path('.'),row,'Raw',tr,rec,Path('fixture'))
    def test_reject_changed_weight_map(self):
        row,tr,rec=fixture();tr['priority_map']=tr['priority_map'].copy();tr['priority_map'][2,2]=5-tr['priority_map'][2,2]
        with self.assertRaises(RuntimeError):E.audit_route(Path('.'),row,'Raw',tr,rec,Path('fixture'))
    def test_receipt_hash_failure(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);(p/'trace.npz').write_bytes(b'original');r={'files':{'trace.npz':E.sha(p/'trace.npz')}}
            E.check_files(p,r);(p/'trace.npz').write_bytes(b'changed')
            with self.assertRaises(RuntimeError):E.check_files(p,r)
    def test_multiroute_baseline_container(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);row,tr,rec=fixture();row['method']='BCD';row['stage']='raw'
            E.write(p/'rows.json',[row]);np.savez_compressed(p/'traces.npz',priority_map=tr['priority_map'],BCD__raw_actions=tr['actions'],BCD__raw_first_visit_time_sec=tr['first_visit_time_sec'])
            E.write(p/'complete.json',{'files':{n:E.sha(p/n) for n in ('rows.json','traces.npz')}})
            parts=list(E.container_routes(p,'multi',p/'complete.json',p))
            self.assertEqual(len(parts),1)
            rr,stage,arrays,*_=parts[0]
            out=E.audit_route(p,rr,stage,arrays,rec,p)
            self.assertEqual(out['method'],'BCD');self.assertEqual(out['stage'],'Raw')
    def test_selector_without_embedded_map(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);row,tr,rec=fixture();row.update(policy='straight',mask_family='strict',rule_run_seed=0,stage='Raw')
            np.save(p/'map.npy',tr['priority_map']);rec['path']=str(p/'map.npy')
            np.savez_compressed(p/'straight_seed0_Raw.npz',actions=tr['actions'],first_visit_time_sec=tr['first_visit_time_sec'])
            E.write(p/'straight_seed0_Raw.json',{'row':row,'row_sha256':E.digest(row),'trace_sha256':E.sha(p/'straight_seed0_Raw.npz')})
            rr,stage,arrays,*_=next(E.container_routes(p,'selector',p/'straight_seed0_Raw.json',p))
            result=E.audit_route(p,rr,stage,arrays,rec,p)
            self.assertEqual(result['method'],'Strict-rule:straight');self.assertEqual(result['rule_run_seed'],0)
    def test_new900_ppo_normalized_row(self):
        row,tr,rec=fixture()
        normalized={k:row[k] for k in ('map_id','map_sha256','source','split','initial_pair_id','start_r','start_c','start_heading','steps','max_steps','time_straight_sec','time_turn_sec')}
        normalized.update(method='Strict-PPO',family='Strict',seed=8,success=1,T=row['mission_time_sec'],L=row['priority_weighted_first_visit_latency_sec'])
        result=E.audit_route(Path('.'),normalized,'Raw',tr,rec,Path('new900'))
        self.assertEqual(result['train_seed'],8);self.assertEqual(result['method'],'Strict-PPO')
    def test_exported_map_roundtrip_and_duplicates(self):
        row,tr,rec=fixture();sink={}
        E.audit_route(Path('.'),row,'Raw',tr,rec,Path('fixture'),sink)
        E.audit_route(Path('.'),row,'Raw',tr,rec,Path('fixture'),sink)
        self.assertEqual(len(sink),1)
        r=sink[rec['map_id']]
        a=np.fromiter((int(v) for v in r['priority_values']),dtype=np.uint8).reshape(r['height'],r['width'])
        self.assertEqual(E.array_hash(a),rec['map_sha256'])
        self.assertTrue(np.array_equal(a,tr['priority_map']))
        sink[rec['map_id']]['priority_values']='0'*len(r['priority_values'])
        with self.assertRaises(RuntimeError):E.audit_route(Path('.'),row,'Raw',tr,rec,Path('fixture'),sink)
    def test_validation_strict42_stays_expected_missing(self):
        rec={'map_id':'test/x.npy','source':'synthetic','split':'validation'}
        expected=list(E.expected_keys({'x':rec}))
        self.assertIn(('validation','synthetic','test/x.npy','Strict-PPO','Refined','42',''),expected)
    def test_new900_adds_registered_nine_B_but_not_extra_selectors(self):
        keys=list(E.expected_keys({'x':{'map_id':'replication/x','source':'synthetic','split':'replication'}}))
        self.assertEqual(len(keys),80)
        self.assertIn(('replication','synthetic','replication/x','Strict-rule:original_random','Raw','','42'),keys)
        self.assertTrue(any('B1' in x[3] for x in keys))
        self.assertFalse(any('straight_rand' in x[3] for x in keys))
    def test_snapshot_does_not_call_policy_or_mutate_sources(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);out=root/E.OUT;out.mkdir()
            base=root/'chapter4_MAIN_COST11_40M_seed8_77'/'strict_seed8'/'evaluation'/'test'/'maps'/'fixture'
            base.mkdir(parents=True)
            row,tr,rec=fixture();row['method']='strict_seed8'
            E.write(base/'raw_metrics.json',row);np.savez_compressed(base/'raw_trace.npz',**tr)
            E.write(base/'raw_provenance.json',{'fixture':True})
            E.write(base/'raw_complete.json',{'files':{n:E.sha(base/n) for n in ('raw_metrics.json','raw_trace.npz','raw_provenance.json')}})
            before={p.name:E.sha(p) for p in base.iterdir()}
            original=E.records;E.records=lambda _: {rec['map_id']:rec}
            try:result=E.snapshot(root,out)
            finally:E.records=original
            self.assertEqual(result['exported_routes'],1)
            self.assertEqual(result['new_policy_inference'],0)
            self.assertFalse(result['coverage_complete'])
            self.assertEqual(result['errors'],[])
            self.assertEqual(result['exported_maps'],1)
            index=E.read(out/result['index'])
            snap=out/result['snapshot']
            map_part=next(x for x in index['files'] if x['role']=='maps')
            with gzip.open(snap/map_part['path'],'rt') as f:maps=list(csv.DictReader(f))
            self.assertEqual(maps[0]['exported_route_count'],'1')
            self.assertEqual(maps[0]['map_sha256'],rec['map_sha256'])
            route_part=next(x for x in index['files'] if x['role']=='routes')
            with gzip.open(snap/route_part['path'],'rt') as f:routes=list(csv.DictReader(f))
            dictionary_part=next(x for x in index['files'] if x['role']=='artifact_dictionary')
            with gzip.open(snap/dictionary_part['path'],'rt') as f:dictionary={r['artifact_id']:r for r in csv.DictReader(f)}
            self.assertNotIn('source_trace',routes[0])
            self.assertEqual(dictionary[routes[0]['trace_artifact_id']]['sha256'],E.sha(base/'raw_trace.npz'))
            self.assertEqual(dictionary[routes[0]['receipt_artifact_id']]['path'],str(base/'raw_complete.json'))
            self.assertTrue(all(x['bytes']<=20_000_000 for x in index['files']+index['archives']))
            self.assertEqual(before,{p.name:E.sha(p) for p in base.iterdir()})

    def test_snapshot_excludes_corrupt_container(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);out=root/E.OUT;out.mkdir()
            base=root/'chapter4_MAIN_COST11_40M_seed8_77'/'strict_seed8'/'evaluation'/'test'/'maps'/'fixture'
            base.mkdir(parents=True)
            row,tr,rec=fixture();row['method']='strict_seed8'
            E.write(base/'raw_metrics.json',row);np.savez_compressed(base/'raw_trace.npz',**tr)
            E.write(base/'raw_complete.json',{'files':{n:E.sha(base/n) for n in ('raw_metrics.json','raw_trace.npz')}})
            with (base/'raw_trace.npz').open('ab') as f:f.write(b'changed-after-commit')
            original=E.records;E.records=lambda _: {rec['map_id']:rec}
            try:result=E.snapshot(root,out)
            finally:E.records=original
            self.assertEqual(result['state'],'verification_failed')
            self.assertEqual(result['exported_routes'],0)
            self.assertEqual(result['error_count'],1)

    def test_uncommitted_live_route_is_only_missing(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);out=root/E.OUT;out.mkdir()
            base=root/'chapter4_MAIN_COST11_40M_seed8_77'/'strict_seed8'/'evaluation'/'test'/'maps'/'fixture'
            base.mkdir(parents=True)
            row,tr,rec=fixture();row['method']='strict_seed8'
            E.write(base/'raw_metrics.json',row);np.savez_compressed(base/'raw_trace.npz',**tr)
            original=E.records;E.records=lambda _: {rec['map_id']:rec}
            try:result=E.snapshot(root,out)
            finally:E.records=original
            self.assertEqual(result['state'],'snapshot_exported')
            self.assertEqual(result['exported_routes'],0)
            self.assertEqual(result['error_count'],0)
            self.assertFalse(result['coverage_complete'])

if __name__=='__main__':unittest.main()
