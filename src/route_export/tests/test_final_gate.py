from pathlib import Path
import copy, fcntl, importlib.util, json, os, signal, subprocess, tempfile, time, unittest, zipfile
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import export_routes as E
import final_gate as G
from test_export import fixture


def prepared_root(root):
    """Artificial receipt trees only; no actual new900 results or arrays."""
    for label,relative in G.STATES:
        d=dict(state='completed',active=[])
        if label=='baseline':d['completed_phases']=['sweep-validation','sweep-test']
        if label=='selectors':d.update(completed_stage_rows=39200,expected_stage_rows=39200)
        E.write(root/relative,d)
    jobs=[]
    for b in (1,2,4):
        for seed in (8,77):
            key=f'B{b}_seed{seed}';base=root/G.B_OUT/key;base.mkdir(parents=True)
            model=base/'model.zip';model.write_bytes((key+'-artificial-checkpoint').encode())
            cp=dict(path=str(model),sha256=E.sha(model),num_timesteps=40_001_536)
            jobs.append(dict(job_id=key,job_dir=str(base)))
            E.write(base/'training_result.json',dict(state='completed',actual_timesteps=40_001_536))
            ev=base/'evaluation/test';ev.mkdir(parents=True);(ev/'identity.json').write_text('{}')
            E.write(base/'evaluation_test_result.json',dict(state='completed',job_id=key,split='test',n_maps=1220,optimizer_updates=0,checkpoint=cp,files={'identity.json':E.sha(ev/'identity.json')}))
    E.write(root/G.B_OUT/'plan.json',dict(jobs=jobs))
    for name in ('PRIMARY_COMPLETE.json','SECONDARY_COMPLETE.json'):
        E.write(root/G.NEW_OUT/name,dict(state='completed',maps=900))
    for phase in G.PHASES:
        path=root/G.NEW_OUT/'per_phase'/(phase+'.csv');path.parent.mkdir(exist_ok=True);path.write_text('map_id\nartificial\n')
        E.write(root/G.NEW_OUT/'completed_phases'/(phase+'.json'),dict(state='completed',maps=900,csv_sha256=E.sha(path)))
    params=dict(policies=list(G.POLICIES));plan=dict(identity=G.canonical(params),parameters=params)
    E.write(root/G.ABC_OUT/'plan.json',plan)
    E.write(root/G.ABC_OUT/'COMPLETE.json',dict(state='completed',completed_policies=list(G.POLICIES),maps=9*1080+180))
    for key in G.POLICIES:
        base=root/G.ABC_OUT/'policies'/key;base.mkdir(parents=True)
        model=base/'model.zip';model.write_bytes((key+'-artificial-checkpoint').encode())
        cp=dict(path=str(model),sha256=E.sha(model),num_timesteps=40_001_536)
        binding=dict(native=dict(checkpoint=cp));E.write(base/'binding.json',binding)
        (base/'route_index.csv').write_text('artificial_route_index\n')
        E.write(base/'REFERENCE_GATE_PASS.json',dict(state='passed',maps=4))
        datasets=[]
        for split in (('validation',) if key=='strict_seed42' else ('validation','replication')):
            folder=base/split;folder.mkdir();(folder/'identity.json').write_text('{}')
            E.write(folder/'complete.json',dict(state='completed',maps=180 if split=='validation' else 900,files={'identity.json':E.sha(folder/'identity.json')}))
            datasets.append(dict(split=split,receipt=str(folder/'complete.json'),sha256=E.sha(folder/'complete.json')))
        E.write(base/'complete.json',dict(state='completed',policy=key,plan=plan['identity'],maps=180 if key=='strict_seed42' else 1080,
            validation_complete=180,new900_complete=0 if key=='strict_seed42' else 900,binding_sha256=G.canonical(binding),
            checkpoint_sha256=cp['sha256'],route_index_sha256=E.sha(base/'route_index.csv'),reference_gate_sha256=E.sha(base/'REFERENCE_GATE_PASS.json'),datasets=datasets))


class TestFinal(unittest.TestCase):
    def test_missing_dependencies_wait_not_success(self):
        with tempfile.TemporaryDirectory() as td:
            r=G.inspect_dependencies(Path(td),deep=True)
            self.assertEqual(r['state'],'waiting');self.assertFalse(r['deep_verified'])
            self.assertEqual(len(r['details']),5)
    def test_all_ten_policy_and_existing_receipts_required(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);prepared_root(root)
            r=G.inspect_dependencies(root,deep=True)
            self.assertEqual(r['state'],'ready',r);self.assertTrue(r['deep_verified'])
            model=root/G.ABC_OUT/'policies/B2_seed77/model.zip'
            model.write_bytes(b'changed')
            broken=G.inspect_dependencies(root,deep=True)
            self.assertEqual(broken['state'],'terminal_incomplete')
            self.assertIn('checkpoint file differs',str(broken))
    def test_held_queue_blocks_without_mutating_any_source(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);prepared_root(root)
            lock=root/G.ABC_OUT/'.queue.lock';lock.touch()
            before={str(p.relative_to(root)):E.sha(p) for p in root.rglob('*') if p.is_file()}
            with lock.open('rb') as f:
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                self.assertEqual(G.inspect_dependencies(root,deep=True)['state'],'waiting')
            self.assertEqual(G.inspect_dependencies(root,deep=True)['state'],'ready')
            self.assertEqual(before,{str(p.relative_to(root)):E.sha(p) for p in root.rglob('*') if p.is_file()})
    def test_held_abc_is_terminal_incomplete_and_does_not_bypass(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);prepared_root(root)
            E.write(root/G.ABC_OUT/'status.json',dict(state='completed_with_held_policies'))
            r=G.inspect_dependencies(root,deep=True)
            self.assertEqual(r['state'],'terminal_incomplete');self.assertFalse(r['deep_verified'])
            out=root/E.OUT;out.mkdir()
            with self.assertRaises(G.TerminalDependencyIncomplete):G.wait_for_dependencies(root,out,poll=.001)
            self.assertFalse((out/'FINAL_EXPORT_COMPLETE.json').exists())
            E.write(root/G.ABC_OUT/'status.json',dict(state='completed_with_held_policies',queue_pid=os.getpid()))
            self.assertEqual(G.inspect_dependencies(root,deep=True)['state'],'waiting')
    def test_completed_wrong_scope_is_terminal_only_when_idle(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);prepared_root(root)
            path=root/'exp_SELECTORS_CPU_v2/status.json'
            E.write(path,dict(state='completed',completed_stage_rows=1,expected_stage_rows=39200))
            self.assertEqual(G.inspect_dependencies(root,deep=True)['state'],'terminal_incomplete')
            lock=path.parent/'.queue.lock';lock.touch()
            with lock.open('rb') as f:
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                self.assertEqual(G.inspect_dependencies(root,deep=True)['state'],'waiting')
    def test_wait_reports_then_resumes(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);out=root/E.OUT;out.mkdir()
            states=iter([dict(state='waiting',details=[dict(name='ABC',ready=False)]),dict(state='ready',fingerprint='fake',details=[])])
            pauses=[]
            r=G.wait_for_dependencies(root,out,poll=.01,inspector=lambda *a,**k:next(states),sleeper=pauses.append)
            self.assertEqual(r['fingerprint'],'fake');self.assertEqual(pauses,[.01])
            self.assertEqual(E.read(out/'status.json')['state'],'waiting_dependencies')
    def test_coefficients_reconstruct_complete_and_failed(self):
        for kind in ('complete','failure'):
            for stage in ('raw','refined'):
                row,tr,rec=fixture(kind,stage)
                result=E.audit_route(Path('.'),row,stage.title(),tr,rec,Path('fixture'))
                s=result['weighted_first_visit_straight_moves_visited'];t=result['weighted_first_visit_turn_moves_visited']
                penalty=result['unvisited_priority_fraction']*result['max_steps']*result['time_turn_sec']
                self.assertAlmostEqual(s*result['time_straight_sec']+t*result['time_turn_sec']+penalty,result['Ltilde_sec'],places=8)
                self.assertEqual(result['straight_moves']+result['turn_moves'],result['n_actions'])
                enriched=dict(row,**{k:result[k] for k in ('straight_moves','turn_moves','weighted_first_visit_straight_moves_visited','weighted_first_visit_turn_moves_visited','unvisited_priority_fraction')})
                self.assertEqual(E.audit_route(Path('.'),enriched,stage.title(),tr,rec,Path('fixture')),result)
                enriched['weighted_first_visit_turn_moves_visited']+=1
                with self.assertRaises(RuntimeError):E.audit_route(Path('.'),enriched,stage.title(),tr,rec,Path('fixture'))
    def test_abc_storage_is_enumerated(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);base=root/G.ABC_OUT/'policies/B1_seed42/replication/maps/artificial';base.mkdir(parents=True)
            for n in ('complete.json','raw_metrics.json','raw_trace.npz'):(base/n).write_text('{}')
            records=list(E.enumerate_receipts(root))
            self.assertEqual(len(records),1);self.assertEqual(records[0][0],'native')
            self.assertEqual(records[0][2],root/G.ABC_OUT)
    def test_strict42_validation_duplicate_is_one_identical_route(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);out=root/E.OUT;out.mkdir()
            row,tr,rec=fixture();row.update(method='strict_seed42',train_seed=42,split='validation');rec['split']='validation'
            old=root/'chapter4_MAIN_COST11_40M_seed8_77/strict_seed42/evaluation/validation/maps/artificial';old.mkdir(parents=True)
            E.write(old/'raw_metrics.json',row);np.savez_compressed(old/'raw_trace.npz',**tr)
            E.write(old/'raw_complete.json',dict(files={n:E.sha(old/n) for n in ('raw_metrics.json','raw_trace.npz')}))
            new=root/G.ABC_OUT/'policies/strict_seed42/validation/maps/artificial';new.mkdir(parents=True)
            checked=E.audit_route(root,row,'Raw',tr,rec,new)
            names=('straight_moves','turn_moves','weighted_first_visit_straight_moves_visited','weighted_first_visit_turn_moves_visited','unvisited_priority_fraction','weighted_first_visit_straight_moves','weighted_first_visit_turn_moves','distance_weighted_first_visit_latency_m')
            native=dict(row,**{k:checked[k] for k in names})
            for stage in ('raw','refined'):
                E.write(new/(stage+'_metrics.json'),native);np.savez_compressed(new/(stage+'_trace.npz'),**tr)
            E.write(new/'complete.json',dict(files={n:E.sha(new/n) for n in ('raw_metrics.json','refined_metrics.json','raw_trace.npz','refined_trace.npz')}))
            before={str(p.relative_to(root)):E.sha(p) for p in root.rglob('*') if p.is_file() and E.OUT not in p.parts}
            original=E.records;E.records=lambda _: {rec['map_id']:rec}
            try:result=E.snapshot(root,out)
            finally:E.records=original
            self.assertEqual(result['error_count'],0,result['errors'])
            self.assertEqual(result['exported_routes'],2)
            self.assertEqual(before,{str(p.relative_to(root)):E.sha(p) for p in root.rglob('*') if p.is_file() and E.OUT not in p.parts and 'exp_DEC01_CPU_COORDINATION_v1' not in p.parts})
    def test_no_timing_gate_and_correct_scope(self):
        self.assertFalse(any('timing' in p for _,p in G.STATES))
        row={'map_id':'replication/artificial','source':'synthetic','split':'replication'}
        keys=list(E.expected_keys({'x':row}))
        self.assertEqual(len(keys),80)
        for b in (1,2,4):
            for seed in (8,42,77):
                for stage in ('Raw','Refined'):
                    self.assertIn(('replication','synthetic','replication/artificial',f'Relaxed-B{b}-PPO',stage,str(seed),''),keys)
    def test_new900_seven_rule_normalized_schema_roundtrip(self):
        """Match route_worker.normalize/rules schema, without reading New900."""
        import numpy as np
        rules=(('straight',0),('priority',0),('random',1),('random',2),('random',3),
               ('original_priority_greedy',42),('original_random',42))
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);out=root/E.OUT;out.mkdir()
            old,tr,rec=fixture();rec.update(map_id='replication/artificial_rule_schema',split='replication')
            folder=root/G.NEW_OUT/'routes/rules/artificial';folder.mkdir(parents=True)
            rows=[];arrays={'priority_map':tr['priority_map']};wanted=set()
            for policy,seed in rules:
                method=policy+('_'+str(seed) if policy=='random' else '')
                for stage in ('Raw','Refined'):
                    row={k:rec[k] for k in ('map_id','map_sha256','initial_pair_id','source','split','start_r','start_c','start_heading','max_steps')}
                    row.update(method=method,family='Strict-rule',policy=policy,stage=stage,seed=seed,
                        success=1,T=old['mission_time_sec'],L=old['priority_weighted_first_visit_latency_sec'],
                        J=.5*(old['mission_time_sec']+old['priority_weighted_first_visit_latency_sec']),
                        coverage_pct=100.,steps=old['steps'],time_straight_sec=rec['time_straight_sec'],
                        time_turn_sec=rec['time_turn_sec'],checkpoint_sha256=None,native_reward_beta=None,deployment_beta=.5)
                    self.assertNotIn('rule_run_seed',row)
                    self.assertEqual(E.labels(row,folder),(f'Strict-rule:{policy}','',seed))
                    rows.append(row)
                    for field in ('actions','first_visit_time_sec'):
                        arrays[method+'__'+stage+'__'+field]=tr[field]
                    wanted.add(('replication','synthetic',rec['map_id'],f'Strict-rule:{policy}',stage,'',str(seed)))
            expected=set(E.expected_keys({rec['map_id']:rec}));self.assertTrue(wanted<=expected)
            E.write(folder/'rows.json',rows);np.savez_compressed(folder/'traces.npz',**arrays)
            E.write(folder/'complete.json',dict(files={n:E.sha(folder/n) for n in ('rows.json','traces.npz')}))
            orig=E.records;E.records=lambda _: {rec['map_id']:rec}
            try:report=E.snapshot(root,out)
            finally:E.records=orig
            self.assertEqual(report['error_count'],0,report['errors'])
            self.assertEqual(report['exported_routes'],14)
            index=E.read(out/report['index']);snap=out/report['snapshot'];actual=set()
            import gzip,csv
            for entry in index['files']:
                if entry['role']=='routes':
                    with gzip.open(snap/entry['path'],'rt',newline='') as f:
                        actual.update(E.route_key(r) for r in csv.DictReader(f))
            self.assertEqual(actual,wanted)
            self.assertEqual(report['missing_routes'],80-14)
            # The original selector schema still takes its explicit rule seed.
            self.assertEqual(E.labels(dict(policy='random',mask_family='strict',rule_run_seed=3,seed=42),folder),('Strict-rule:random','',3))
            self.assertEqual(E.labels(dict(policy='priority_visited',mask_family='relaxed',rule_run_seed=0),folder),('Relaxed-rule:priority_visited','',0))
            self.assertEqual(E.labels(dict(policy='priority_visited',family='Relaxed-rule',seed=0),folder),('Relaxed-rule:priority_visited','',0))
    def test_final_and_failed_status_metadata_replaces_zip_member(self):
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)
            with zipfile.ZipFile(out/'NEXT_UPLOAD.zip','w') as z:
                z.writestr('EXPORT_INDEX.json','{}');z.writestr('status.json','{"state":"old"}')
            E.write(out/'status.json',dict(state='verification_failed'))
            E.write(out/'DEPENDENCIES_READY.json',dict(fingerprint='artificial'))
            E.refresh_upload_metadata(out)
            with zipfile.ZipFile(out/'NEXT_UPLOAD.zip') as z:
                self.assertEqual(z.namelist().count('status.json'),1)
                self.assertEqual(json.loads(z.read('status.json'))['state'],'verification_failed')
                self.assertEqual(json.loads(z.read('DEPENDENCIES_READY.json'))['fingerprint'],'artificial')
                self.assertIsNone(z.testzip())
    def test_real_background_waiter_duplicate_launch_is_preserved(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);command=[sys.executable,'-B',str(E.PACKAGE/'launch_export.py'),'--root',str(root)]
            pid=None
            try:
                first=subprocess.run(command,capture_output=True,text=True,timeout=10)
                self.assertEqual(first.returncode,0,first.stderr)
                self.assertIn('[FINAL EXPORT QUEUED]',first.stdout)
                pid=E.read(root/E.OUT/'launch.json')['pid']
                status=root/E.OUT/'status.json'
                for _ in range(100):
                    if status.is_file():break
                    time.sleep(.05)
                self.assertEqual(E.read(status)['state'],'waiting_dependencies')
                second=subprocess.run(command,capture_output=True,text=True,timeout=10)
                self.assertEqual(second.returncode,0,second.stderr)
                self.assertIn('[ALREADY RUNNING]',second.stdout)
                self.assertEqual(E.read(root/E.OUT/'launch.json')['pid'],pid)
                self.assertEqual(list((root/E.OUT).glob('snapshot_*')),[])
            finally:
                if pid is not None:
                    proc=Path('/proc')/str(pid)/'cmdline'
                    if proc.exists() and str(E.PACKAGE/'export_routes.py').encode() in proc.read_bytes():
                        os.kill(pid,signal.SIGTERM)
                        for _ in range(100):
                            if not proc.exists() or not proc.read_bytes():break
                            time.sleep(.02)
    def test_real_terminal_incomplete_queue_exits_without_snapshot_and_can_retry(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);prepared_root(root)
            E.write(root/G.ABC_OUT/'status.json',dict(state='completed_with_held_policies'))
            command=[sys.executable,'-B',str(E.PACKAGE/'launch_export.py'),'--root',str(root)]
            pid=None
            try:
                first=subprocess.run(command,capture_output=True,text=True,timeout=10)
                self.assertEqual(first.returncode,0,first.stderr)
                pid=E.read(root/E.OUT/'launch.json')['pid'];status=root/E.OUT/'status.json'
                for _ in range(200):
                    if status.is_file() and E.read(status).get('state')=='stopped' and G.lock_free(root/E.OUT/'.queue.lock'):break
                    time.sleep(.02)
                r=E.read(status);self.assertEqual(r['state'],'stopped');self.assertEqual(r['reason'],'terminal_dependency_incomplete')
                self.assertEqual(r['route_arrays_read'],0);self.assertFalse((root/E.OUT/'FINAL_EXPORT_COMPLETE.json').exists())
                self.assertEqual(list((root/E.OUT).glob('snapshot_*')),[])
                E.write(root/G.ABC_OUT/'status.json',dict(state='running',active=[]))
                second=subprocess.run(command,capture_output=True,text=True,timeout=10)
                self.assertEqual(second.returncode,0,second.stderr)
                newpid=E.read(root/E.OUT/'launch.json')['pid'];self.assertNotEqual(newpid,pid);pid=newpid
                for _ in range(200):
                    if E.read(status).get('state')=='waiting_dependencies':break
                    time.sleep(.02)
                self.assertEqual(E.read(status)['state'],'waiting_dependencies')
            finally:
                if pid:
                    proc=Path('/proc')/str(pid)/'cmdline'
                    if proc.exists() and str(E.PACKAGE/'export_routes.py').encode() in proc.read_bytes():os.kill(pid,signal.SIGTERM)

if __name__=='__main__':unittest.main()
