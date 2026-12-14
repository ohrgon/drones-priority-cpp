import contextlib, fcntl, io, json, os, sys, tempfile, types, unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import timing_common as C
import timing_worker as W
import timing as T

class TimingTests(unittest.TestCase):
    def fixture_gate(self,root):
        folder=root/C.CONTROLS_OUT
        # Exact top-level schema written by run_controls_gpu23.py lines347/376.
        # There is deliberately no controls/status.json and no state in either.
        C.write(folder/'launcher_progress.json',dict(updated_utc='fixture',phase='all',
            active=[],pending=[],failures=[]))
        C.write(folder/'experiment_status.json',dict(version='fixture',updated_utc='fixture',
            jobs=[dict(job_id=f'{method}_seed{seed}',method=method,seed=seed,
                       physical_gpu=2 if method=='none' else 3,
                       training_result={'state':'completed'},evaluation_test_result={'state':'completed'})
                  for method in ('none','boundary') for seed in C.SEEDS],
            failures=[],seeds_per_method=list(C.SEEDS),report_scope='server_run_status'))
        for name,rel in C.STATUS_DEPENDENCIES:
            C.write(root/rel,dict(state='snapshot_exported' if 'export' in name else 'completed',active=[]))

    def gate(self,root,processes=None):return C.completion_gate(root,processes=processes or [])

    def proc(self,root,pkg,script,pid=4242,**kw):
        return dict(pid=pid,args=(sys.executable,str(root/pkg/script),'--suite-root',str(root)),
                    cwd=str(root/pkg),ppid=1,start_ticks=100,**kw)

    def test_frozen_candidate_registry(self):
        self.assertEqual(len(C.CANDIDATES),34)
        self.assertEqual(len(set(C.CANDIDATES)),34)
        self.assertEqual(sum(x.startswith('Sweep-') for x in C.CANDIDATES),16)
        self.assertEqual(sum(x.startswith('B') and '_seed' in x for x in C.CANDIDATES),12)
        self.assertFalse(any('L0' in p or 'S0' in p for _,p in C.STATUS_DEPENDENCIES))

    def test_actual_controls_two_file_schema_and_queues(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture_gate(root)
            self.assertFalse((root/C.CONTROLS_OUT/'status.json').exists())
            self.assertEqual(self.gate(root)['state'],'ready')
            p=root/C.CONTROLS_OUT/'launcher_progress.json';record=C.read(p)
            record['pending']=[{'job':'boundary_seed77','phase':'test'}];C.write(p,record)
            self.assertEqual(self.gate(root)['state'],'waiting')
            record['pending']=[];record['active']=[{'job':'none_seed77','phase':'test'}];C.write(p,record)
            self.assertEqual(self.gate(root)['state'],'waiting')
            record['active']=[];record['failures']=[{'job':'none_seed77','phase':'test','exit_code':1}];C.write(p,record)
            self.assertEqual(self.gate(root)['state'],'ready')

    def test_controls_report_required_and_launcher_lock_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture_gate(root);folder=root/C.CONTROLS_OUT
            with (folder/'.launcher.lock').open('a+b') as f:
                fcntl.flock(f,fcntl.LOCK_EX)
                self.assertEqual(self.gate(root)['state'],'waiting')
            self.assertEqual(self.gate(root)['state'],'ready')
            (folder/'experiment_status.json').unlink()
            self.assertEqual(self.gate(root)['state'],'waiting')

    def test_controls_process_blocks_empty_queues_and_reused_other_pid_does_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture_gate(root)
            proc=self.proc(root,'controls_same_schedule_v1','run_controls_gpu23.py')
            self.assertEqual(self.gate(root,[proc])['state'],'waiting')
            proc.update(args=('/usr/bin/sleep','10'),cwd='/tmp')
            self.assertEqual(self.gate(root,[proc])['state'],'ready')

    def test_table19_waits_through_all_training_and_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture_gate(root)
            rel=next(p for n,p in C.STATUS_DEPENDENCIES if n=='table19')
            C.write(root/rel,{'state':'waiting_or_running','trained':['all'],'active':[]})
            self.assertEqual(self.gate(root)['state'],'waiting')
            C.write(root/rel,{'state':'completed'})
            self.assertEqual(self.gate(root)['state'],'ready')
            proc=self.proc(root,'table19_same_schedule_v1_1','run_table19_gpu23.py')
            self.assertEqual(self.gate(root,[proc])['state'],'waiting')

    def test_abnormal_terminal_states_pass_only_when_released(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture_gate(root)
            rel=next(p for n,p in C.STATUS_DEPENDENCIES if n=='B_new900')
            for state in ('completed_with_held_policies','completed_with_reference_mismatch',
                          'completed_with_recorded_failures','stopped','verification_failed','failed'):
                C.write(root/rel,{'state':state})
                self.assertEqual(self.gate(root)['state'],'ready',state)
                proc=self.proc(root,C.B_PACKAGE,'evaluate_worker.py')
                self.assertEqual(self.gate(root,[proc])['state'],'waiting',state)
                with (root/C.B_OUT/'.queue.lock').open('a+b') as f:
                    fcntl.flock(f,fcntl.LOCK_EX)
                    self.assertEqual(self.gate(root)['state'],'waiting',state)
            (root/rel).unlink()
            self.assertEqual(self.gate(root)['state'],'waiting')

    def test_exports_need_inactivity_not_coverage_or_success_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture_gate(root)
            for folder in ('exp_ROUTE_EXPORT_CPU_v1_1',C.FINAL_EXPORT_V1_OUT):
                C.write(root/folder/'status.json',{'state':'verification_failed','coverage_complete':False,'error_count':11})
                self.assertFalse((root/folder/'FINAL_EXPORT_COMPLETE.json').exists())
            # New900 primary/secondary completion files likewise are not CPU locks.
            self.assertFalse((root/C.NEW_OUT/'PRIMARY_COMPLETE.json').exists())
            self.assertEqual(self.gate(root)['state'],'ready')
            with (root/C.FINAL_EXPORT_V1_OUT/'.export.lock').open('a+b') as f:
                fcntl.flock(f,fcntl.LOCK_EX)
                self.assertEqual(self.gate(root)['state'],'waiting')

    def test_readonly_new_export_check_does_not_register_a_dependency(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture_gate(root)
            C.write(root/C.FINAL_EXPORT_V1_1_OUT/'preflight.json',{'state':'passed'})
            C.write(root/C.FINAL_EXPORT_V1_1_OUT/'HANDOFF_CHECK.json',{'state':'not_started'})
            self.assertEqual(self.gate(root)['state'],'ready')
            C.write(root/C.FINAL_EXPORT_V1_1_OUT/'launch.json',{'pid':99999})
            self.assertEqual(self.gate(root)['state'],'waiting')

    def handoff_fixture(self,root):
        old=root/C.FINAL_EXPORT_V1_OUT;new=root/C.FINAL_EXPORT_V1_1_OUT
        C.write(old/'status.json',{'state':'waiting_dependencies'})
        C.write(old/'launch.json',{'pid':7777})
        C.write(root/'route_export_final_cpu_v1/PACKAGE_SHA256.json',{'files':{'fixture.py':'fixture'}})
        h=dict(state='completed',old_output=C.FINAL_EXPORT_V1_OUT,old_package='route_export_final_cpu_v1',
            old_package_manifest_sha256=C.sha(root/'route_export_final_cpu_v1/PACKAGE_SHA256.json'),
            old_status_sha256=C.sha(old/'status.json'),old_launch_sha256=C.sha(old/'launch.json'),
            old_pid=7777,old_pid_start_ticks=100,old_cmdline=[sys.executable,'-B','-u',
                str(root/'route_export_final_cpu_v1/export_routes.py'),'--root',str(root),'--phase','export','--lock-fd','3'],
            old_cwd=str(root),old_exit_verified=True,old_locks_released={'.queue.lock':True,'.export.lock':True},
            new_output=C.FINAL_EXPORT_V1_1_OUT,new_version='route_export_final_cpu_v1_1_20261202',stopped_at='fixture')
        C.write(new/'HANDOFF_COMPLETE.json',h);C.write(new/'status.json',{'state':'stopped'})
        return h

    def test_handoff_is_hash_bound_and_old_and_new_processes_must_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture_gate(root);self.handoff_fixture(root)
            self.assertEqual(self.gate(root)['state'],'ready')
            proc=self.proc(root,'route_export_final_cpu_v1','export_routes.py',pid=7777)
            self.assertEqual(self.gate(root,[proc])['state'],'waiting')
            proc.update(pid=7778,start_ticks=200)
            self.assertEqual(self.gate(root,[proc])['state'],'waiting')
            proc=self.proc(root,'route_export_final_cpu_v1_1','export_routes.py',pid=8888)
            self.assertEqual(self.gate(root,[proc])['state'],'waiting')
            C.write(root/C.FINAL_EXPORT_V1_OUT/'status.json',{'state':'waiting_dependencies','changed':True})
            self.assertEqual(self.gate(root)['state'],'waiting')

    def test_unverified_replacement_does_not_suppress_old_waiting(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture_gate(root)
            C.write(root/C.FINAL_EXPORT_V1_OUT/'status.json',{'state':'waiting_dependencies'})
            C.write(root/C.FINAL_EXPORT_V1_1_OUT/'status.json',{'state':'completed'})
            self.assertEqual(self.gate(root)['state'],'waiting')

    def test_export_v1_1_first_registration_without_old_queue(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture_gate(root)
            (root/C.FINAL_EXPORT_V1_OUT/'status.json').unlink()
            C.write(root/C.FINAL_EXPORT_V1_1_OUT/'status.json',{'state':'stopped'})
            self.assertEqual(self.gate(root)['state'],'ready')
            proc=self.proc(root,'route_export_final_cpu_v1','export_routes.py')
            self.assertEqual(self.gate(root,[proc])['state'],'waiting')
            with (root/C.FINAL_EXPORT_V1_OUT/'.queue.lock').open('a+b') as f:
                fcntl.flock(f,fcntl.LOCK_EX)
                self.assertEqual(self.gate(root)['state'],'waiting')

    def test_prior_timer_check_only_is_allowed_but_registration_and_process_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture_gate(root)
            C.write(root/C.PRIOR_TIMING_OUT/'check.json',{'state':'passed'})
            C.write(root/C.PRIOR_TIMING_OUT/'plan.json',{'package_id':'fixture'})
            self.assertTrue(C.prior_timing_guard(root,processes=[])['ready'])
            self.assertEqual(self.gate(root)['state'],'ready')
            proc=self.proc(root,'abc_planning_time_cpu_v1','timing.py')
            self.assertFalse(C.prior_timing_guard(root,processes=[proc])['ready'])
            self.assertEqual(self.gate(root,[proc])['state'],'waiting')
            C.write(root/C.PRIOR_TIMING_OUT/'launch.json',{'pid':4242})
            self.assertFalse(C.prior_timing_guard(root,processes=[])['ready'])

    def test_prior_timer_lock_blocks_start_without_touching_its_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/C.OUT;out.mkdir();old=root/C.PRIOR_TIMING_OUT;old.mkdir()
            with (old/'.queue.lock').open('a+b') as held:
                fcntl.flock(held,fcntl.LOCK_EX)
                before={p.name:p.read_bytes() for p in old.iterdir()}
                with patch.object(T,'check',return_value=out),patch.object(T.subprocess,'Popen') as popen:
                    with self.assertRaisesRegex(RuntimeError,'Existing planning-time v1'):
                        T.launch(root)
                popen.assert_not_called()
                self.assertEqual({p.name:p.read_bytes() for p in old.iterdir()},before)

    def test_v1_1_empty_or_check_only_output_allows_start(self):
        for check_only in (False,True):
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);out=root/C.OUT;out.mkdir();old=root/'exp_ABC_PLANNING_TIME_CPU_v1_1';old.mkdir()
                if check_only:
                    C.write(old/'plan.json',{'package_id':'prior-check'})
                    C.write(old/'check.json',{'state':'passed'})
                before={p.name:p.read_bytes() for p in old.iterdir()}
                with patch.object(T,'check',return_value=out),patch.object(C,'process_snapshot',return_value=([],[])),\
                     patch.object(T.subprocess,'Popen',return_value=types.SimpleNamespace(pid=989898)) as popen,\
                     contextlib.redirect_stdout(io.StringIO()):
                    T.launch(root)
                popen.assert_called_once()
                self.assertEqual(C.read(out/'launch.json')['pid'],989898)
                self.assertEqual({p.name:p.read_bytes() for p in old.iterdir()},before)

    def test_v1_1_registration_files_each_block_start(self):
        for name in ('launch.json','status.json','COMPLETE.json'):
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);out=root/C.OUT;out.mkdir();old=root/'exp_ABC_PLANNING_TIME_CPU_v1_1';old.mkdir()
                C.write(old/name,{'state':'fixture','pid':4242})
                before={p.name:p.read_bytes() for p in old.iterdir()}
                with patch.object(T,'check',return_value=out),patch.object(C,'process_snapshot',return_value=([],[])),\
                     patch.object(T.subprocess,'Popen') as popen:
                    with self.assertRaisesRegex(RuntimeError,'Existing planning-time v1/v1.1'):
                        T.launch(root)
                popen.assert_not_called()
                self.assertEqual({p.name:p.read_bytes() for p in old.iterdir()},before)

    def test_v1_1_process_or_held_lock_blocks_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/C.OUT;out.mkdir();old=root/'exp_ABC_PLANNING_TIME_CPU_v1_1';old.mkdir()
            proc=self.proc(root,'abc_planning_time_cpu_v1_1','timing.py')
            with patch.object(T,'check',return_value=out),patch.object(C,'process_snapshot',return_value=([proc],[])),\
                 patch.object(T.subprocess,'Popen') as popen:
                with self.assertRaisesRegex(RuntimeError,'Existing planning-time v1/v1.1'):T.launch(root)
            popen.assert_not_called()
            with (old/'.queue.lock').open('a+b') as held:
                fcntl.flock(held,fcntl.LOCK_EX)
                with patch.object(T,'check',return_value=out),patch.object(C,'process_snapshot',return_value=([],[])),\
                     patch.object(T.subprocess,'Popen') as popen:
                    with self.assertRaisesRegex(RuntimeError,'Existing planning-time v1/v1.1'):T.launch(root)
                popen.assert_not_called()

    def test_exactly_one_ghost_dependency_removed_remaining_377_unchanged(self):
        prior=C.read(C.PACKAGE/'provenance/v1_1_DEPENDENCIES.json')
        current=C.read(C.PACKAGE/'DEPENDENCIES.json')
        removed=prior['abc_relaxed_b124_cpu_v1'].pop('verification/independent_review.json')
        self.assertEqual(removed,'78f54957e8dc8e074be723ab6c5d96c88d9f6fafb2a6d0ed7604301efeb1c91c')
        self.assertEqual(current,prior)
        self.assertEqual(sum(len(v) for v in current.values()),377)

    def test_prior_v1_1_release_files_are_unchanged(self):
        original=C.PACKAGE.parent/'abc_planning_time_cpu_v1_1'
        if not original.exists():self.skipTest('Prior v1.1 is not included in standalone install.')
        recorded=C.read(C.PACKAGE/'provenance/v1_1_release_tree_sha256.json')
        self.assertEqual(len(recorded),21)
        for rel,expected in recorded.items():self.assertEqual(C.sha(original/rel),expected,rel)

    def test_process_parser_and_generic_descendant(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);procroot=root/'proc';p=procroot/'13579';p.mkdir(parents=True)
            args=[sys.executable,str(root/'controls_same_schedule_v1/run_controls_gpu23.py'),'--root',str(root)]
            (p/'cmdline').write_bytes(('\0'.join(args)+'\0').encode())
            # Linux fields3..22: state,ppid, then18 numbers including starttime.
            tail=['S','1']+['0']*17+['12345']
            (p/'stat').write_text('13579 (python) '+' '.join(tail))
            (p/'cwd').symlink_to(root)
            processes,errors=C.process_snapshot(procroot)
            self.assertFalse(errors);self.assertEqual(processes[0]['start_ticks'],12345)
            processes.append(dict(pid=13580,args=('/usr/bin/python','-c','from multiprocessing.spawn import spawn_main; spawn_main()'),cwd=str(root),ppid=13579,start_ticks=12346))
            self.assertEqual(C.dependency_processes(root,'controls',root/C.CONTROLS_OUT,processes),[13579,13580])

    def test_index_zero_selection_and_manifest_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rr=[]
            for pattern in range(18):
                for tier in range(1,6):
                    for i in range(10):rr.append(dict(pattern=f'p{pattern}',tier=f'tier_{tier}',
                        map_id=f'replication/p{pattern}_tier{tier}_{i:03}_active3x4.npy',
                        map_sha256='fixture_sha',initial_pair_id='fixture_pair'))
            C.csv_write(root/C.NEW_OUT/'evaluation_manifest900.csv',list(reversed(rr)))
            chosen=C.selected_records(root);self.assertEqual(len(chosen),90)
            self.assertTrue(all('_000_' in r['map_id'] for r in chosen))
            plan={'manifest_sha256':C.sha(root/C.NEW_OUT/'evaluation_manifest900.csv'),'maps':chosen}
            self.assertEqual(C.frozen_records(root,plan),chosen)
            C.csv_write(root/C.NEW_OUT/'evaluation_manifest900.csv',rr)
            with self.assertRaisesRegex(RuntimeError,'manifest changed'):C.frozen_records(root,plan)

    def test_reference_raw_and_refined_both_required(self):
        reference={s:dict(success=1,T=10.,L=4.) for s in ('Raw','Refined')}
        W.compare(reference,reference)
        changed=json.loads(json.dumps(reference));changed['Refined']['L']+=3e-6
        with self.assertRaises(RuntimeError):W.compare(changed,reference)
        changed=json.loads(json.dumps(reference));changed['Raw']['success']=0
        with self.assertRaises(RuntimeError):W.compare(changed,reference)

    def test_failure_scores_preserved(self):
        value=W.native_scores({'is_success':False,'fixed_cap_completion_score_sec':100.,
            'fixed_cap_weighted_first_visit_latency_sec':75.},{})
        self.assertEqual(value,dict(success=0,T=100.,L=75.))

    def test_missing_candidate_does_not_stop_following_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/C.OUT;out.mkdir();C.write(out/'plan.json',{'package_id':'fixture'})
            called=[]
            def run(args,**kwargs):
                candidate=args[args.index('--candidate')+1];called.append(candidate)
                return types.SimpleNamespace(returncode=1 if candidate=='B1_seed8' else 0)
            with patch.object(T,'verify_package',return_value='fixture'),patch.object(T,'completion_gate',return_value={'state':'ready'}),\
                 patch.object(T,'CANDIDATES',['B1_seed8','BCD']),patch.object(T.subprocess,'run',side_effect=run),\
                 patch.object(T,'upload'),contextlib.redirect_stdout(io.StringIO()):
                T.supervise(root,1)
            self.assertEqual(called,['B1_seed8','BCD'])
            receipt=C.read(out/'COMPLETE.json')
            self.assertEqual(receipt['state'],'completed_with_failures')
            self.assertEqual([r['candidate'] for r in receipt['failures']],['B1_seed8'])

    def test_duplicate_start_never_spawns_second_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/C.OUT;out.mkdir()
            with (out/'.queue.lock').open('a+b') as held:
                fcntl.flock(held,fcntl.LOCK_EX)
                with patch.object(T,'check',return_value=out),patch.object(T.subprocess,'Popen') as popen,\
                     contextlib.redirect_stdout(io.StringIO()) as output:
                    T.launch(root)
                popen.assert_not_called();self.assertIn('ALREADY RUNNING',output.getvalue())

    def test_each_repeat_executes_again_and_completed_pair_is_resumed(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/C.OUT;out.mkdir();arr=np.ones((2,2),dtype=np.uint8)
            np.save(root/'artificial.npy',arr)
            rec=dict(map_id='artificial_fixture',map_sha256=W.hash_array(arr),initial_pair_id='fixture_pair',path=str(root/'artificial.npy'))
            C.write(out/'plan.json',{'package_id':'fixture'})
            reference={s:dict(success=1,T=10.,L=4.) for s in ('Raw','Refined')};calls=[]
            def executor(rec,a):calls.append(rec['map_id']);return reference
            with patch.object(W,'verify_package',return_value='fixture'),patch.object(W,'frozen_records',return_value=[rec]),\
                 patch.object(W,'load_executor',return_value=executor),patch.object(W,'expected',return_value=reference) as expected,\
                 patch.object(W,'completion_gate',return_value={'state':'ready'}),contextlib.redirect_stdout(io.StringIO()):
                W.run(root,'BCD',1);W.run(root,'BCD',1)
            self.assertEqual(calls,['artificial_fixture']*3)
            expected.assert_called_once()
            receipt=C.read(out/'measurements'/W.task_id('BCD',rec)/'complete.json')
            self.assertEqual(receipt['repetitions'],3)

    def test_prior_v1_tree_is_byte_unchanged(self):
        original=C.PACKAGE.parent/'abc_planning_time_cpu_v1'
        if not original.exists():self.skipTest('Original v1 is not included in standalone v1.1 install.')
        recorded=C.read(C.PACKAGE/'provenance/v1_full_tree_sha256.json')
        actual={p.relative_to(original).as_posix():C.sha(p) for p in original.rglob('*') if p.is_file()}
        self.assertEqual(actual,recorded)

if __name__=='__main__':unittest.main()
