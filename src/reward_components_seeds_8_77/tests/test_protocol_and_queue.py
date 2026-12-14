from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace
from copy import deepcopy
from unittest.mock import patch
import ast
import importlib
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest

P = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P))
import table19_training as T
import table19_common as C
import table19_gates as G
import run_table19_gpu23 as R


class ProtocolTests(unittest.TestCase):
    def test_native_hashes_match_report(self):
        evidence = C.read(P/'provenance/training_sources.json')
        for case, record in evidence['cases'].items():
            self.assertEqual(len(record['runtime_hashes']), 9)
            for name, expected in record['runtime_hashes'].items():
                self.assertEqual(C.sha(P/'runtime'/case/name), expected)

    def test_each_job_fresh_identical_config(self):
        for case, seed in R.MATRIX:
            job = T.build_job_template(case, seed)
            self.assertEqual(T.validate_job_configuration(job), (6,seed))
            self.assertEqual(job['settings']['checkpoint_every_timesteps'],200000)
            self.assertEqual(job['settings']['ppo']['learning_rate_initial'],.00025)
            self.assertEqual(job['spec']['reward_horizon_ablation']['ablation'],case)
            altered = deepcopy(job)
            altered['settings']['ppo']['gamma'] = .99
            with self.assertRaises(RuntimeError):
                T.validate_job_configuration(altered)

    def test_native_continuation_patch_exact_sites(self):
        for case in ('NTERM','NCOV'):
            source=(P/'runtime'/case/(T.C.TRAINER+'.py')).read_text()
            patched,diff=T.C.patch_train_sb3(source)
            ast.parse(patched,feature_version=(3,10))
            self.assertNotIn('model = SaveAfterUpdate(**common)',patched)
            self.assertIn('reset_num_timesteps=False',patched)
            self.assertEqual(patched.count('_ext_assert('),2)
            self.assertIn('source_episodes',patched)

    def test_stage_steps_and_epoch_counts(self):
        self.assertEqual(T.ACTUAL_TARGETS,(5005312,20004864,40001536))
        self.assertEqual(tuple((n//8192)*4 for n in T.ACTUAL_TARGETS),(2444,9768,19532))
        for target in T.TARGETS:
            source=T.build_job_template('NTERM',8)
            job=dict(case_dir='/tmp/test',spec=dict(source['spec'],nrg1_protocol_sha256='x'),
                     settings=source['settings'],status=dict(actual_timesteps=5005312,episodes=500,
                     ppo_epoch_counter=2444),source_model_sha256='a')
            _,settings=T.C.extension_config(job,target,5000000)
            self.assertEqual(settings['ppo']['learning_rate_initial'],5e-5)
            self.assertEqual(settings['ppo']['learning_rate_floor'],5e-5)

    def test_original_metric_and_reward_functions_verbatim(self):
        def funcs(path):
            source=path.read_text()
            return {x.name:ast.get_source_segment(source,x) for x in ast.parse(source).body
                    if isinstance(x,ast.FunctionDef)}
        new=funcs(P/'native_evaluation_reference.py')
        for name,file in [('audit_reward','ablation_runtime.py'),('evaluate_one','ablation_evaluation.py'),
                          ('validate_row','ablation_evaluation.py'),('audit_step','b124_engine.py'),
                          ('normalized_budget','b124_engine.py')]:
            self.assertEqual(new[name],funcs(P/'provenance/original_seed42_engine'/file)[name])

    def test_python310_syntax(self):
        for path in P.rglob('*.py'):
            if '__pycache__' not in path.parts:
                ast.parse(path.read_text(encoding='utf-8-sig'),feature_version=(3,10))

    def test_cpu_and_gpu_environment(self):
        job=dict(gpu_uuid='GPU-two')
        self.assertEqual(R.worker_env(job,'train')['CUDA_VISIBLE_DEVICES'],'GPU-two')
        self.assertEqual(R.worker_env(job,'test')['CUDA_VISIBLE_DEVICES'],'')
        self.assertEqual(R.worker_env(job,'test')['OMP_NUM_THREADS'],'4')
        self.assertEqual(R.worker_env(job,'check')['OMP_NUM_THREADS'],'1')

    def test_status_updated_at_collision(self):
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)/'status.json'
            C.update_status(p,dict(updated_at='old',state='running'),updated_at='new',phase='pilot')
            value=C.read(p)
            self.assertEqual(value['phase'],'pilot')
            self.assertNotIn(value['updated_at'],('old','new'))

    def test_upload_missing_tree_is_warning_only(self):
        with tempfile.TemporaryDirectory() as root:
            root=Path(root)
            C.write(root/'status.json',dict(state='running'))
            (root/'resume').mkdir()
            (root/'resume'/'secret.json').write_text('never include')
            (root/'maps').mkdir()
            with patch('table19_common.os.walk',wraps=os.walk):
                self.assertTrue(C.make_upload(root))
            from zipfile import ZipFile
            with ZipFile(root/'NEXT_UPLOAD.zip') as z:
                self.assertNotIn('resume/secret.json',z.namelist())
            with patch('table19_common.zipfile.ZipFile',side_effect=OSError('vanished')):
                self.assertFalse(C.make_upload(root))

    def test_native_reward_and_budget_with_real_numpy(self):
        # Separate interpreter per case avoids native-module name collisions.
        program='''
import sys,json,importlib
from pathlib import Path
from types import SimpleNamespace
package=Path(sys.argv[1]);case=sys.argv[2]
sys.path.insert(0,str(package));sys.path.insert(0,str(package/'runtime'/case))
import cost11_ablation_generated_core as core
import core_ch4_bounded_b6 as base
from native_evaluation_reference import audit_reward
from table19_training import _native_budget_check
cfg=base.ExperimentEnvConfig(**json.load(open(package/'templates'/(case+'.json')))['spec']['environment'])
factory=core.wrap_factory(base.ExperimentCore)
trainer=SimpleNamespace(make_core=factory,ExperimentEnvConfig=base.ExperimentEnvConfig)
rt=SimpleNamespace(core=core,cfg=cfg,trainer=trainer)
print(json.dumps(dict(reward=audit_reward(rt,case),budget=_native_budget_check(rt,dict(environment=vars(cfg)),8))))
'''
        for case in ('NTERM','NCOV'):
            answer=subprocess.run([sys.executable,'-c',program,str(P),case],capture_output=True,text=True)
            self.assertEqual(answer.returncode,0,answer.stderr)
            self.assertEqual(json.loads(answer.stdout)['reward']['scalar_checks'],18)


class FakeProcess:
    def __init__(self,pid):self.pid,self.code=pid,None
    def poll(self):return self.code


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.calls=[]
        self.receipts=set()
        self.b_ready=False
        self.cpu_ready=True
        self.gpu_busy=set()
        self.jobs=[dict(job_id=f'{c}_seed{s}',case=c,seed=s,physical_gpu=2 if s==8 else 3,
                       gpu_uuid='GPU-'+str(2 if s==8 else 3)) for c,s in R.MATRIX]
        plan=dict(suite_root='/no-server',b_plan_sha256='frozen',jobs=self.jobs)
        def spawn(plan,j,phase):
            p=FakeProcess(len(self.calls)+1)
            self.calls.append((j['job_id'],phase,p))
            return p,dict(pid=p.pid)
        def b(*args):return G.gate('ready' if self.b_ready else 'waiting','B pending')
        def gpu(uuid,physical):return G.gate('waiting' if physical in self.gpu_busy else 'ready','GPU')
        def cpu(*args):return G.gate('ready' if self.cpu_ready else 'waiting','CPU')
        self.q=R.Queue(plan,spawn,b,gpu,cpu,lambda j,p:(j['job_id'],p) in self.receipts)

    def finish(self,item,code=0):
        name,phase,p=item
        p.code=code
        if code==0:self.receipts.add((name,phase))

    def pass_checks(self):
        for _ in self.jobs:
            self.q.tick();self.finish(self.calls[-1])
        self.q.tick()

    def test_wait_then_parallel_two_gpus_then_next_stage(self):
        self.pass_checks()
        self.assertEqual(len(self.calls),4)
        self.b_ready=True
        self.q.tick()
        trains=[x for x in self.calls if x[1]=='train']
        self.assertEqual([x[0] for x in trains],['NTERM_seed8','NTERM_seed77'])
        self.q.tick()
        self.assertEqual(len(self.calls),6)
        self.finish(trains[0]);self.cpu_ready=False;self.q.tick()
        self.assertIn(('NCOV_seed8','train'),[(n,p) for n,p,_ in self.calls])
        self.assertNotIn(('NCOV_seed77','train'),[(n,p) for n,p,_ in self.calls])

    def test_busy_gpu_never_dispatched(self):
        self.pass_checks();self.b_ready=True;self.gpu_busy={2};self.q.tick()
        self.assertEqual([x[0] for x in self.calls if x[1]=='train'],['NTERM_seed77'])

    def test_training_failure_globally_pauses_new_training(self):
        self.pass_checks();self.b_ready=True;self.q.tick()
        tr=[x for x in self.calls if x[1]=='train']
        self.finish(tr[0],1);self.q.tick()
        self.assertTrue(self.q.status()['training_paused'])

        self.assertIsNone(tr[1][2].poll())
        self.finish(tr[1]);self.q.tick()
        self.assertFalse(any(x[0].startswith('NCOV') and x[1]=='train' for x in self.calls))

    def test_evaluation_failure_keeps_training_queue_advancing(self):
        self.pass_checks();self.b_ready=True;self.q.tick()
        tr=[x for x in self.calls if x[1]=='train']
        self.finish(tr[0]);self.q.tick()
        tests=[x for x in self.calls if x[1]=='test'];self.assertEqual(len(tests),1)
        self.finish(tests[0],1);self.q.tick()
        self.assertTrue(self.q.status()['evaluation_paused'])
        self.assertFalse(self.q.status()['training_paused'])
        running_ncov=next(x for x in self.calls if x[:2]==('NCOV_seed8','train'))
        self.assertIsNone(running_ncov[2].poll())
        self.finish(tr[1]);self.q.tick()
        self.assertIn(('NCOV_seed77','train'),[(n,p) for n,p,_ in self.calls])
        self.assertEqual(len([x for x in self.calls if x[1]=='test']),1)
        for item in self.calls:
            if item[1] == 'train' and item[2].poll() is None:
                self.finish(item)
        self.q.tick()
        self.assertEqual(len(self.q.done['train']),4)
        self.assertTrue(self.q.status()['evaluation_paused'])
        self.assertFalse(self.q.status()['training_paused'])

    def test_dependency_failure_holds_only_evaluation_and_recovers(self):
        self.pass_checks();self.b_ready=True;self.q.tick()
        trains=[x for x in self.calls if x[1]=='train'];self.finish(trains[0])
        self.q.cpu_gate=lambda *x:G.gate('failed','prior CPU failed')
        self.q.tick()
        self.assertFalse(self.q.status()['evaluation_paused'])
        self.assertFalse(self.q.status()['training_paused'])
        self.assertEqual(self.q.failures,[])
        self.assertEqual(self.q.gates['CPU']['state'],'waiting')
        self.assertEqual(self.q.gates['CPU']['observed_state'],'failed')
        self.assertIn(('NCOV_seed8','train'),[(n,p) for n,p,_ in self.calls])
        self.assertFalse(any(p=='test' for _,p,_ in self.calls))
        self.q.cpu_gate=lambda *x:G.gate('ready','resolved')
        self.q.tick()
        self.assertIn(('NTERM_seed8','test'),[(n,p) for n,p,_ in self.calls])

    def test_dependency_exception_and_unknown_state_do_not_fail_gpu_queue(self):
        self.pass_checks();self.b_ready=True;self.q.tick()
        trains=[x for x in self.calls if x[1]=='train'];self.finish(trains[0])
        def broken(*args):raise OSError('state file disappeared')
        self.q.cpu_gate=broken
        self.q.tick()
        self.assertEqual(self.q.failures,[])
        self.assertEqual(self.q.gates['CPU']['state'],'waiting')
        self.finish(trains[1])
        self.q.cpu_gate=lambda *a:dict(state='unrecognized',reason='unknown')
        self.q.tick()
        self.assertEqual(self.q.failures,[])
        self.assertEqual(self.q.gates['CPU']['observed_state'],'unrecognized')
        self.assertIn(('NCOV_seed77','train'),[(n,p) for n,p,_ in self.calls])


class IntegrationTests(unittest.TestCase):
    def test_prior_version_training_is_never_duplicated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            G.require_no_prior_table19_work(root)
            old=root/'exp_TABLE19_MATCHED_40M_seed8_77_gpu23_v1'
            marker=old/'NTERM_seed8'/'train_process.json'
            C.write(marker,dict(pid=12345,role='test fixture'))
            before=C.sha(marker)
            with self.assertRaisesRegex(RuntimeError,'no automatic rerun'):
                G.require_no_prior_table19_work(root)
            self.assertEqual(C.sha(marker),before)

    def test_prior_version_live_queue_lock_blocks_second_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            old=root/'exp_TABLE19_MATCHED_40M_seed8_77_gpu23_v1'
            with C.lock(old/'.run.lock'):
                with self.assertRaisesRegex(RuntimeError,'lock is held'):
                    G.require_no_prior_table19_work(root)
            G.require_no_prior_table19_work(root)

    def test_all_six_b_training_receipts_required_before_gpu_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);broot=root/C.B_OUT
            jobs=[]
            for budget in (1,2,4):
                for seed in (8,77):
                    name=f'B{budget}_seed{seed}';folder=broot/name
                    folder.mkdir(parents=True)
                    model=folder/'final.zip';model.write_bytes(b'synthetic checkpoint fixture')
                    jobs.append(dict(job_id=name,job_dir=str(folder),B=budget,seed=seed,
                                     physical_gpu=2 if seed==8 else 3))
                    value=dict(state='completed',job_id=name,B=budget,seed=seed,
                               actual_timesteps=40001536,status=dict(ppo_epoch_counter=19532),
                               final_model=str(model),final_model_sha256=C.sha(model))
                    if name!='B4_seed77':C.write(folder/'training_result.json',value)
                    else:last=folder/'training_result.json';last_value=value
            C.write(broot/'plan.json',dict(jobs=jobs))
            C.write(broot/'status.json',dict(training_paused=False,evaluation_paused=True))
            observed=G.inspect_b_training(root,C.sha(broot/'plan.json'))
            self.assertEqual(observed['state'],'waiting')
            self.assertEqual(observed['pending'],['B4_seed77'])
            C.write(last,last_value)
            self.assertEqual(G.inspect_b_training(root)['state'],'ready')
            G.verify_b_checkpoint_hashes(root)
            last_value['actual_timesteps']=39999999;C.write(last,last_value)
            self.assertEqual(G.inspect_b_training(root)['state'],'failed')

    def cpu_fixture(self,root):
        from prior_cpu_gate import BASELINE_OUT,BETA_OUT
        C.write(root/BETA_OUT/'status.json',dict(state='completed'))
        base=root/BASELINE_OUT
        C.write(base/'auto_status.json',dict(state='completed',
                completed_phases=['sweep-validation','sweep-test']))
        for phase,count in [('sweep-validation',180),('sweep-test',1220)]:
            C.write(base/phase/'status.json',dict(state='completed',maps=count))
        for name in ('.auto_queue.lock','.run.lock'):(base/name).write_bytes(b'')
        selectors=root/'exp_SELECTORS_CPU_v2'
        C.write(selectors/'status.json',dict(state='completed'))
        (selectors/'.queue.lock').write_bytes(b'')
        C.write(root/C.B_OUT/'status.json',dict(state='waiting_or_running',
                active=[dict(job_id='B2_seed8',phase='train')]))
        C.write(root/'exp_JLS_PORTFOLIO_CPU_v2'/'auto_status.json',dict(state='stopped'))

    def test_cpu_ready_without_b_final_receipts_or_jls_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.cpu_fixture(root)
            before={p.relative_to(root).as_posix():C.sha(p) for p in root.rglob('*') if p.is_file()}
            with patch('queue_guard_reference.inspect_cpu_dependencies',return_value=G.gate('ready','fixture')):
                self.assertEqual(G.inspect_cpu(root)['state'],'ready')
            after={p.relative_to(root).as_posix():C.sha(p) for p in root.rglob('*') if p.is_file()}
            self.assertEqual(before,after)

    def test_stopped_or_unreadable_selector_is_waiting_not_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.cpu_fixture(root)
            path=root/'exp_SELECTORS_CPU_v2'/'status.json'
            with patch('queue_guard_reference.inspect_cpu_dependencies',return_value=G.gate('ready','fixture')):
                for content in ('{"state":"stopped","error":"fixture"}', '{bad json'):
                    path.write_text(content)
                    self.assertEqual(G.inspect_cpu(root)['state'],'waiting')

    def test_B_status_waits_without_turning_into_worker_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.cpu_fixture(root);path=root/C.B_OUT/'status.json'
            with patch('queue_guard_reference.inspect_cpu_dependencies',return_value=G.gate('ready','fixture')):
                for state in ('waiting_or_running','running','completed','waiting_cpu','waiting'):
                    C.write(path,dict(state=state,active=[dict(phase='train')]))
                    self.assertEqual(G.inspect_cpu(root)['state'],'ready')
                for value in (dict(state='stopped'),dict(state='failed'),dict(state='unknown'),
                              dict(state='running',active=[dict(phase='test')]),
                              dict(state='running',active=[dict(phase='check')]),
                              dict(state='running',active='bad'),['not-object']):
                    C.write(path,value)
                    self.assertEqual(G.inspect_cpu(root)['state'],'waiting')
                path.write_text('{bad json')
                self.assertEqual(G.inspect_cpu(root)['state'],'waiting')
                path.unlink()
                self.assertEqual(G.inspect_cpu(root)['state'],'waiting')

    def test_active_b_cpu_subprocess_yields_at_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.cpu_fixture(root)
            script=root/'run_b124_gpu23.py'
            script.write_text('import sys\nprint("READY",flush=True)\nsys.stdin.readline()\n')
            process=subprocess.Popen([sys.executable,str(script),'--worker','test','--plan',
                                      str(root/C.B_OUT/'plan.json')],
                                     stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
            try:
                self.assertEqual(process.stdout.readline().strip(),'READY')
                with patch('queue_guard_reference.inspect_cpu_dependencies',return_value=G.gate('ready','fixture')):
                    observed=G.inspect_cpu(root)
                    self.assertEqual(observed['state'],'waiting')
                    self.assertIn(process.pid,[x['pid'] for x in observed['active']])
            finally:
                process.communicate('release\n',timeout=5)
            with patch('queue_guard_reference.inspect_cpu_dependencies',return_value=G.gate('ready','fixture')):
                self.assertEqual(G.inspect_cpu(root)['state'],'ready')

    def test_worker_cpu_slot_recovers_from_failed_dependency(self):
        observations=[]
        with tempfile.TemporaryDirectory() as tmp:
            states=[G.gate('failed','unreadable prior'),G.gate('ready','released'),G.gate('ready','released')]
            with patch('table19_gates.inspect_cpu',side_effect=states),patch('table19_gates.time.sleep') as sleeper:
                with G.map_cpu_slot(tmp,observations.append):
                    self.assertEqual(observations[0]['state'],'waiting')
                    self.assertEqual(observations[0]['observed_state'],'failed')
                sleeper.assert_called_once_with(15.)

    def test_real_child_lifecycle_wait_to_complete(self):
        # Actual OS processes and receipts, with a deliberately trivial worker.
        # No native trainer is imported and no GPU process is queried or used.
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            stub=root/'stub.py'
            stub.write_text('import json,sys\nfrom pathlib import Path\n'
                            'Path(sys.argv[1]).write_text(json.dumps({"state":"completed"}))\n')
            jobs=[dict(job_id=f'{c}_seed{s}',case=c,seed=s,physical_gpu=2 if s==8 else 3,
                       gpu_uuid='GPU-'+str(2 if s==8 else 3)) for c,s in R.MATRIX]
            calls=[];released=False
            def spawn(plan,j,phase):
                path=root/(j['job_id']+'_'+phase+'.json')
                p=subprocess.Popen([sys.executable,str(stub),str(path)])
                calls.append((j['job_id'],phase,p))
                return p,dict(pid=p.pid)
            def valid(j,phase):return (root/(j['job_id']+'_'+phase+'.json')).is_file()
            q=R.Queue(dict(jobs=jobs,suite_root=str(root),b_plan_sha256='stub'),spawn,
                lambda *a:G.gate('ready' if released else 'waiting','stub B gate'),
                lambda *a:G.gate('ready','stub GPU idle'),lambda *a:G.gate('ready','stub CPU'),valid)
            deadline=time.monotonic()+10
            while len(q.done['check'])<4 and time.monotonic()<deadline:
                q.tick();time.sleep(.01)
            self.assertEqual(len(q.done['check']),4)
            self.assertFalse(any(p=='train' for _,p,_ in calls))
            released=True
            while len(q.done['test'])<4 and time.monotonic()<deadline:
                q.tick();time.sleep(.01)
            self.assertEqual(len(q.done['train']),4)
            self.assertEqual(len(q.done['test']),4)
            self.assertEqual(q.failures,[])
            self.assertEqual(len(calls),12)
            for _,_,p in calls:p.wait()

    def test_shared_cpu_slot_excludes_other_process_and_releases(self):
        import fcntl
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)/'exp_DEC01_CPU_COORDINATION_v1/.cpu.lock'
            with patch('table19_gates.inspect_cpu',return_value=G.gate('ready','test')):
                with G.map_cpu_slot(tmp):
                    program=('import fcntl,sys\nf=open(sys.argv[1],"a+b")\n'
                        'try: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)\n'
                        'except BlockingIOError: sys.exit(3)\n')
                    p=subprocess.run([sys.executable,'-c',program,str(target)])
                    self.assertEqual(p.returncode,3)
                p=subprocess.run([sys.executable,'-c',program,str(target)])
                self.assertEqual(p.returncode,0)

    def test_fixed_full_raw_and_seed42_report(self):
        from table19_report import build_report
        with tempfile.TemporaryDirectory() as tmp:
            result=build_report(dict(output_root=tmp,jobs=[]))
            self.assertEqual(len(result),6)
            full=[r for r in result if r['case']=='FULL']
            self.assertTrue(all(r['n_seeds']==3 for r in full))
            ablation=[r for r in result if r['case']!='FULL']
            self.assertTrue(all(r['n_seeds']==1 and 'J_beta05_mean' not in r for r in ablation))


if __name__=='__main__':
    unittest.main(verbosity=2)
