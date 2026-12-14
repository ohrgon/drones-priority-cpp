"""Protocol risk tests using frozen native cores and temporary metadata.

No trained checkpoint, optimizer, GPU or real map dataset is used here. Native
transition tests are not a substitute for the actual server beta0.5 replay gate.
"""
import ast
from copy import deepcopy
from dataclasses import replace
import csv
import fcntl
import hashlib
import importlib
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
import beta_evaluation as E
import run_beta_cpu_eval as L


class NativeProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.names = ('coverage_core', 'core_ch4', 'core_ch4_bounded_b6',
                     'full_v2_utils', 'c3nt_cost_sweep_generated_core')
        cls.previous = {n: sys.modules.pop(n, None) for n in cls.names}
        sys.path.insert(0, str(PACKAGE / 'runtime' / 'strict'))
        try:
            cls.mods = {n: importlib.import_module(n) for n in cls.names}
        finally:
            sys.path.pop(0)
        cls.native = cls.mods['core_ch4_bounded_b6']
        cls.adapter = cls.mods['c3nt_cost_sweep_generated_core']
        cls.factory = staticmethod(cls.adapter.wrap_factory(cls.native.make_core))
        original = (PACKAGE / 'provenance' / 'original_test8_original.py').read_text()
        funcs = [n for n in ast.parse(original).body if isinstance(n, ast.FunctionDef)
                 and n.name in ('stable_seed', 'initial_condition')]
        if len(funcs) != 2:
            raise AssertionError('Missing unchanged original initial-condition functions')
        scope = dict(hashlib=hashlib, json=json, replace=replace, INITIAL_SEED=20260907)
        exec(compile(ast.Module(body=funcs, type_ignores=[]),
                     'unchanged-MAIN-initial-condition', 'exec'), scope)
        cls.original_initial = staticmethod(scope['initial_condition'])

    @classmethod
    def tearDownClass(cls):
        for name in cls.names:
            sys.modules.pop(name, None)
            if cls.previous[name] is not None:
                sys.modules[name] = cls.previous[name]

    def config(self, beta):
        return self.native.ExperimentEnvConfig(
            mask_mode='progress', detour_budget_max=6, tradeoff_beta=beta,
            initialization='priority_mass', coverage_reward_scale=0.,
            objective_cost_scale=0., success_terminal_reward=0.,
            failure_terminal_penalty=0.)

    def line_map(self, distance):
        array = np.zeros((50, 50), np.uint8)
        array[2, 2] = 1
        array[2, 2 + distance] = 5
        return array

    def rollout(self, beta, distance, heading=1):
        array = self.line_map(distance)
        core = self.factory(self.config(beta))
        core.reset(array, start=(2, 2), heading=heading, seed=42)
        flags = None
        while not core._done:
            self.assertTrue(core.action_masks()[1])
            _, _, term, trunc, _ = core.step(1)
            self.assertFalse(term and trunc)
            flags = (term, trunc)
        core.assert_consistent()
        return core, array, flags

    def test_initial_condition_matches_original_and_does_not_depend_on_beta(self):
        for fixture_seed in range(4):
            array = np.random.default_rng(fixture_seed).integers(0, 6, (50, 50), dtype=np.uint8)
            rec = dict(map_id='initial-fixture-' + str(fixture_seed),
                       sha256=self.mods['full_v2_utils'].array_hash(array))
            expected = None
            for beta in (0., .5, 1.):
                cfg = self.config(beta)
                rt = SimpleNamespace(cfg=cfg, initial=self.mods['core_ch4'])
                got = E.initial_condition(rt, rec, array, cfg)
                self.assertEqual(got, self.original_initial(rt, rec, array))
                if expected is None:
                    expected = got
                self.assertEqual(got, expected)

    def test_beta_does_not_change_observation_or_progress_mask(self):
        array = self.line_map(10)
        observations, masks = [], []
        for beta in (0., .5, 1.):
            core = self.factory(self.config(beta))
            obs, _ = core.reset(array, start=(2, 2), heading=0, seed=42)
            self.assertEqual(set(obs), {'map', 'heading', 'detour_budget'})
            self.assertEqual(obs['map'].shape, (6, 50, 50))
            self.assertEqual(obs['map'].dtype, np.uint8)
            self.assertEqual(obs['detour_budget'].shape, (1,))
            self.assertEqual(obs['detour_budget'].dtype, np.float32)
            self.assertEqual(float(obs['detour_budget'][0]), 0.)
            observations.append(obs); masks.append(core.action_masks().copy())
        for obs in observations[1:]:
            for key in observations[0]:
                np.testing.assert_array_equal(obs[key], observations[0][key])
        for mask in masks:
            np.testing.assert_array_equal(mask, [False, True, False, False])

    def test_success_exactly_at_H_and_endpoint_reward_identity(self):
        for beta in (0., .5, 1.):
            with self.subTest(beta=beta):
                core, array, flags = self.rollout(beta, distance=10)
                row = core.info(final=True)
                self.assertEqual(flags, (True, False))
                self.assertEqual(core.steps, core.max_steps)
                self.assertEqual(core.steps, 10)
                self.assertEqual(row['invalid_action_count'], 0)
                self.assertAlmostEqual(row[E.T], 10 * 16 / 11.462)
                self.assertAlmostEqual(row[E.LW], 5 * row[E.T] / 6)
                fixed = E.compute_fixed_cap_metrics(array, core.first_visit_time,
                            core.elapsed_time_sec, core.max_steps, core.time_turn_sec)
                self.assertAlmostEqual(fixed[E.FIXED_LW], row[E.LW])
                self.assertAlmostEqual(fixed['fixed_cap_completion_score_sec'], row[E.T])
                expected_return = .5 + 2 - 11 * (
                    (1-beta)*row[E.T] + beta*row[E.LW])/(10*16/5.67)
                self.assertAlmostEqual(core.total_return, expected_return)

    def test_unfinished_H_keeps_Lw_undefined_and_C_separate_from_fixed_cap(self):
        core, array, flags = self.rollout(1., distance=11)
        row = core.info(final=True)
        self.assertEqual(flags, (False, True))
        self.assertEqual(row['termination_reason'], 'external_step_cap')
        self.assertEqual(core.steps, 10)
        self.assertTrue(math.isnan(row[E.LW]))
        self.assertIsNone(E._safe(row)[E.LW])
        self.assertAlmostEqual(row['censored_weighted_waiting_time_sec'], 5*row[E.T]/6)
        fixed = E.compute_fixed_cap_metrics(array, core.first_visit_time,
                    core.elapsed_time_sec, core.max_steps, core.time_turn_sec)
        cap = 10*16/5.67
        self.assertAlmostEqual(fixed[E.FIXED_LW], 5*cap/6)
        self.assertAlmostEqual(fixed['fixed_cap_completion_score_sec'], cap)
        self.assertGreater(fixed[E.FIXED_LW], row['censored_weighted_waiting_time_sec'])

    def test_masked_action_is_rejected_without_motion_or_time(self):
        core = self.factory(self.config(0.))
        core.reset(self.line_map(10), start=(2, 2), heading=1, seed=42)
        before = (core.drone_pos, core.heading, core.steps, core.elapsed_time_sec)
        with self.assertRaises(RuntimeError):
            core.step(0)
        self.assertEqual(before, (core.drone_pos, core.heading, core.steps, core.elapsed_time_sec))

    def test_original_turn_cost_preserves_90_and_180_degree_equivalence(self):
        straight, _, _ = self.rollout(.5, distance=2, heading=1)
        quarter, _, _ = self.rollout(.5, distance=2, heading=0)
        reverse, _, _ = self.rollout(.5, distance=2, heading=3)
        self.assertAlmostEqual(straight.elapsed_time_sec, 2*16/11.462)
        self.assertAlmostEqual(quarter.elapsed_time_sec, 16/5.67+16/11.462)
        self.assertAlmostEqual(reverse.elapsed_time_sec, quarter.elapsed_time_sec)
        self.assertEqual((quarter.heading, reverse.heading), (1, 1))

    def test_singleton_acknowledgment_is_zero_actions_and_zero_time(self):
        array = np.zeros((50, 50), np.uint8); array[2, 2] = 5
        for beta in (0., 1.):
            core = self.factory(self.config(beta))
            core.reset(array, start=(2, 2), heading=3, seed=42)
            _, reward, term, trunc, _ = core.step(0)
            self.assertEqual((term, trunc), (True, False))
            self.assertEqual((core.steps, core.elapsed_time_sec, core.heading), (0, 0., 3))
            self.assertEqual(reward, 2.)
            self.assertEqual(core.info(final=True)[E.LW], 0.)

    def test_fixed_cap_rejects_wrong_H_and_future_first_visit(self):
        array = self.line_map(10)
        times = np.full((50, 50), np.nan); times[2, 2] = 0
        with self.assertRaises(RuntimeError):
            E.compute_fixed_cap_metrics(array, times, 5., 11, 16/5.67)
        times[2, 12] = 6.
        with self.assertRaises(RuntimeError):
            E.compute_fixed_cap_metrics(array, times, 5., 10, 16/5.67)

    def test_actual_evaluator_keeps_raw_identity_and_failure_metrics(self):
        # Only action selection is replaced. The real evaluator/native core
        # perform every transition and derive all metrics from first visits.
        def unique_action(_model, _obs, mask):
            legal=np.flatnonzero(mask)
            self.assertEqual(len(legal),1)
            action=int(legal[0]); probabilities=np.zeros(4); probabilities[action]=1.
            return action,probabilities
        for beta,distance in ((0.,10),(1.,10),(1.,11)):
            with self.subTest(beta=beta,distance=distance):
                cfg=self.config(beta)
                rt=SimpleNamespace(cfg=cfg,factory=self.factory,core=self.adapter,
                    initial=self.mods['core_ch4'],utils=self.mods['full_v2_utils'])
                array=self.line_map(distance)
                rec=dict(map_id='explicit-native-fixture',sha256=rt.utils.array_hash(array),
                         source='synthetic',split='test',pattern='fixture',tier='fixture')
                job=dict(model=dict(id='fixture_only',beta=beta,training_settings=dict(torch_threads=4)))
                checkpoint=dict(num_timesteps=E.FINAL_STEPS,sha256='fixture_only',
                                strict50m_source_sha256='fixture_lineage_only')
                with patch.object(E,'_policy_action',unique_action):
                    row,trace=E.evaluate_one(rt,job,None,rec,array,checkpoint)
                ic=E.initial_condition(rt,rec,array,cfg)
                E._check_cached(row,trace,job,rec,checkpoint,ic,rt)
                self.assertEqual(row['stage'],'raw_stage1_no_connection_refinement')
                self.assertEqual(row['raw_or_refined'],'Raw')
                self.assertFalse(row['refinement_applied'])
                self.assertEqual(row['optimizer_updates'],0)
                self.assertEqual(row['native_reward_beta'],beta)
                self.assertEqual(row['steps'],10)
                if distance==11:
                    self.assertIsNone(row[E.LW])
                    self.assertIsNone(row['completion_time_sec'])
                    self.assertIsNone(row['raw_Lw_sec'])
                    self.assertGreater(row['censored_weighted_waiting_time_sec'],0)
                else:
                    active=array>0
                    exact=float(np.dot(array[active],trace['first_visit_time_sec'][active])/array.sum())
                    self.assertAlmostEqual(row[E.LW],exact)


class RegisteredInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference=json.loads((PACKAGE/'model_reference.json').read_text())

    def model(self):
        return deepcopy(next(m for m in self.reference['models'] if m['id']=='strict_b0'))

    def checkpoint_fixture(self,folder,changes=None):
        model=self.model()
        data=dict(model['expected_scalars'],
                  strict50m_source_sha256=model['lineage']['source_sha256'],
                  unused_serialized_field={':serialized:':'NOT_A_REAL_SERIALIZED_OBJECT'})
        data.update(changes or {})
        path=folder/'metadata_only_fixture.zip'
        with zipfile.ZipFile(path,'w') as archive:
            archive.writestr('data',json.dumps(data))
            archive.writestr('policy.pth',b'INVALID: do not deserialize in metadata checks')
            archive.writestr('policy.optimizer.pth',b'INVALID: no optimizer load')
        model['checkpoint_sha256']=E._sha(path)
        return path,model

    def test_checkpoint_metadata_check_is_read_only_and_does_not_deserialize(self):
        with tempfile.TemporaryDirectory() as temp:
            path,model=self.checkpoint_fixture(Path(temp))
            before=path.read_bytes()
            result=E.inspect_checkpoint(path,model)
            self.assertEqual(result['num_timesteps'],40_001_536)
            self.assertEqual(result['seed'],42)
            self.assertEqual(path.read_bytes(),before)
            self.assertNotIn('unused_serialized_field',result['inspected_scalars'])

    def test_wrong_checkpoint_hash_step_seed_or_source_is_rejected(self):
        for change in ('hash','step','seed','lineage','updates'):
            with self.subTest(change=change),tempfile.TemporaryDirectory() as temp:
                mutations={'step':{'num_timesteps':5_005_312},'seed':{'seed':77},
                           'lineage':{'strict50m_source_sha256':'0'*64},
                           'updates':{'_n_updates':1}}
                path,model=self.checkpoint_fixture(Path(temp),mutations.get(change))
                if change=='hash':model['checkpoint_sha256']='0'*64
                with self.assertRaises(RuntimeError):E.inspect_checkpoint(path,model)

    def test_beta_mask_observation_and_budget_changes_are_rejected(self):
        for model in self.reference['models']:
            E.validate_environment(model['run_spec'],model['beta'])
        for change in ('beta','mask','capacity','clock'):
            with self.subTest(change=change):
                spec=deepcopy(self.model()['run_spec'])
                if change=='beta':spec['environment']['tradeoff_beta']=.5
                elif change=='mask':spec['environment']['mask_mode']='boundary'
                elif change=='capacity':spec['environment']['detour_budget_max']=0
                else:spec['remaining_step_observation']=True
                with self.assertRaises(RuntimeError):E.validate_environment(spec,0.)

    def test_job_cannot_substitute_a_modified_model_registration(self):
        model=self.model()
        model['beta']=1.
        with self.assertRaisesRegex(RuntimeError,'frozen model reference'):
            E._registered(dict(reference=self.reference,model=model))

    def fixture_manifest(self,folder,rows):
        path=folder/'manifest.csv'
        with path.open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        return path,E._sha(path)

    def original_manifest_rows(self):
        with (PACKAGE/'reference'/'evaluation_manifest1400.csv').open(encoding='utf-8-sig',newline='') as stream:
            return list(csv.DictReader(stream))

    def test_manifest_counts_prevent_synthetic_osm_split_or_duplicate_mixups(self):
        original=self.original_manifest_rows()
        for change in ('source','split','duplicate','stratum'):
            with self.subTest(change=change),tempfile.TemporaryDirectory() as temp:
                rows=deepcopy(original)
                if change=='source':rows[0]['source']='osm'
                elif change=='split':rows[0]['split']='test'
                elif change=='duplicate':rows[-1]=dict(rows[-2])
                else:rows[0]['pattern']='unexpected_pattern'
                path,expected=self.fixture_manifest(Path(temp),rows)
                with self.assertRaises(RuntimeError):E.load_manifest(path,temp,expected,'test')

    def test_manifest_uses_split_column_not_test_directory_prefix(self):
        # Only tiny placeholder files are needed for this metadata helper.
        # No NumPy map is read; real normalized-array SHA is checked later.
        rows=self.original_manifest_rows()
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for row in rows:
                p=root/row['map_id'];p.parent.mkdir(parents=True,exist_ok=True);p.touch()
            path,expected=self.fixture_manifest(root,rows)
            validation=E.load_manifest(path,root,expected,'validation')
            test=E.load_manifest(path,root,expected,'test')
            self.assertEqual(len(validation),180)
            self.assertEqual(len(test),1220)
            self.assertEqual(sum(r['source']=='synthetic' for r in test),720)
            self.assertEqual(sum(r['source']=='osm' for r in test),500)
            self.assertTrue(all(r['map_id'].startswith('test/') for r in validation))
            self.assertFalse({r['map_id'] for r in test}&{r['map_id'] for r in validation})
            with self.assertRaises(RuntimeError):E.load_manifest(path,root,expected,'train')
            with self.assertRaises(RuntimeError):E.load_manifest(path,root,'0'*64,'test')

    def test_force_cpu_rejects_preinitialized_cuda_and_hides_visible_devices(self):
        existing=SimpleNamespace(cuda=SimpleNamespace(is_initialized=lambda:True))
        with patch.dict(sys.modules,{'torch':existing}):
            with self.assertRaisesRegex(RuntimeError,'CUDA was initialized'):E.force_cpu()
        existing.cuda.is_initialized=lambda:False
        with patch.dict(sys.modules,{'torch':existing}),patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'2,3'}):
            E.force_cpu()
            self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'],'')

    def test_evaluator_contains_no_training_optimizer_step_or_model_save_call(self):
        tree=ast.parse((PACKAGE/'beta_evaluation.py').read_text())
        forbidden=[]
        for node in ast.walk(tree):
            if not isinstance(node,ast.Call) or not isinstance(node.func,ast.Attribute):continue
            attr=node.func.attr
            receiver=ast.unparse(node.func.value)
            if attr in ('learn','backward') or (attr in ('step','save','train') and
                    ('optimizer' in receiver or receiver=='model' or receiver=='model.policy')):
                forbidden.append((node.lineno,receiver+'.'+attr))
        self.assertEqual(forbidden,[])


class LauncherGateTests(unittest.TestCase):
    def make_reference_rows(self):
        # Use the actual registered reference schema/values as a positive
        # CSV contract fixture. This does not run a checkpoint or inference.
        ref=json.loads((PACKAGE/'model_reference.json').read_text())
        rows=deepcopy(ref['smoke_reference']['expected_rows'])
        self.assertEqual(len(rows),8)
        self.assertTrue(all('turn_count' in r and 'covered_priority_ratio' in r for r in rows))
        return rows

    def gate_fixture(self, folder, observed):
        directory = folder/'reference_gate'/'test'; directory.mkdir(parents=True)
        with (directory/'raw_per_map.csv').open('w', newline='') as stream:
            writer=csv.DictWriter(stream, fieldnames=list(observed[0]))
            writer.writeheader(); writer.writerows(observed)
        ref=json.loads((PACKAGE/'model_reference.json').read_text())
        model=deepcopy(next(m for m in ref['models'] if m['id']=='strict_b05'))
        return dict(evaluator_job=dict(output_dir=str(directory),model=model,
                    reference=dict(smoke_reference=dict(expected_rows=self.make_reference_rows()))))

    def test_reference_gate_rejects_time_initial_pair_and_membership_changes(self):
        for change in ('time', 'pair', 'duplicate'):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as temp:
                rows=self.make_reference_rows()
                if change=='time': rows[0]['mission_time_sec']=float(rows[0]['mission_time_sec'])+.1
                elif change=='pair': rows[0]['initial_pair_id']='c'*64
                else: rows[-1]=dict(rows[0])
                job=self.gate_fixture(Path(temp),rows)
                with self.assertRaises(RuntimeError): L.check_reference_gate(job)

    def test_exact_eight_reference_rows_pass_and_receipt_binds_csv(self):
        with tempfile.TemporaryDirectory() as temp:
            job=self.gate_fixture(Path(temp),self.make_reference_rows())
            result=L.check_reference_gate(job)
            directory=Path(job['evaluator_job']['output_dir'])
            self.assertEqual(result['state'],'passed')
            self.assertEqual(result['maps'],8)
            self.assertEqual(result['raw_per_map_sha256'],L.sha(directory/'raw_per_map.csv'))
            self.assertTrue((directory.parent/'gate_result.json').is_file())

    def test_cpu_worker_env_overrides_gpu_visibility_without_changing_parent(self):
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES':'2,3'}):
            env=L.worker_env(4)
            self.assertEqual(env['CUDA_VISIBLE_DEVICES'],'')
            self.assertEqual(env['OMP_NUM_THREADS'],'4')
            self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'],'2,3')

    def test_failed_first_worker_prevents_endpoint_process_launches(self):
        with tempfile.TemporaryDirectory() as temp:
            plan=dict(output_root=temp,jobs=[dict(key=k,threads=4) for k in
                      ('reference_gate','strict_b0_test','strict_b1_test')])
            with patch.object(L,'verify_package'), patch.object(L.os,'nice'), \
                 patch.object(L,'make_upload',return_value='fixture.zip'), \
                 patch.object(L.subprocess,'run',return_value=SimpleNamespace(returncode=1)) as run:
                with self.assertRaisesRegex(RuntimeError,'remaining jobs were not started'):
                    L.supervise(plan)
            self.assertEqual(run.call_count,1)
            status=json.loads((Path(temp)/'status.json').read_text())
            self.assertEqual(status['state'],'failed')
            self.assertEqual(status['completed_jobs'],[])

    def test_duplicate_supervisor_is_refused_by_real_output_lock(self):
        with tempfile.TemporaryDirectory() as temp:
            with (Path(temp)/'.run.lock').open('a+') as lock:
                fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
                with self.assertRaisesRegex(RuntimeError,'already owns'):
                    L.supervise(dict(output_root=temp,jobs=[]))


if __name__ == '__main__':
    unittest.main()
