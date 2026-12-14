"""Artificial receipt trees only: no server results, maps, or neural models."""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import assemble_abc_inputs as A
from selection_abc import N18, load_normalized


def put(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if isinstance(data,bytes):path.write_bytes(data)
    else:path.write_text(json.dumps(data,sort_keys=True,indent=2)+'\n')

def csvput(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);A.write_csv(path,rows)

def rec(mid,split='replication'):
    d=dict(map_id=mid,map_sha256=hashlib.sha256(mid.encode()).hexdigest(),source='synthetic',split=split,
        pattern='test_artificial',tier='tier_1',start_r=0,start_c=0,start_heading=0,active_cells=2,
        max_steps=10,time_straight_sec=1.,time_turn_sec=2.)
    d['sha256']=d['map_sha256'];d['initial_pair_id']=A.initial_pair(d);return d


def base_contract(root):
    nr=rec('replication/artificial.npy');vr=rec('validation/artificial.npy','validation')
    models={}
    for phase in A.MAIN_PHASES[2:]:
        family,seed=phase.split('_seed');path='fixture_models/'+phase+'.bin';put(root/path,phase.encode())
        models[phase]=dict(family=family,seed=int(seed),relative_path=path,sha256=A.sha(root/path),step=A.STEP)
    contract=A.Contract('',{nr['map_id']:{}},{vr['map_id']:vr},models,{}, {},{},1,1,1)
    return contract,nr,vr


def main_fixture(root,c,r):
    out=root/A.MAIN_OUT
    plan=dict(package_id=c.main_package_id,n_maps=1,protocol_sha256=A.PROTOCOL_SHA,addendum1_sha256=A.ADDENDUM1_SHA,
        addendum2_sha256=A.ADDENDUM2_SHA,map_manifest_sha256=A.MAP_MANIFEST_SHA)
    plan['identity']=A.digest(plan);put(out/'plan.json',plan)
    put(out/'PRIMARY_COMPLETE.json',dict(state='completed',maps=1,**{k:plan[k] for k in ('protocol_sha256','addendum1_sha256','addendum2_sha256')}))
    put(out/'REFERENCE_GATE_PASS.json',dict(state='passed',plan_id=plan['identity'],maps=1))
    for phase in A.MAIN_PHASES:
        gate='gate_'+phase;csvput(out/'per_phase'/(gate+'.csv'),[dict(fixture_only=True)])
        put(out/'completed_phases'/(gate+'.json'),dict(state='completed',phase=gate,maps=1,
            identity=A.digest(dict(plan=plan['identity'],phase=gate)),csv_sha256=A.sha(out/'per_phase'/(gate+'.csv'))))
        if phase=='classical':names=N18;seed=None
        elif phase=='rules':names=('straight',);seed=0
        else:names=(phase.split('_seed')[0].title()+'-PPO',);seed=int(phase.split('_seed')[1])
        rows=[dict(r,method=n,stage='Refined',seed=seed,success=1,T=3.,L=1.,
            checkpoint_sha256=c.models[phase]['sha256'] if phase in c.models else None) for n in names]
        csvput(out/'per_phase'/(phase+'.csv'),rows)
        ident=A.digest(dict(plan=plan['identity'],phase=phase))
        put(out/'completed_phases'/(phase+'.json'),dict(state='completed',phase=phase,maps=1,identity=ident,
            csv_sha256=A.sha(out/'per_phase'/(phase+'.csv'))))
        folder=out/'routes'/phase/hashlib.sha256(r['map_id'].encode()).hexdigest()[:24]
        put(folder/'rows.json',rows);put(folder/'traces.npz',b'artificial receipt test; not a trace');put(folder/'audit.json',{'fixture_only':True})
        put(folder/'complete.json',dict(identity=dict(plan=ident,map_id=r['map_id'],map_sha256=r['map_sha256'],initial_pair_id=r['initial_pair_id']),
            files={n:A.sha(folder/n) for n in ('rows.json','traces.npz','audit.json')}))
    return plan


def abc_fixture(root,c,r,failed=False):
    out=root/A.ABC_OUT;key='strict_seed42';base=out/'policies'/key
    parameters=dict(package_id=c.abc_package_id,new900_manifest_sha256=A.MAP_MANIFEST_SHA,membership={})
    plan=dict(parameters=parameters,identity=A.digest(parameters));put(out/'plan.json',plan)
    csvput(out/'validation180_manifest.csv',[r])
    cp=dict(path=str(root/c.models[key]['relative_path']),sha256=c.models[key]['sha256'],num_timesteps=A.STEP)
    binding=dict(key=key,device='cpu',torch_threads=1,optimizer_updates=0,source_files={},
        native=dict(key=key,seed=42,B=0,beta=.5,checkpoint=cp))
    put(base/'binding.json',binding)
    put(base/'REFERENCE_GATE_PASS.json',dict(state='passed',maps=1,Raw_and_Refined=True,
        identity=A.digest(dict(plan=plan['identity'],binding=binding,phase='reference_gate')),
        checkpoint=cp,tolerance_sec=A.ATOL))
    target=base/'validation';identity=A.digest(dict(plan=plan['identity'],binding=binding,dataset='validation',manifest_sha256=A.sha(out/'validation180_manifest.csv')))
    row=dict(r,job_id=key,train_seed=42,effective_B=0,stage='refined_stage2_common_fixed_heading_T',connection_refinement=True,
        checkpoint_step=A.STEP,checkpoint_sha256=cp['sha256'],is_success=not failed,
        mission_time_sec=4 if failed else 3,priority_weighted_first_visit_latency_sec=None if failed else 1,
        fixed_cap_completion_score_sec=20 if failed else 3,fixed_cap_weighted_first_visit_latency_sec=12 if failed else 1)
    csvput(target/'refined_per_map.csv',[row]);csvput(target/'raw_per_map.csv',[row]);csvput(target/'refinement_audit_per_map.csv',[{'fixture_only':True}])
    put(target/'identity.json',{'identity':identity});put(target/'summary.json',{'fixture_only':True})
    folder=target/'maps'/hashlib.sha256(r['map_id'].encode()).hexdigest()
    for n in ('raw_metrics.json','refined_metrics.json'):put(folder/n,row)
    for n in ('raw_trace.npz','refined_trace.npz'):put(folder/n,b'artificial receipt test')
    put(folder/'refinement_audit.json',{'fixture_only':True});csvput(folder/'segments.csv',[{'fixture_only':True}])
    put(folder/'complete.json',dict(identity=A.digest(dict(dataset=identity,map_id=r['map_id'],sha256=r['sha256'],initial_pair_id=r['initial_pair_id'])),
        files={n:A.sha(folder/n) for n in ('raw_metrics.json','refined_metrics.json','raw_trace.npz','refined_trace.npz','refinement_audit.json','segments.csv')}))
    files=('raw_per_map.csv','refined_per_map.csv','refinement_audit_per_map.csv','identity.json','summary.json')
    receipt=dict(state='completed',policy=key,split='validation',maps=1,identity=identity,checkpoint=cp,files={n:A.sha(target/n) for n in files})
    put(target/'complete.json',receipt);csvput(base/'route_index.csv',[{'fixture_only':True}])
    put(base/'complete.json',dict(state='completed',policy=key,plan=plan['identity'],binding_sha256=A.digest(binding),
        checkpoint_sha256=cp['sha256'],reference_gate_sha256=A.sha(base/'REFERENCE_GATE_PASS.json'),
        route_index_sha256=A.sha(base/'route_index.csv'),datasets=[dict(split='validation',receipt=str(target/'complete.json'),sha256=A.sha(target/'complete.json'))],
        maps=1,identity_gate='passed',validation_complete=1,new900_complete=0))
    return plan,binding


class AdapterTests(unittest.TestCase):
    def test_shipped_contract_capsule_hash(self):
        c=A.shipped_contract();self.assertEqual((len(c.new),len(c.old),len(c.models)),(900,1400,6))

    def test_main_native_name_mapping_and_all18_retained(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);c,nr,vr=base_contract(root);main_fixture(root,c,nr)
            col=A.Collector(root,c);col.main_routes({nr['map_id']:nr})
            self.assertEqual(len(col.rows),25)
            self.assertTrue(set(N18)<=set(r['name'] for r in col.rows))
            self.assertEqual(sum(r['name'].startswith('Strict_seed') for r in col.rows),3)
            self.assertEqual(sum(r['name'].startswith('Relaxed_B6') for r in col.rows),3)
            self.assertTrue(all(r['split']=='replication' for r in col.rows))

    def test_main_phase_csv_tamper_is_not_silent_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);c,nr,vr=base_contract(root);main_fixture(root,c,nr)
            with (root/A.MAIN_OUT/'per_phase/classical.csv').open('a') as f:f.write('changed\n')
            with self.assertRaisesRegex(ValueError,'CSV changed'):A.Collector(root,c).main_routes({nr['map_id']:nr})

    def test_committed_map_vs_csv_disagreement_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);c,nr,vr=base_contract(root);main_fixture(root,c,nr)
            folder=root/A.MAIN_OUT/'routes/classical'/hashlib.sha256(nr['map_id'].encode()).hexdigest()[:24]
            rr=A.read(folder/'rows.json');rr[0]['T']=4.;put(folder/'rows.json',rr)
            co=A.read(folder/'complete.json');co['files']['rows.json']=A.sha(folder/'rows.json');put(folder/'complete.json',co)
            with self.assertRaisesRegex(ValueError,'aggregate CSV differs'):A.Collector(root,c).main_routes({nr['map_id']:nr})

    def test_main_changed_model_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);c,nr,vr=base_contract(root);main_fixture(root,c,nr)
            put(root/c.models['strict_seed42']['relative_path'],b'changed model')
            with self.assertRaisesRegex(ValueError,'fixed model changed'):A.Collector(root,c).main_routes({nr['map_id']:nr})

    def test_completed_abc_receipt_chain_and_native_failure_metrics(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);c,nr,vr=base_contract(root);plan,binding=abc_fixture(root,c,vr,failed=True)
            col=A.Collector(root,c);status=col.abc_routes(plan,{'validation':{vr['map_id']:vr},'replication':{nr['map_id']:nr}})
            self.assertEqual(status['policies']['strict_seed42']['state'],'completed')
            self.assertTrue(all(status['policies'][key]['state']=='pending' for key in A.EXTRAS))
            self.assertEqual((col.rows[0]['T'],col.rows[0]['L'],col.rows[0]['success']),(20.,12.,0))
            self.assertEqual(col.rows[0]['mission_time_sec'],4)

    def test_abc_complete_without_gate_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);c,nr,vr=base_contract(root);plan,binding=abc_fixture(root,c,vr)
            (root/A.ABC_OUT/'policies/strict_seed42/REFERENCE_GATE_PASS.json').unlink()
            with self.assertRaisesRegex(ValueError,'without reference gate'):
                A.Collector(root,c).abc_routes(plan,{'validation':{vr['map_id']:vr},'replication':{nr['map_id']:nr}})

    def test_completed_validation_reusable_without_claiming_policy_complete(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);c,nr,vr=base_contract(root);plan,binding=abc_fixture(root,c,vr)
            (root/A.ABC_OUT/'policies/strict_seed42/complete.json').unlink()
            col=A.Collector(root,c);manifest=col.abc_routes(plan,{'validation':{vr['map_id']:vr},'replication':{nr['map_id']:nr}})
            self.assertEqual(manifest['policies']['strict_seed42']['state'],'pending')
            self.assertEqual(manifest['policies']['strict_seed42']['validation_complete'],1)
            self.assertEqual(len(col.rows),1)

    def test_new_B_and_historical_seed42_bindings_use_own_final_model(self):
        for seed in (8,42):
            with self.subTest(seed=seed),tempfile.TemporaryDirectory() as td:
                root=Path(td);c,nr,vr=base_contract(root);key='B1_seed'+str(seed)
                model=root/'fixture_models'/key;put(model,key.encode());cp=dict(path=str(model),sha256=A.sha(model),num_timesteps=A.STEP)
                base=root/A.ABC_OUT/'policies'/key;plan={'identity':'artificial-plan'}
                binding=dict(key=key,device='cpu',torch_threads=1,optimizer_updates=0,source_files={},native=dict(key=key,seed=seed,B=1,beta=.5,checkpoint=cp))
                if seed==42:c.seed42_targets['B1']={'sha256':cp['sha256']}
                else:
                    train=root/A.B_OUT/key/'training_result.json'
                    test=root/A.B_OUT/key/'evaluation_test_result.json'
                    put(train,dict(state='completed',job_id=key,B=1,seed=seed,final_model_sha256=cp['sha256'],actual_timesteps=A.STEP))
                    put(test,dict(state='completed',job_id=key,B=1,seed=seed,checkpoint=cp,n_maps=1220))
                    binding['source_files']={str(p):A.sha(p) for p in (train,test)}
                put(base/'binding.json',binding)
                put(base/'REFERENCE_GATE_PASS.json',dict(state='passed',maps=1,Raw_and_Refined=True,checkpoint=cp,tolerance_sec=A.ATOL,
                    identity=A.digest(dict(plan=plan['identity'],binding=binding,phase='reference_gate'))))
                got=A.Collector(root,c)._binding(key,base,plan);self.assertEqual(got['native']['checkpoint']['sha256'],cp['sha256'])
                put(model,b'wrong policy')
                with self.assertRaisesRegex(ValueError,'model hash differs'):A.Collector(root,c)._binding(key,base,plan)

    def test_abc_map_corruption_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);c,nr,vr=base_contract(root);plan,binding=abc_fixture(root,c,vr)
            folder=root/A.ABC_OUT/'policies/strict_seed42/validation/maps'/hashlib.sha256(vr['map_id'].encode()).hexdigest()
            put(folder/'refined_trace.npz',b'changed')
            with self.assertRaisesRegex(ValueError,'Committed artifact missing/changed'):
                A.Collector(root,c).abc_routes(plan,{'validation':{vr['map_id']:vr},'replication':{nr['map_id']:nr}})

    def test_historical_test_rows_are_not_imported(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);c,nr,vr=base_contract(root)
            old=root/'old.csv';csvput(old,[dict(vr,name='BCD',success=1,T=3.,L=1.),dict(rec('test/artificial.npy','test'),name='BCD',success=1,T=3.,L=1.)])
            c.old_normalized_sha=A.sha(old);col=A.Collector(root,c);col.old_validation(old)
            self.assertEqual(len(col.rows),1);self.assertEqual(col.rows[0]['split'],'validation')

    def test_native_refined_stage_is_accepted_by_analysis_loader(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);c,nr,vr=base_contract(root);plan,binding=abc_fixture(root,c,vr)
            file=root/A.ABC_OUT/'policies/strict_seed42/validation/refined_per_map.csv'
            panel,meta,audit=load_normalized(file)
            self.assertIn('Strict_seed42',panel[('validation','synthetic')][vr['map_id']])

    def test_no_duplicate_configuration_after_merge(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);c,nr,vr=base_contract(root);col=A.Collector(root,c)
            col.rows=[dict(vr,name='BCD'),dict(vr,name='BCD')]
            with self.assertRaisesRegex(ValueError,'Duplicate assembled candidate'):col.finish_rows()

    def test_C23_cannot_hide_unavailable_validation_selected_A(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);c,nr,vr=base_contract(root)
            names=set(N18)|{f'Strict_seed{s}' for s in A.SEEDS}|{f'Relaxed_B{b}_seed{s}' for b in (1,2,4,6) for s in A.SEEDS}
            rows=[dict(vr,name=n,success=1,T=1 if n=='Relaxed_B2_seed8' else 10,L=.5 if n=='Relaxed_B2_seed8' else 5) for n in names]
            rows += [dict(nr,name=n,success=1,T=3,L=1) for n in N18]
            report=A.analysis_readiness(rows,c,'C23')
            self.assertTrue(report['validation_panel_ready']);self.assertFalse(report['formal_A_ready'])
            self.assertEqual(report['missing_selected_A_replication']['0.5'],{'configuration':'Relaxed_B2_seed8','missing_new_maps':1})


if __name__=='__main__':unittest.main(verbosity=2)
