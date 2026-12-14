"""Artificial CSV/receipt fixtures only; no real maps, policies or result files."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import enrich_motion_stats as M
from selection_abc import Candidate, rescore_fixed


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,sort_keys=True,indent=2)+'\n')


def csv_write(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


class Fixture:
    def __init__(self,root):
        self.root=root;self.inputs=root/'inputs';self.export=root/'final';self.snap=self.export/'snapshot_fixture'
        self.inputs.mkdir();self.snap.mkdir(parents=True);model=root/'models/strict8.zip';model.parent.mkdir()
        model.write_bytes(b'artificial model; no torch load')
        self.cp=M.sha(model)
        self.contract=SimpleNamespace(models={'strict_seed8':{'relative_path':'models/strict8.zip','sha256':self.cp}},seed42_targets={})
        self.inputs_rows=[];self.routes=[];self.artifacts=[];source_hashes={}
        for i,(name,success,actions,T,L,A,B,u) in enumerate((
            ('Strict_seed8',True,'01',3.,1.5,.5,.5,0.),
            ('WLG',False,'00',20.,8.5,.5,0.,.4))):
            identity=dict(split='validation',source='synthetic',map_id='fixture_'+str(i),map_sha256=str(i)*64,
                initial_pair_id=str(i+2)*64,start_r=0,start_c=0,start_heading=0,max_steps=10,
                time_straight_sec=1.,time_turn_sec=2.)
            base=root/'source'/str(i);base.mkdir(parents=True)
            trace=base/'refined_trace.npz';trace.write_bytes(b'artificial trace bytes '+str(i).encode())
            native=dict(identity,method='strict_seed8' if i==0 else 'WLG',stage='refined_stage2_common_fixed_heading_T',
                is_success=int(success),checkpoint_sha256=self.cp if i==0 else None,
                checkpoint_step=40_001_536 if i==0 else 0)
            metrics=base/'refined_metrics.json';write(metrics,native)
            receipt=base/'complete.json';write(receipt,{'files':{p.name:M.sha(p) for p in (metrics,trace)}})
            source_hashes[str(metrics)]=M.sha(metrics)
            row=dict(identity,name=name,stage='Refined',T=T,L=L,success=int(success),
                source_key=str(metrics),checkpoint_sha256=self.cp if i==0 else '')
            self.inputs_rows.append(row)
            rid='r'+str(i);tid='t'+str(i)
            self.artifacts.extend([dict(artifact_id=rid,kind='receipt',path=str(receipt),sha256=M.sha(receipt)),
                                   dict(artifact_id=tid,kind='trace',path=str(trace),sha256=M.sha(trace))])
            self.routes.append(dict(identity,method='Strict-PPO' if i==0 else 'WLG',stage='Refined',train_seed=8 if i==0 else '',rule_run_seed='',
                is_success=int(success),n_actions=2,actions=actions,Tdagger_sec=T,Ltilde_sec=L,
                straight_moves=1 if i==0 else 2,turn_moves=1 if i==0 else 0,
                weighted_first_visit_straight_moves_visited=A,weighted_first_visit_turn_moves_visited=B,
                unvisited_priority_fraction=u,weighted_first_visit_straight_moves=A if success else '',
                weighted_first_visit_turn_moves=B if success else '',distance_weighted_first_visit_latency_m=(A+B)*16 if success else '',
                receipt_artifact_id=rid,trace_artifact_id=tid,
                verification='committed_trace_sha256_and_independent_action_metric_replay'))
        csv_write(self.inputs/'normalized_inputs.csv',self.inputs_rows);write(self.inputs/'completion_manifest.json',{'policies':{}})
        write(self.inputs/'ASSEMBLE_COMPLETE.json',dict(formal_A_ready=True,rows=2,source_file_sha256=source_hashes,
            files={n:M.sha(self.inputs/n) for n in ('normalized_inputs.csv','completion_manifest.json')}))
        dep=root/'dependency.json';write(dep,{'state':'completed'})
        write(self.export/'DEPENDENCIES_READY.json',dict(state='ready',deep_verified=True,
            receipt_hashes={'dependency.json':M.sha(dep)},fingerprint=M.digest({'dependency.json':M.sha(dep)})))
        self.rebuild()

    def rebuild(self):
        files=[]
        for role,name,rows in (('routes','routes.csv.gz',self.routes),('artifact_dictionary','artifacts.csv.gz',self.artifacts)):
            p=self.snap/name;fields=list(dict.fromkeys(k for row in rows for k in row))
            with gzip.open(p,'wt',newline='') as f:
                w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
            files.append(dict(path=name,role=role,rows=len(rows),bytes=p.stat().st_size,sha256=M.sha(p)))
        index=dict(version=M.EXPORT_VERSION,snapshot=self.snap.name,route_fields=list(self.routes[0]),files=files)
        write(self.snap/'EXPORT_INDEX.json',index)
        report=dict(version=M.EXPORT_VERSION,state='snapshot_exported',coverage_complete=True,missing_routes=0,error_count=0,
            snapshot=self.snap.name,exported_routes=len(self.routes),known_manifest_maps=2300,
            index=self.snap.name+'/EXPORT_INDEX.json',index_sha256=M.sha(self.snap/'EXPORT_INDEX.json'))
        write(self.export/'export_report.json',report)
        write(self.export/'FINAL_EXPORT_COMPLETE.json',dict(report,state='completed',
            export_report_sha256=M.sha(self.export/'export_report.json'),
            dependencies_fingerprint=M.read(self.export/'DEPENDENCIES_READY.json')['fingerprint']))

    def run(self):return M.enrich(self.root,self.inputs,self.export,self.root/'enriched',self.contract)


class MotionJoinTests(unittest.TestCase):
    def fixture(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);return Fixture(Path(tmp.name))

    def test_native_historical_and_new900_method_aliases(self):
        cases=[]
        for family in ('strict','relaxed'):
            for seed in (8,42,77):
                expected=('Strict_seed' if family=='strict' else 'Relaxed_B6_seed')+str(seed)
                cases.extend([({'method':family+'_seed'+str(seed)},expected),
                              ({'model':family+'_seed'+str(seed)},expected),
                              ({'method':family.title()+'-PPO','seed':seed},expected)])
        cases.extend([({'method':'ppo_b0_beta05_40m'},'Strict_seed42'),
                      ({'method':'ppo_b6_beta05_40m'},'Relaxed_B6_seed42'),
                      ({'method':'B6_final40M'},'Relaxed_B6_seed42'),
                      ({'method':'B1_seed8','train_seed':8},'Relaxed_B1_seed8'),
                      ({'method':'B2_seed77','train_seed':77},'Relaxed_B2_seed77'),
                      ({'method':'B4','train_seed':42},'Relaxed_B4_seed42')])
        for row,expected in cases:
            with self.subTest(row=row):self.assertEqual(M.source_name(row),expected)

    def test_corrected_v1_and_v11_receipt_report_index_versions_must_match(self):
        for version in M.SUPPORTED_EXPORT_VERSIONS:
            with self.subTest(version=version):
                f=self.fixture();ip=f.snap/'EXPORT_INDEX.json';rp=f.export/'export_report.json';fp=f.export/'FINAL_EXPORT_COMPLETE.json'
                i=M.read(ip);i['version']=version;write(ip,i)
                r=M.read(rp);r.update(version=version,index_sha256=M.sha(ip));write(rp,r)
                fval=M.read(fp);fval.update(version=version,index_sha256=M.sha(ip),export_report_sha256=M.sha(rp));write(fp,fval)
                self.assertEqual(f.run()['fully_matched_rows'],2)
        f=self.fixture();fp=f.export/'FINAL_EXPORT_COMPLETE.json';r=M.read(fp)
        r['version']=M.SUPPORTED_EXPORT_VERSIONS[1];write(fp,r)
        with self.assertRaises(ValueError):f.run()
        self.assertFalse((f.root/'enriched').exists())

    def test_complete_and_failed_join_preserves_scores_and_enables_rescore(self):
        f=self.fixture();before=(f.inputs/'normalized_inputs.csv').read_bytes();r=f.run()
        self.assertEqual(r['fully_matched_rows'],2)
        rows=M.read_csv(f.root/'enriched/normalized_inputs.csv')
        a,b=[Candidate(x['name'],float(x['T']),float(x['L']),M.truth(x['success']),extra=x) for x in rows]
        self.assertEqual((rescore_fixed(a,4).T,rescore_fixed(a,4).L),(5.,2.5))
        self.assertEqual((rescore_fixed(b,4).T,rescore_fixed(b,4).L),(40.,16.5))
        self.assertEqual(before,(f.inputs/'normalized_inputs.csv').read_bytes())
        # Historical Validation's source is the pinned score CSV, not a route path.
        f=self.fixture();old=f.root/'historical_scores.csv'
        for row in f.inputs_rows:row['source_key']=str(old)
        csv_write(old,f.inputs_rows);f.contract.old_normalized_sha=M.sha(old)
        csv_write(f.inputs/'normalized_inputs.csv',f.inputs_rows)
        a=M.read(f.inputs/'ASSEMBLE_COMPLETE.json')
        a['source_file_sha256'][str(old)]=M.sha(old)
        a['files']['normalized_inputs.csv']=M.sha(f.inputs/'normalized_inputs.csv')
        write(f.inputs/'ASSEMBLE_COMPLETE.json',a)
        self.assertEqual(f.run()['fully_matched_rows'],2)

    def test_partial_missing_route_and_hash_corruption_emit_no_output(self):
        for mode in ('no_final','partial','missing_route','shard_hash'):
            with self.subTest(mode=mode):
                f=self.fixture()
                if mode=='no_final':(f.export/'FINAL_EXPORT_COMPLETE.json').unlink()
                elif mode=='partial':
                    p=f.export/'FINAL_EXPORT_COMPLETE.json';r=M.read(p);r['coverage_complete']=False;write(p,r)
                elif mode=='missing_route':f.routes=f.routes[:1];f.rebuild()
                else:
                    with (f.snap/'routes.csv.gz').open('ab') as g:g.write(b'corruption')
                with self.assertRaises(ValueError):f.run()
                self.assertFalse((f.root/'enriched').exists())

    def test_wrong_model_stage_or_committed_route_cannot_mix(self):
        for mode in ('model','stage','container','trace','raw_trace'):
            with self.subTest(mode=mode):
                f=self.fixture()
                if mode=='model':
                    p=f.root/'source/0/refined_metrics.json';r=M.read(p);r['checkpoint_sha256']='f'*64;write(p,r)
                    c=f.root/'source/0/complete.json';r=M.read(c);r['files'][p.name]=M.sha(p);write(c,r)
                    f.artifacts[0]['sha256']=M.sha(c);f.rebuild()
                elif mode=='stage':f.routes[0]['stage']='Raw';f.rebuild()
                elif mode=='container':
                    # Both routes have authenticated artifacts, but identity cannot be borrowed.
                    f.routes[0]['receipt_artifact_id']='r1';f.routes[0]['trace_artifact_id']='t1';f.rebuild()
                elif mode=='trace':
                    f.routes[0]['trace_artifact_id']='t1';f.rebuild()
                else:
                    raw=f.root/'source/0/raw_trace.npz';raw.write_bytes(b'different raw trace')
                    c=f.root/'source/0/complete.json';r=M.read(c);r['files'][raw.name]=M.sha(raw);write(c,r)
                    f.artifacts[0]['sha256']=M.sha(c)
                    f.artifacts[1].update(path=str(raw),sha256=M.sha(raw));f.rebuild()
                with self.assertRaises(ValueError):f.run()
                self.assertFalse((f.root/'enriched').exists())

    def test_coefficient_or_failure_prefix_mismatch_is_rejected(self):
        for mode in ('coefficient','failure_prefix','actions'):
            with self.subTest(mode=mode):
                f=self.fixture()
                if mode=='coefficient':f.routes[0]['weighted_first_visit_straight_moves_visited']=9;f.routes[0]['weighted_first_visit_straight_moves']=9
                elif mode=='failure_prefix':f.routes[1]['Tdagger_sec']=2
                else:f.routes[0]['actions']='00'
                f.rebuild()
                with self.assertRaises(ValueError):f.run()
                self.assertFalse((f.root/'enriched').exists())


if __name__=='__main__':unittest.main()
