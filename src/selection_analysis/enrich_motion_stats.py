"""Join a complete final route export to authenticated A/B/C score inputs.

No map arrays, policies, simulators or NPZ arrays are loaded.  Every input row
must match one committed Refined route; no partially enriched file is emitted.
"""
from __future__ import annotations
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import shutil

from assemble_abc_inputs import shipped_contract
from selection_abc import Candidate, canonical_name, config, rescore_fixed

VERSION='abc_motion_join_v1_1_20261202'
EXPORT_VERSION='route_export_final_cpu_v1_20261202'
SUPPORTED_EXPORT_VERSIONS=(EXPORT_VERSION,'route_export_final_cpu_v1_1_20261202')
TOL=2e-6
COEFFICIENTS=('straight_moves','turn_moves',
    'weighted_first_visit_straight_moves_visited','weighted_first_visit_turn_moves_visited',
    'unvisited_priority_fraction','weighted_first_visit_straight_moves',
    'weighted_first_visit_turn_moves','distance_weighted_first_visit_latency_m')
IDENTITY=('split','source','map_id','map_sha256','initial_pair_id')
INT_ID=('start_r','start_c','start_heading','max_steps')
TIME_ID=('time_straight_sec','time_turn_sec')


def need(ok, message):
    if not ok:raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),
        ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def read(path):
    need(not Path(path).is_symlink(),'Symlink metadata refused: '+str(path))
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def beneath(root,path):
    root=Path(root).resolve();p=Path(path)
    if not p.is_absolute():p=root/p
    need(not p.is_symlink(),'Symlink artifact refused: '+str(p))
    p=p.resolve();need(p==root or root in p.parents,'Artifact escapes permitted root: '+str(p))
    return p


def numeric(value):
    x=float(value);need(math.isfinite(x),'Nonfinite route value');return x


def truth(value):
    if value in (True,1,1.,'1','1.0','true','True'):return True
    if value in (False,0,0.,'0','0.0','false','False'):return False
    raise ValueError('Unknown completion value: '+str(value))


def equal_identity(a,b):
    for k in IDENTITY:need(str(a[k])==str(b[k]),'Route identity differs: '+k)
    for k in INT_ID:need(numeric(a[k])==numeric(b[k]),'Route initial/horizon differs: '+k)
    for k in TIME_ID:need(abs(numeric(a[k])-numeric(b[k]))<=1e-12,'Route time model differs: '+k)


def export_name(row):
    m=row['method'];seed=row.get('train_seed','')
    if m=='Strict-PPO':return canonical_name('Strict_seed'+str(int(numeric(seed))))
    if m=='Relaxed-PPO':return canonical_name('Relaxed_B6_seed'+str(int(numeric(seed))))
    q=re.fullmatch(r'Relaxed-B([124])-PPO',m)
    if q:return canonical_name('Relaxed_B'+q[1]+'_seed'+str(int(numeric(seed))))
    if m=='Strict-rule:straight':
        need(numeric(row['rule_run_seed'])==0,'Straight-rule seed differs.');return 'straight'
    return canonical_name(m)


def source_name(row):
    m=str(row.get('method',row.get('model','')))
    seed=row.get('train_seed',row.get('seed'))
    native=re.fullmatch(r'(strict|relaxed)_seed(8|42|77)',m)
    if native:
        return ('Strict_seed' if native[1]=='strict' else 'Relaxed_B6_seed')+native[2]
    c=canonical_name(m)
    if c:return c
    if m in ('Strict-PPO','Relaxed-PPO'):
        return canonical_name(('Strict_seed' if m=='Strict-PPO' else 'Relaxed_B6_seed')+str(int(numeric(seed))))
    q=re.fullmatch(r'B([1246])',m)
    if q:return 'Relaxed_B'+q[1]+'_seed'+str(int(numeric(seed if seed is not None else 42)))
    if m=='ppo_b0_beta05_40m':return 'Strict_seed42'
    if m in ('ppo_b6_beta05_40m','B6_final40M'):return 'Relaxed_B6_seed42'
    if row.get('policy')=='straight':return 'straight'
    return None


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


class Joiner:
    def __init__(self,suite,inputs,export,contract):
        self.suite=Path(suite).resolve();self.inputs=Path(inputs).resolve()
        self.export=Path(export).resolve();self.contract=contract
        self.verified={};self.sources={};self.models={};self.artifacts={}

    def check(self,path,expected):
        p=Path(path).resolve();need(p.is_file() and not Path(path).is_symlink(),'Artifact missing: '+str(path))
        if p not in self.verified:self.verified[p]=sha(p)
        need(self.verified[p]==expected,'Artifact SHA256 differs: '+str(p));return p

    def input_rows(self):
        r=read(self.inputs/'ASSEMBLE_COMPLETE.json')
        need(r.get('formal_A_ready') is True,'Formal A inputs are not ready.')
        for n in ('normalized_inputs.csv','completion_manifest.json'):
            self.check(beneath(self.inputs,n),r['files'][n])
        self.assembly=r
        rows=read_csv(self.inputs/'normalized_inputs.csv');need(rows and len(rows)==r['rows'],'Assembled row count differs.')
        indexed={}
        for row in rows:
            need(row['stage'].lower()=='refined','Only Refined input can be enriched.')
            name=canonical_name(row['name']);need(name is not None,'Unregistered input configuration.')
            key=tuple(row[k] for k in ('split','source','map_id'))+(name,)
            need(key not in indexed,'Duplicate input route.');indexed[key]=row
        return rows,indexed

    def final_index(self):
        final_path=self.export/'FINAL_EXPORT_COMPLETE.json'
        need(final_path.is_file(),'Final export is not complete: FINAL_EXPORT_COMPLETE.json missing.')
        final=read(final_path)
        need(final.get('state')=='completed' and final.get('version') in SUPPORTED_EXPORT_VERSIONS and
             final.get('coverage_complete') is True and final.get('error_count')==0 and
             final.get('known_manifest_maps')==2300,'Final export is partial, failed, or outside the frozen scope.')
        self.final_sha=sha(final_path)
        rp=self.check(self.export/'export_report.json',final['export_report_sha256']);report=read(rp)
        need(report['state']=='snapshot_exported' and report['coverage_complete'] is True and
             report['missing_routes']==report['error_count']==0,'Export report is partial or failed.')
        need(report['version']==final['version'] and report['snapshot']==final['snapshot'] and report['exported_routes']==final['exported_routes'] and
             report['known_manifest_maps']==2300 and report['index']==final['index'] and
             report['index_sha256']==final['index_sha256'],'Final receipt/report identity differs.')
        index_path=self.check(beneath(self.export,final['index']),final['index_sha256']);index=read(index_path)
        self.snapshot=beneath(self.export,final['snapshot'])
        need(index_path==self.snapshot/'EXPORT_INDEX.json' and index['snapshot']==final['snapshot'] and
             index['version']==final['version'],'Export index belongs to another snapshot/version.')
        gate=read(self.export/'DEPENDENCIES_READY.json')
        need(gate['state']=='ready' and gate['deep_verified'] is True and
             digest(gate['receipt_hashes'])==gate['fingerprint']==final['dependencies_fingerprint'],
             'Final dependency fingerprint differs.')
        for n,h in gate['receipt_hashes'].items():self.check(beneath(self.suite,n),h)
        seen=set();routes=0
        for part in index['files']:
            need(part['path'] not in seen,'Duplicate export part.');seen.add(part['path'])
            p=self.check(beneath(self.snapshot,part['path']),part['sha256'])
            need(p.stat().st_size==part['bytes'] and 0<=part['rows'],'Export part size/count differs.')
            if part['role']=='routes':routes+=part['rows']
        need(routes==final['exported_routes'] and routes>0,'Export route count differs.')
        required=set(IDENTITY+INT_ID+TIME_ID+COEFFICIENTS)|{'method','stage','train_seed','rule_run_seed',
            'receipt_artifact_id','trace_artifact_id','is_success','Tdagger_sec','Ltilde_sec','actions','n_actions'}
        need(required<=set(index['route_fields']),'Export lacks registered motion fields.')
        self.index=index;self.final=final
        return index

    def csv_part(self,part):
        p=beneath(self.snapshot,part['path']);count=0
        with gzip.open(p,'rt',encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):count+=1;yield row
        need(count==part['rows'],'CSV row count differs from export index.')

    def dictionaries(self):
        for part in self.index['files']:
            if part['role']!='artifact_dictionary':continue
            for row in self.csv_part(part):
                key=row['artifact_id'];need(key not in self.artifacts,'Duplicate artifact identifier.')
                need(row['kind'] in ('receipt','trace'),'Unknown artifact kind.')
                self.artifacts[key]=row
        need(self.artifacts,'Final export has no artifact dictionary.')

    def expected_model(self,row,name):
        family,seed,B=config(name)
        if family not in ('Strict','Relaxed'):return None
        if name not in self.models:
            if family=='Strict' or B==6:
                rr=self.contract.models[family.lower()+'_seed'+str(seed)]
                cp={'path':str(self.suite/rr['relative_path']),'sha256':rr['sha256']}
            else:
                job=f'B{B}_seed{seed}'
                p=self.suite/'exp_SELECTION_RELAXED_B124_CPU_v1/policies'/job/'binding.json'
                self.check(p,self.assembly['source_file_sha256'][str(p)])
                binding=read(p);native=binding['native'];cp=native['checkpoint']
                need(binding['key']==native['key']==job and native['B']==B and native['seed']==seed and
                     cp['num_timesteps']==40_001_536,'Bound policy identity differs.')
                if seed==42:need(cp['sha256']==self.contract.seed42_targets[f'B{B}']['sha256'],'Historical B checkpoint differs.')
            self.check(beneath(self.suite,cp['path']),cp['sha256']);self.models[name]=cp['sha256']
        expected=self.models[name]
        if row.get('checkpoint_sha256'):need(row['checkpoint_sha256']==expected,'Input checkpoint differs from registered model.')
        return expected

    def source_metrics(self,route,name):
        ids=(route['receipt_artifact_id'],route['trace_artifact_id'])
        need(all(i in self.artifacts for i in ids),'Route artifact reference missing.')
        rp,tp=(self.artifacts[i] for i in ids)
        need(rp['kind']=='receipt' and tp['kind']=='trace','Route artifact kinds reversed.')
        receipt=self.check(beneath(self.suite,rp['path']),rp['sha256'])
        trace=self.check(beneath(self.suite,tp['path']),tp['sha256'])
        if receipt not in self.sources:
            r=read(receipt);folder=receipt.parent
            if 'files' in r:
                for n,h in r['files'].items():self.check(beneath(folder,n),h)
                need(trace.parent==folder and trace.name in r['files'] and r['files'][trace.name]==tp['sha256'],
                     'Trace is not bound by the source receipt.')
                if (folder/'refined_metrics.json').is_file():
                    need('refined_metrics.json' in r['files'],'Source metric is not committed.')
                    need(trace==folder/'refined_trace.npz','Native Refined metrics cannot use a Raw trace.')
                    records=[read(folder/'refined_metrics.json')]
                else:
                    need('rows.json' in r['files'],'Source has no committed Refined rows.')
                    need(trace==folder/'traces.npz','Multi-route metrics use another trace container.')
                    records=read(folder/'rows.json')
            elif 'row' in r:
                need(digest(r['row'])==r['row_sha256'] and r['trace_sha256']==tp['sha256'] and
                     trace==receipt.with_suffix('.npz'),'Selector trace/row receipt differs.')
                records=[r['row']]
            elif 'refined' in r:
                need(digest(r['refined'])==r['refined_sha256'] and r['refined_trace_sha256']==tp['sha256'] and
                     trace==folder/'refined_trace.npz','Historical Refined trace/row receipt differs.')
                records=[dict(r['refined'],stage='Refined')]
            else:raise ValueError('Unsupported committed source receipt: '+str(receipt))
            self.sources[receipt]=records
        candidates=[r for r in self.sources[receipt] if source_name(r)==name and
                    str(r.get('stage','')).lower() in ('refined','refined_stage2_common_fixed_heading_t') and
                    r.get('map_id')==route['map_id']]
        need(len(candidates)==1,'Source receipt does not identify exactly one matching Refined route.')
        return candidates[0],receipt,trace,rp['sha256'],tp['sha256']

    def match(self,row,route,name):
        need(route['stage']=='Refined','Raw route cannot enrich Refined input.')
        equal_identity(row,route)
        okay=truth(row['success']);need(okay==truth(route['is_success']),'Completion differs.')
        for a,b in (('T','Tdagger_sec'),('L','Ltilde_sec')):
            need(abs(numeric(row[a])-numeric(route[b]))<=TOL,'Original score differs: '+a)
        source,receipt,trace,rh,th=self.source_metrics(route,name)
        for k in IDENTITY+INT_ID:
            if k in INT_ID:need(numeric(source[k])==numeric(row[k]),'Source start/horizon differs: '+k)
            else:need(str(source[k])==str(row[k]),'Source identity differs: '+k)
        need(truth(source.get('success',source.get('is_success')))==okay,'Source completion differs.')
        cp=self.expected_model(row,name)
        if cp:need(source.get('checkpoint_sha256')==cp,'Export source uses another learned model.')
        # Newly collected rows have a concrete source path.  Verify that it is
        # the receipt's metric, except the documented classical outer wrapper.
        sk=Path(row.get('source_key',''))
        if sk.is_absolute():
            sk=beneath(self.suite,sk)
            need(str(sk) in self.assembly['source_file_sha256'],'Input source is not in assembled provenance.')
            self.check(sk,self.assembly['source_file_sha256'][str(sk)])
            if sk.parent!=receipt.parent:
                historical=(row['split']=='validation' and
                    self.assembly['source_file_sha256'][str(sk)]==getattr(self.contract,'old_normalized_sha',None))
                if not historical:
                    need(row['split']=='replication' and name in self.classical_names and
                         sk.parent.parent==self.suite/'exp_CONFIRMATION900_CPU_v1_1/routes/classical' and
                         receipt==self.suite/'exp_CONFIRMATION900_CPU_v1_1/classical/classical/maps'/sk.parent.name/'complete.json',
                         'Export and input refer to different committed route containers.')
                    outer=read(sk.parent/'complete.json');inner=read(receipt)
                    need(outer['identity']['plan']==inner['identity']['plan_id'],'Classical wrapper/trace plan differs.')
        need(route['verification']=='committed_trace_sha256_and_independent_action_metric_replay','Route lacks independent export verification.')
        n=int(numeric(route['n_actions']));actions=route['actions']
        need(len(actions)==n and all(a in '0123' for a in actions),'Exported action string malformed.')
        h=int(numeric(row['start_heading']));turns=sum(int(a)!=int(b) for a,b in zip(actions,str(h)+actions[:-1]))
        need(numeric(route['straight_moves'])==n-turns and numeric(route['turn_moves'])==turns,'Motion counts disagree with exported route.')
        out=dict(row)
        for k in COEFFICIENTS:
            value=route[k]
            if row.get(k,'') not in ('',None):need(value!='' and abs(numeric(row[k])-numeric(value))<=TOL,'Native/export motion coefficient differs: '+k)
            if value!='':need(numeric(value)>=0,'Negative motion coefficient.')
            out[k]=value
        need(0<=numeric(out['unvisited_priority_fraction'])<=1,'Invalid unvisited priority mass.')
        if okay:
            need(numeric(out['unvisited_priority_fraction'])==0,'Completed route has unvisited mass.')
            for kind in ('straight','turn'):
                need(abs(numeric(out['weighted_first_visit_'+kind+'_moves'])-
                         numeric(out['weighted_first_visit_'+kind+'_moves_visited']))<=TOL,
                     'Complete/visited motion aliases disagree.')
        else:need(out['weighted_first_visit_straight_moves']==out['weighted_first_visit_turn_moves']=='','Failure complete-only coefficients must be empty.')
        c=Candidate(name,numeric(row['T']),numeric(row['L']),okay,extra=out)
        rescore_fixed(c,numeric(row['time_turn_sec'])/numeric(row['time_straight_sec']))
        out.update(motion_export_snapshot=self.final['snapshot'],motion_receipt_sha256=rh,
            motion_trace_sha256=th,motion_actions_sha256=hashlib.sha256(actions.encode()).hexdigest(),
            motion_model_sha256=cp or '',motion_verified='complete_export_original_TL_within_2e-6')
        return out

    @property
    def classical_names(self):
        from selection_abc import N18
        return N18


def enrich(suite,inputs,export,output,contract=None):
    suite=Path(suite).resolve();inputs=Path(inputs).resolve();export=Path(export).resolve();out=Path(output).resolve()
    need(not out.exists(),'Use a new output directory; input snapshots are immutable.')
    need(out!=inputs and inputs not in out.parents and out!=export and export not in out.parents,'Use a separate output directory.')
    j=Joiner(suite,inputs,export,contract or shipped_contract())
    rows,wanted=j.input_rows();j.final_index();j.dictionaries();matched={};seen=set()
    for part in j.index['files']:
        if part['role']!='routes':continue
        for route in j.csv_part(part):
            if route['stage']!='Refined':continue
            name=export_name(route)
            if name is None:continue
            key=tuple(route[k] for k in ('split','source','map_id'))+(name,)
            need(key not in seen,'Duplicate final-export Refined route identity.');seen.add(key)
            if key in wanted:matched[key]=j.match(wanted[key],route,name)
    missing=set(wanted)-set(matched)
    need(not missing,'Final export does not match every input route: '+repr(sorted(missing)[:5]))
    # Catch changes during the read before creating any output.
    need(sha(export/'FINAL_EXPORT_COMPLETE.json')==j.final_sha,'Final export receipt changed during join.')
    for path,h in j.verified.items():need(sha(path)==h,'Artifact changed during join: '+str(path))
    enriched=[matched[tuple(r[k] for k in ('split','source','map_id'))+(canonical_name(r['name']),)] for r in rows]
    out.mkdir(parents=True)
    fields=list(dict.fromkeys(k for r in enriched for k in r))
    with (out/'normalized_inputs.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(enriched)
    shutil.copyfile(inputs/'completion_manifest.json',out/'completion_manifest.json')
    report=dict(version=VERSION,state='completed',rows=len(rows),fully_matched_rows=len(matched),
        snapshot=j.final['snapshot'],final_export_sha256=j.final_sha,route_geometry_changed=False,
        original_TL_tolerance_sec=TOL,all_original_TL_reproduced=True,new_map_arrays_loaded=0,
        new_policy_inferences=0,missing_rows=0,input_assembly_sha256=sha(inputs/'ASSEMBLE_COMPLETE.json'),
        verified_files={str(p):h for p,h in j.verified.items()},
        files={n:sha(out/n) for n in ('normalized_inputs.csv','completion_manifest.json')})
    (out/'MOTION_ENRICH_COMPLETE.json').write_text(json.dumps(report,sort_keys=True,indent=2)+'\n')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('suite-root','input-dir','export-root','output'):p.add_argument('--'+n,required=True)
    a=p.parse_args();r=enrich(a.suite_root,a.input_dir,a.export_root,a.output)
    print(json.dumps({k:r[k] for k in ('state','rows','fully_matched_rows','all_original_TL_reproduced')},indent=2))


if __name__=='__main__':main()
