"""Read-only server receipt adapter for the frozen addendum-4 score analysis.

No policy, map array, simulator, or legacy C21 analysis is loaded or executed.
Run only after the primary New900 outputs are available. The current review
uses artificial receipt fixtures only; no New900 performance has been read.
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import csv
import hashlib
import json
import math
from pathlib import Path
import re

from selection_abc import N18, SEEDS, EXTRAS, LAMBDAS, Candidate, canonical_name, as_bool, choose_primary, fixed_selection, A_candidate_names

BASE=Path(__file__).resolve().parent
# The exact capsule hash is not taken from an untrusted server result.
CONTRACT_SHA='2ef5a00a1fa13075665946c0d3bd93cded90371d4906cffcd664f803fd1c83cd'
MAIN_OUT='exp_CONFIRMATION900_CPU_v1_1'
ABC_OUT='exp_SELECTION_RELAXED_B124_CPU_v1'
MAIN_PKG='newmaps_replication_cpu_v1_1_final'
ABC_PKG='abc_relaxed_b124_cpu_v1'
B_OUT='exp_B124_MATCHED_40M_seed8_77_gpu23_v1'
MAIN_PHASES=('classical','rules','strict_seed8','strict_seed42','strict_seed77',
             'relaxed_seed8','relaxed_seed42','relaxed_seed77')
STEP=40_001_536
ATOL=2e-6
PROTOCOL_SHA='6a7ddb25d819b7f9c621c15a1c6aea522c3376ee73fe6440de1d5cf123618ebe'
ADDENDUM1_SHA='6b72cc1110d679ed84438a4e91e7443df16a27d6a1194381f46d3938687208a2'
ADDENDUM2_SHA='b3fcf351a0fb84af39b11c2cd69a8df4c9849562749dcfeea7a5a983e7c67ea1'
MAP_MANIFEST_SHA='54ba0231a4418b4ffba7c903a4780d98f5e9360b256467b024400ebe6027cd2a'
META=('map_id','map_sha256','source','split','pattern','tier','initial_pair_id',
      'start_r','start_c','start_heading','active_cells','max_steps',
      'time_straight_sec','time_turn_sec')
INT_FIELDS={'start_r','start_c','start_heading','active_cells','max_steps'}
FLOAT_FIELDS={'time_straight_sec','time_turn_sec'}


def need(ok,message):
    if not ok:raise ValueError(message)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def read(path):
    p=Path(path);need(not p.is_symlink(),'Symlink metadata refused: '+str(p))
    return json.loads(p.read_text(encoding='utf-8-sig'))

def csvread(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def inside(path,root):
    p=Path(path).resolve();r=Path(root).resolve()
    need(p==r or r in p.parents,'Receipt path escapes its output tree: '+str(path))
    return p

def number(value,label):
    n=float(value);need(math.isfinite(n),'Nonfinite '+label);return n

def equal_meta(a,b,keys=META):
    for k in keys:
        av=a.get(k,a.get('sha256') if k=='map_sha256' else None)
        bv=b.get(k,b.get('sha256') if k=='map_sha256' else None)
        need(av is not None and bv is not None,'Missing identity field '+k)
        if k in INT_FIELDS:okay=int(av)==int(bv)
        elif k in FLOAT_FIELDS:okay=abs(number(av,k)-number(bv,k))<=1e-12
        else:okay=str(av)==str(bv)
        need(okay,'Identity mismatch '+str(a.get('map_id'))+' '+k)

def initial_pair(rec):
    value=[rec['map_sha256'],'priority_mass',0,20260907,
           [int(rec['start_r']),int(rec['start_c'])],int(rec['start_heading'])]
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()

def metadata(rec):
    out={k:rec[k] for k in META}
    for k in INT_FIELDS:out[k]=int(out[k])
    for k in FLOAT_FIELDS:out[k]=number(out[k],k)
    need(initial_pair(out)==out['initial_pair_id'],'Initial pair does not bind map/start/heading.')
    need(out['max_steps']==5*out['active_cells'],'H5 horizon changed.')
    return out


@dataclass
class Contract:
    old_normalized_sha: str
    new: dict
    old: dict
    models: dict
    seed42_targets: dict
    main_files: dict
    abc_files: dict
    new_count: int=900
    val_count: int=180
    reference_count: int=4

    @property
    def main_package_id(self):return digest(self.main_files)
    @property
    def abc_package_id(self):return digest(self.abc_files)


def shipped_contract():
    folder=BASE/'adapter_resources'
    need(sha(folder/'contract.json')==CONTRACT_SHA,'Shipped adapter contract changed.')
    capsule=read(folder/'contract.json')
    for name,h in capsule['files'].items():need(sha(folder/name)==h,'Shipped adapter reference changed: '+name)
    models={r['family']+'_seed'+str(r['seed']):r for r in read(folder/'models.json')}
    return Contract(capsule['old_normalized_sha256'],
        {'replication/'+r['name']:r for r in csvread(folder/'new900_manifest.csv')},
        {r['map_id']:r for r in csvread(folder/'original_identity1400.csv')},models,
        read(folder/'seed42_checkpoint_targets.json'),
        read(folder/'main_package_manifest.json')['files'],
        read(folder/'abc_package_manifest.json')['files'])


class Collector:
    def __init__(self,root,contract):
        self.root=Path(root).resolve();self.c=contract;self.read_hashes={};self.rows=[]

    def tracked(self,path):
        p=Path(path);h=sha(p);self.read_hashes[str(p.resolve())]=h;return h

    def checked_files(self,folder,receipt,required=()):
        files=receipt.get('files',{});need(set(required)<=set(files),'Receipt omits required files: '+str(folder))
        for n,h in files.items():
            f=inside(Path(folder)/n,folder)
            need(f.is_file() and self.tracked(f)==h,'Committed artifact missing/changed: '+str(f))

    def package(self,relative,expected):
        p=self.root/relative;registry=read(p/'PACKAGE_SHA256.json')
        need(registry['files']==expected,'Unexpected reviewed package manifest: '+relative)
        for name,h in expected.items():
            f=inside(p/name,p);need(self.tracked(f)==h,'Reviewed package file changed: '+str(f))
        self.tracked(p/'PACKAGE_SHA256.json')

    def new_metadata(self):
        path=self.root/MAIN_OUT/'evaluation_manifest900.csv';records=csvread(path);self.tracked(path)
        need(len(records)==self.c.new_count and len({r['map_id'] for r in records})==len(records),'New900 membership count/uniqueness differs.')
        need(set(r['map_id'] for r in records)==set(self.c.new),'New900 membership differs from frozen manifest.')
        for r in records:
            x=self.c.new[r['map_id']]
            need(r['map_sha256']==r['sha256']==x['sha256'],'New900 map hash differs.')
            need(r['source']=='synthetic' and r['split']=='replication' and r['pattern']==x['pattern'] and r['tier']=='tier_'+x['tier'][-1],'New900 type identity differs.')
            for k in ('index','active_h','active_w','active_cells','bbox_h','bbox_w','total_priority'):
                need(int(r[k])==int(x[k]),'New900 manifest mismatch: '+k)
            metadata(r)  # Hash-bound start pair and native time/horizon fields.
        return {r['map_id']:r for r in records}

    def normalized(self,row,rec,name,evidence,source_key):
        equal_meta(row,rec)
        success=as_bool(row.get('success',row.get('is_success')))
        T=number(row.get('T',row.get('Tdagger_sec',row.get('fixed_cap_completion_score_sec'))),'Tdagger')
        L=number(row.get('L',row.get('Ltilde_sec',row.get('fixed_cap_weighted_first_visit_latency_sec'))),'Ltilde')
        cap=int(rec['max_steps'])*float(rec['time_turn_sec'])
        need(-ATOL<=T<=cap+ATOL and -ATOL<=L<=cap+ATOL,'Score lies outside common cap.')
        if not success:need(abs(T-cap)<=ATOL,'Failed route T must be fixed cap, not prefix time.')
        else:need(L<=T+ATOL,'Successful weighted latency exceeds T.')
        out=dict(row);out.update(metadata(rec));out.update(name=name,stage='Refined',success=int(success),T=T,L=L,
            evidence=evidence,source_key=source_key,mission_lambda_used_for_input='none')
        return out

    def old_validation(self,path):
        need(self.tracked(path)==self.c.old_normalized_sha,'Historical normalized source differs from reviewed snapshot.')
        rows=[];seen=set();maps=set()
        for r in csvread(path):
            if (r['split'],r['source'])!=('validation','synthetic'):continue
            name=canonical_name(r.get('name'))
            if name is None:continue
            rec=self.c.old[r['map_id']];metadata(rec);equal_meta(r,rec)
            pair=(r['map_id'],name);need(pair not in seen,'Duplicate historical Validation row.');seen.add(pair);maps.add(r['map_id'])
            # Preserve the original evidence (including any provisional label).
            rows.append(self.normalized(r,rec,name,r.get('evidence','pinned_old_normalized'),str(Path(path).resolve())))
        need(len(maps)==self.c.val_count,'Historical Validation membership differs.')
        self.rows.extend(rows)

    def _phase_name(self,phase,row):
        method=row['method']
        if phase=='classical':return method if method in N18 else None
        if phase=='rules':
            if method!='straight':return None
            need(int(row['seed'])==0,'Straight rule seed changed.');return 'straight'
        fam,seed=phase.split('_seed');need(method==fam.title()+'-PPO' and int(row['seed'])==int(seed),'PPO phase/method/seed mismatch.')
        return 'Strict_seed'+seed if fam=='strict' else 'Relaxed_B6_seed'+seed

    def _phase_receipt(self,out,phase,plan,count):
        f=out/'completed_phases'/(phase+'.json');receipt=read(f);self.tracked(f)
        need(receipt['state']=='completed' and receipt['phase']==phase and receipt['maps']==count,'Incomplete main phase: '+phase)
        expected=digest(dict(plan=plan['identity'],phase=phase))
        need(receipt['identity']==expected,'Main phase identity differs: '+phase)
        csvfile=out/'per_phase'/(phase+'.csv')
        need(self.tracked(csvfile)==receipt['csv_sha256'],'Main phase CSV changed: '+phase)
        return csvread(csvfile),expected

    def main_routes(self,records):
        out=self.root/MAIN_OUT;plan=read(out/'plan.json');self.tracked(out/'plan.json')
        need(plan['identity']==digest({k:v for k,v in plan.items() if k!='identity'}),'Main plan digest differs.')
        need(plan['package_id']==self.c.main_package_id and plan['n_maps']==self.c.new_count,'Main plan package/count differs.')
        for k,h in [('protocol_sha256',PROTOCOL_SHA),('addendum1_sha256',ADDENDUM1_SHA),('addendum2_sha256',ADDENDUM2_SHA),('map_manifest_sha256',MAP_MANIFEST_SHA)]:
            need(plan[k]==h,'Main plan frozen protocol differs: '+k)
        receipt=read(out/'PRIMARY_COMPLETE.json');self.tracked(out/'PRIMARY_COMPLETE.json')
        need(receipt['state']=='completed' and receipt['maps']==self.c.new_count,'Main primary evaluation is not complete.')
        for k in ('protocol_sha256','addendum1_sha256','addendum2_sha256'):need(receipt[k]==plan[k],'Main completion protocol mismatch.')
        gate=read(out/'REFERENCE_GATE_PASS.json');self.tracked(out/'REFERENCE_GATE_PASS.json')
        need(gate['state']=='passed' and gate['plan_id']==plan['identity'] and gate['maps']==self.c.reference_count,'Main native reference gate did not pass.')
        for phase in MAIN_PHASES:self._phase_receipt(out,'gate_'+phase,plan,self.c.reference_count)
        for phase,model in self.c.models.items():
            need(model['step']==STEP and self.tracked(self.root/model['relative_path'])==model['sha256'],'Main fixed model changed: '+phase)
        for phase in MAIN_PHASES:
            allrows,phase_id=self._phase_receipt(out,phase,plan,self.c.new_count)
            csvselected={}
            for r in allrows:
                if r['stage'].lower()!='refined':continue
                name=self._phase_name(phase,r)
                if name is None:continue
                rec=records.get(r['map_id']);need(rec is not None,'Unregistered main map.')
                if phase in self.c.models:need(r['checkpoint_sha256']==self.c.models[phase]['sha256'],'Main row checkpoint mismatch.')
                key=(r['map_id'],name);need(key not in csvselected,'Duplicate main phase candidate.')
                csvselected[key]=self.normalized(r,rec,name,'verified_new900_native_refined',str(out/'per_phase'/(phase+'.csv')))
            expected_names=N18 if phase=='classical' else (('straight',) if phase=='rules' else (('Strict_seed' if phase.startswith('strict') else 'Relaxed_B6_seed')+phase.split('_seed')[1],))
            need(set(csvselected)=={(mid,n) for mid in records for n in expected_names},'Main candidate membership incomplete: '+phase)
            for mid,rec in records.items():
                folder=out/'routes'/phase/hashlib.sha256(mid.encode()).hexdigest()[:24]
                co=read(folder/'complete.json');self.tracked(folder/'complete.json')
                need(co['identity']==dict(plan=phase_id,map_id=mid,map_sha256=rec['map_sha256'],initial_pair_id=rec['initial_pair_id']),'Main per-map receipt identity differs.')
                self.checked_files(folder,co,('rows.json','traces.npz','audit.json'))
                selected={}
                for raw in read(folder/'rows.json'):
                    if raw['stage'].lower()!='refined':continue
                    n=self._phase_name(phase,raw)
                    if n is None:continue
                    need(n not in selected,'Duplicate committed main candidate.')
                    selected[n]=self.normalized(raw,rec,n,'verified_new900_native_refined',str(folder/'rows.json'))
                need(set(selected)==set(expected_names),'Committed main candidate membership differs.')
                for n,row in selected.items():
                    csvrow=csvselected[(mid,n)];equal_meta(row,csvrow)
                    need(row['T']==csvrow['T'] and row['L']==csvrow['L'] and row['success']==csvrow['success'],'Main aggregate CSV differs from committed map row.')
                    if phase in self.c.models:need(row['checkpoint_sha256']==self.c.models[phase]['sha256'],'Committed main model differs.')
                    self.rows.append(row)
        return plan

    def abc_plan(self,records):
        out=self.root/ABC_OUT;plan=read(out/'plan.json');self.tracked(out/'plan.json')
        par=plan['parameters'];need(plan['identity']==digest(par),'ABC plan digest differs.')
        need(par['package_id']==self.c.abc_package_id and par['new900_manifest_sha256']==MAP_MANIFEST_SHA,'ABC reviewed package/manifest differs.')
        maps={}
        for split,filename in [('validation','validation180_manifest.csv'),('replication','new900_manifest.csv')]:
            path=out/filename;rr=csvread(path);self.tracked(path)
            expected=par['membership'][split];fields=tuple(expected[0])
            need([{k:r[k] for k in fields} for r in rr]==expected,'ABC frozen membership/order differs: '+split)
            count=self.c.val_count if split=='validation' else self.c.new_count
            need(len(rr)==count and len({r['map_id'] for r in rr})==count,'ABC count/uniqueness differs.')
            for r in rr:equal_meta(r,self.c.old[r['map_id']] if split=='validation' else records[r['map_id']])
            maps[split]={r['map_id']:r for r in rr}
        return plan,maps

    def _binding(self,key,base,plan):
        path=base/'binding.json';binding=read(path);self.tracked(path)
        native=binding['native'];cp=native['checkpoint']
        need(binding['key']==native['key']==key and cp['num_timesteps']==STEP,'ABC binding policy/final step differs.')
        need(binding['device']=='cpu' and binding['torch_threads']==1 and binding['optimizer_updates']==0,'ABC inference settings differ.')
        need(re.fullmatch('[0-9a-f]{64}',cp['sha256']) is not None and self.tracked(cp['path'])==cp['sha256'],'ABC model hash differs.')
        budget=0 if key=='strict_seed42' else int(key.split('_')[0][1:]);seed=int(key.split('_seed')[1])
        need(native['seed']==seed and native['B']==budget and native['beta']==.5,'ABC seed/B/training beta differs.')
        for name,h in binding['source_files'].items():need(self.tracked(name)==h,'ABC bound source changed: '+name)
        if key=='strict_seed42':need(cp['sha256']==self.c.models[key]['sha256'],'Strict42 model differs from main six-model registry.')
        elif seed==42:need(cp['sha256']==self.c.seed42_targets['B'+str(budget)]['sha256'],'Historical B seed42 model changed.')
        else:
            for filename in ('training_result.json','evaluation_test_result.json'):
                f=self.root/B_OUT/key/filename;r=read(f)
                need(str(f.resolve()) in binding['source_files'] and self.tracked(f)==binding['source_files'][str(f.resolve())],'B source receipt not bound.')
                need(r['state']=='completed' and r['job_id']==key and r['B']==budget and r['seed']==seed,'B source receipt identity differs.')
                if filename=='training_result.json':need(r['final_model_sha256']==cp['sha256'] and r['actual_timesteps']==STEP,'B training checkpoint differs.')
                else:need(r['checkpoint']['sha256']==cp['sha256'] and r['n_maps']==1220,'B original Test receipt differs.')
        gatepath=base/'REFERENCE_GATE_PASS.json';gate=read(gatepath);self.tracked(gatepath)
        need(gate['state']=='passed' and gate['maps']==self.c.reference_count and gate['Raw_and_Refined'] is True,'ABC native Raw/Refined gate did not pass.')
        need(gate['identity']==digest(dict(plan=plan['identity'],binding=binding,phase='reference_gate')),'ABC reference gate identity differs.')
        need(gate['checkpoint']['sha256']==cp['sha256'] and gate['tolerance_sec']==ATOL,'ABC reference gate model/tolerance differs.')
        return binding

    def _abc_dataset(self,key,base,plan,binding,split,records):
        target=base/split;path=target/'complete.json'
        if not path.exists():return None,[]
        co=read(path);self.tracked(path);count=len(records)
        need(co['state']=='completed' and co['policy']==key and co['split']==split and co['maps']==count,'ABC dataset completion differs.')
        manifest=self.root/ABC_OUT/('validation180_manifest.csv' if split=='validation' else 'new900_manifest.csv')
        identity=digest(dict(plan=plan['identity'],binding=binding,dataset=split,manifest_sha256=sha(manifest)))
        need(co['identity']==identity and co['checkpoint']['sha256']==binding['native']['checkpoint']['sha256'],'ABC dataset identity/model differs.')
        self.checked_files(target,co,('raw_per_map.csv','refined_per_map.csv','refinement_audit_per_map.csv','identity.json','summary.json'))
        cp=binding['native']['checkpoint'];name=canonical_name(key);need(name is not None,'Unregistered ABC policy.')
        per=csvread(target/'refined_per_map.csv');need(len(per)==count and {r['map_id'] for r in per}==set(records),'ABC Refined CSV membership differs.')
        by={r['map_id']:r for r in per};output=[]
        for mid,rec in records.items():
            folder=target/'maps'/hashlib.sha256(mid.encode()).hexdigest();mc=read(folder/'complete.json');self.tracked(folder/'complete.json')
            need(mc['identity']==digest(dict(dataset=identity,map_id=mid,sha256=rec['sha256'],initial_pair_id=rec['initial_pair_id'])),'ABC map receipt identity differs.')
            self.checked_files(folder,mc,('raw_metrics.json','refined_metrics.json','raw_trace.npz','refined_trace.npz','refinement_audit.json','segments.csv'))
            row=read(folder/'refined_metrics.json');csvrow=by[mid]
            for r in (row,csvrow):
                need(r['stage']=='refined_stage2_common_fixed_heading_T' and as_bool(r['connection_refinement']),'ABC row is not original common Refined output.')
                need(r['job_id']==key and int(r['checkpoint_step'])==STEP and r['checkpoint_sha256']==cp['sha256'],'ABC row model identity differs.')
                need(int(r['train_seed'])==binding['native']['seed'] and int(r['effective_B'])==binding['native']['B'],'ABC row seed/B differs.')
            n=self.normalized(row,rec,name,'verified_ABC_native_refined',str(folder/'refined_metrics.json'))
            q=self.normalized(csvrow,rec,name,'verified_ABC_native_refined',str(target/'refined_per_map.csv'))
            need(n['T']==q['T'] and n['L']==q['L'] and n['success']==q['success'],'ABC aggregate CSV differs from committed map.')
            output.append(n)
        return co,output

    def abc_routes(self,plan,records):
        states={}
        for key in (*EXTRAS,'strict_seed42'):
            base=self.root/ABC_OUT/'policies'/key
            held_path=self.root/ABC_OUT/'held'/(key+'.json')
            held=read(held_path) if held_path.is_file() else None
            if held is not None:
                need(held['state']=='held' and held['policy']==key,'Held policy identity differs.')
                self.tracked(held_path)
            # A missing completion is pending. A present but corrupted receipt
            # is an error, never permission to silently switch to C6.
            if not (base/'REFERENCE_GATE_PASS.json').is_file():
                need(not (base/'complete.json').exists(),'ABC complete exists without reference gate.')
                states[key]={'state':'held' if held else 'pending','reason':held.get('error') if held else 'native_reference_gate_not_yet_committed'};continue
            binding=self._binding(key,base,plan);done={};rows=[]
            for split in ('validation',) if key=='strict_seed42' else ('validation','replication'):
                receipt,rr=self._abc_dataset(key,base,plan,binding,split,records[split]);done[split]=receipt;rows.extend(rr)
            if (base/'complete.json').is_file():
                co=read(base/'complete.json');self.tracked(base/'complete.json')
                need(co['state']=='completed' and co['policy']==key and co['plan']==plan['identity'],'ABC policy completion identity differs.')
                need(co['binding_sha256']==digest(binding) and co['checkpoint_sha256']==binding['native']['checkpoint']['sha256'],'ABC policy binding/model differs.')
                need(co['reference_gate_sha256']==self.tracked(base/'REFERENCE_GATE_PASS.json'),'ABC gate receipt changed.')
                need(co['route_index_sha256']==self.tracked(base/'route_index.csv'),'ABC route index changed.')
                required={'validation'} if key=='strict_seed42' else {'validation','replication'}
                need({r['split'] for r in co['datasets']}==required and all(done[s] for s in required),'ABC complete omits required dataset.')
                for item in co['datasets']:
                    path=inside(item['receipt'],base);need(path==base/item['split']/'complete.json' and self.tracked(path)==item['sha256'],'ABC dataset completion link differs.')
                total=self.c.val_count+(0 if key=='strict_seed42' else self.c.new_count)
                need(co['maps']==total and co['identity_gate']=='passed' and co['validation_complete']==self.c.val_count and co['new900_complete']==(0 if key=='strict_seed42' else self.c.new_count),'ABC policy completion counts differ.')
                states[key]=dict(state='completed',identity_gate='passed',validation_complete=self.c.val_count,
                    new900_complete=0 if key=='strict_seed42' else self.c.new_count,checkpoint_sha256=co['checkpoint_sha256'])
            else:
                states[key]=dict(state='held' if held else 'pending',reason=held.get('error') if held else 'policy_completion_not_committed',identity_gate='passed',validation_complete=self.c.val_count if done['validation'] else 0,
                    new900_complete=self.c.new_count if done.get('replication') else 0,checkpoint_sha256=binding['native']['checkpoint']['sha256'])
            self.rows.extend(rows)
        return {'policies':states,'evidence':'validated_model_gate_policy_dataset_map_hash_chain'}

    def finish_rows(self):
        seen=set()
        for r in self.rows:
            key=r['split'],r['source'],r['map_id'],r['name']
            need(key not in seen,'Duplicate assembled candidate: '+str(key));seen.add(key)
        return sorted(self.rows,key=lambda r:(r['split'],r['source'],r['map_id'],r['name']))


def write_csv(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r));tmp=path.with_suffix('.writing')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    tmp.replace(path)

def analysis_readiness(rows,contract,primary):
    """A is chosen on Validation; its chosen setting must also have new scores."""
    names=A_candidate_names(primary)
    val={m:{} for m,r in contract.old.items() if r['split']=='validation'}
    new={m:set() for m in contract.new}
    for r in rows:
        if r['split']=='validation':val[r['map_id']][r['name']]=Candidate(r['name'],float(r['T']),float(r['L']),as_bool(r['success']))
        elif r['split']=='replication':new[r['map_id']].add(r['name'])
    missing={n:sum(n not in panel for panel in val.values()) for n in names}
    missing={k:v for k,v in missing.items() if v};chosen={};absent={}
    if not missing:
        for lam in LAMBDAS:
            name,_,_=fixed_selection(val,tuple(names),lam)
            chosen[str(lam)]=name
            count=sum(name not in cs for cs in new.values())
            if count:absent[str(lam)]={'configuration':name,'missing_new_maps':count}
    return dict(formal_A_ready=not missing and not absent,validation_panel_ready=not missing,
        A_candidate_count=len(names),A_candidate_names=list(names),A_primary=primary,
        missing_Validation_configurations=missing,A_configuration_from_Validation=chosen,
        missing_selected_A_replication=absent)


def assemble(root,output,old_source=None):
    root=Path(root).resolve();out=Path(output).resolve()
    for name in (MAIN_OUT,ABC_OUT,MAIN_PKG,ABC_PKG):
        reserved=root/name
        need(out!=reserved and reserved not in out.parents,'Use a separate analysis output folder.')
    need(not out.exists() or not any(out.iterdir()),'Use an empty output folder; preserve prior input snapshots.')
    c=shipped_contract();col=Collector(root,c)
    col.package(MAIN_PKG,c.main_files);col.package(ABC_PKG,c.abc_files)
    records=col.new_metadata();col.old_validation(old_source or BASE/'inputs/normalized_candidate_scores.csv')
    col.main_routes(records);plan,maps=col.abc_plan(records);completion=col.abc_routes(plan,maps)
    rows=col.finish_rows();primary,gate=choose_primary(completion)
    ready=analysis_readiness(rows,c,primary)
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'normalized_inputs.csv',rows)
    (out/'completion_manifest.json').write_text(json.dumps(completion,indent=2,sort_keys=True)+'\n')
    report=dict(version='abc_inputs_receipt_adapter_v1_1_20261202',created_at=datetime.now(timezone.utc).isoformat(),
        input_profile='Validation180_pinned_old_plus_authenticated_ABCsupplement_and_New900_only',
        rows=len(rows),primary=primary,primary_gate=gate,**ready,
        main_C21_unchanged=True,new_maps_generated=0,policy_inferences=0,route_replays=0,
        fixed_route_rescore='unavailable_for_candidates_without_verified_motion_statistics; final route export required',
        source_file_sha256=col.read_hashes,shipped_contract_sha256=CONTRACT_SHA,
        files={n:sha(out/n) for n in ('normalized_inputs.csv','completion_manifest.json')})
    (out/'ASSEMBLE_COMPLETE.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite-root',required=True);p.add_argument('--output',required=True)
    p.add_argument('--old-normalized',help='Optional exact pinned old CSV; SHA256 must match')
    a=p.parse_args();r=assemble(a.suite_root,a.output,a.old_normalized)
    print(json.dumps({k:r[k] for k in ('primary','formal_A_ready','missing_Validation_configurations','missing_selected_A_replication','rows')},indent=2))
    print('Output:',Path(a.output).resolve())
    if not r['formal_A_ready']:print('Formal A/B/C analysis waits for missing Validation configurations or the Validation-selected A on new maps; no silent candidate deletion.')

if __name__=='__main__':main()
