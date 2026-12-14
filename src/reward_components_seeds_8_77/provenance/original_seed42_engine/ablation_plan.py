"""Authenticated continuation of each OWN NTERM/NCOV 5M checkpoint.
Never initializes from FULL or modifies a source run. No training in this module.
"""
from __future__ import annotations
from collections import Counter
from copy import deepcopy
from pathlib import Path
import hashlib, json, os, shutil, zipfile
import b124_native_support as U
import b124_engine as E

VERSION='cost11_B6_NTERM_NCOV_own5M_to40M_cp5M_val1M_v1_20261004'
PACKAGE=Path(__file__).resolve().parent
CASES=('NTERM','NCOV')
SOURCE_STEP=5_005_312
TARGET_STEP=40_001_536
DEFAULT_OUT='chapter4_COST11_B6_NTERM_NCOV_own5M_to40M_CP5M_VAL1M_seed42'
DEFAULT_SOURCE='chapter4_C3NT_COST11_NTERM_NCOV_H5_H10_seed42'
DEFAULT_FULL='chapter4_COST11_B6_beta05_EXISTING20M_to40M_CP5M_VAL1M_seed42'
TRAINER='trainers_ch4_cost11_reward_horizon'
CORE='cost11_ablation_generated_core'
LOGGER='cost11_ablation_generated_logging'
FEATURES='nrg1_c3nt_cost5_features'


def receipt(case):
    U.require(case in CASES,'Unknown ablation '+str(case))
    return U.read(PACKAGE/'evidence'/f'{case}_source.json')


def codes():
    return {str(p.relative_to(PACKAGE)):U.sha(p) for p in sorted(PACKAGE.rglob('*'))
            if p.is_file() and (p.parent==PACKAGE and p.suffix=='.py' or p.parent==PACKAGE/'evidence' and p.suffix=='.json')}


def resolve(root,path):
    p=Path(path).expanduser();return (p if p.is_absolute() else Path(root)/p).resolve()


def overlap(a,b):
    a,b=Path(a).resolve(),Path(b).resolve();return a==b or a in b.parents or b in a.parents


def source_root(root,case,explicit=None):
    p=resolve(root,explicit if explicit is not None else DEFAULT_SOURCE+'/'+case.lower()+'_h5')
    if p.name=='run_spec.json':p=p.parent
    if (p/'run_spec.json').is_file():
        U.require(p.parent.name=='runs','Run directory must be inside runs/');base,run=p.parent.parent,p
    else:base,run=p,p/'runs'/receipt(case)['source_run_id']
    U.require((base/'protocol.json').is_file() and (run/'run_spec.json').is_file(),
        f'Original {case} H5 input missing: {base}\nUse --{case.lower()}-root /actual/{case.lower()}_h5. No FULL/COST5/H10 or fresh fallback.')
    return base,run


def identity(sp,st,rows):
    content=dict(spec=sp,settings=st,maps=[(r['map_id'],r['sha256']) for r in rows if r['source']=='synthetic' and r['split']=='train'])
    return hashlib.sha256(json.dumps(content,sort_keys=True,default=str).encode()).hexdigest()


def validate_definition(case,sp,st):
    expected=receipt(case)
    U.require(sp==expected['spec'],'Own original '+case+' run_spec differs from uploaded result. Do not substitute FULL.')
    U.require(st==expected['settings'],'Own original '+case+' 5M settings differ from uploaded record')
    full=U.read(PACKAGE/'evidence/existing20M_run_spec.json')
    fst=U.read(PACKAGE/'evidence/existing20M_continuation_protocol.json')['request']['settings']
    U.require(sp['environment']==full['environment'] and sp['beta']==.5 and sp['seed']==42,'B6/beta/physics differs from current FULL comparison')
    pp=deepcopy(st['ppo']);pp['learning_rate_initial']=pp['learning_rate_floor']=5e-5
    U.require(pp==fst['ppo'],'Continuation PPO settings differ from original FULL20M')
    for k in ('num_envs','map_sequence_seed','torch_threads','resume_every_timesteps','resume_keep_generations'):
        U.require(st[k]==fst[k],'Sampling/recovery/parallelism differs: '+k)
    rd=sp['reward_definition'];cv,term=(1.,0.) if case=='NTERM' else (0.,2.)
    U.require(rd['coverage_multiplier']==cv and rd['success_terminal']==term and rd['failure_terminal']==0.,'Wrong reward removal switches')
    U.require(rd['cost_multiplier']==11. and sp['environment']['step_budget_factor']==5. and sp['environment']['detour_budget_max']==6,'Wrong COST/B/H')
    U.require(sp['reward_horizon_ablation']['completion_state_independent_of_terminal_reward'] is True,'NTERM success must not depend on terminal reward')
    return expected


def copy_verified(src,dst):
    src,dst=Path(src),Path(dst);U.require(src.is_file() and not src.is_symlink(),'Missing/symlink source '+str(src))
    h=U.sha(src);dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists():U.require(dst.is_file() and not dst.is_symlink() and U.sha(dst)==h,'Existing copied input changed '+str(dst));return
    tmp=dst.with_name(dst.name+f'.writing.{os.getpid()}')
    try:
        shutil.copyfile(src,tmp);U.require(U.sha(tmp)==h==U.sha(src),'Input changed during copy '+str(src));os.replace(tmp,dst)
    finally:
        if tmp.exists():tmp.unlink()


def inspect_source(root,base,run,case):
    required=('run_spec.json','training_settings.json','status.json','checkpoints.json')
    for n in required:U.require((run/n).is_file(),'Missing original '+str(run/n))
    sp,st,status,cps=[U.read(run/n) for n in required];r=validate_definition(case,sp,st)
    proto=U.read(base/'protocol.json');mf=base/'manifest.csv'
    U.require(U.sha(base/'protocol.json')==r['source_protocol_sha256']==sp['nrg1_protocol_sha256'],'Original protocol hash mismatch')
    U.require(proto['request']['spec']=={k:v for k,v in sp.items() if k!='nrg1_protocol_sha256'} and proto['request']['settings']==st,'Frozen protocol and run differ')
    U.require(mf.is_file() and U.sha(mf)==proto['manifest_sha256'],'Original manifest missing/changed '+str(mf))
    mm=U.rows(mf)
    U.require(Counter((x['source'],x['split']) for x in mm)=={('synthetic','train'):900,('synthetic','validation'):180,('synthetic','test'):720,('osm','test'):500},'Wrong dataset partitions')
    for k in ('map_id','sha256'):U.require(len({x[k] for x in mm})==2300,'Duplicate/cross-split '+k)
    U.require(status.get('state')=='completed' and status.get('actual_timesteps')==SOURCE_STEP and status.get('requested_timesteps')==5_000_000,'Need own completed final5M; refuse incomplete/live/other model')
    U.require(status.get('identity')==identity(sp,st,mm),'Original train900 identity/order mismatch')
    for k in ('episodes','ppo_epoch_counter'):U.require(type(status.get(k)) is int and status[k]>0,'Missing '+k)
    cp=[x for x in cps if x.get('final')]
    U.require(len(cp)==1 and cp[0]['num_timesteps']==SOURCE_STEP and cp[0]['sha256']==r['source_checkpoint_sha256'],'Wrong registered 5M checkpoint')
    model=run/'last_model.zip'
    U.require(model.is_file() and not model.is_symlink() and U.sha(model)==cp[0]['sha256'],'Original final model missing/changed '+str(model))
    with zipfile.ZipFile(model) as z:
        U.require(z.getinfo('data').file_size<32_000_000,'Oversized checkpoint metadata')
        d=json.loads(z.read('data'));sb3=z.read('_stable_baselines3_version').decode().strip()
        U.require('policy.pth' in z.namelist() and 'policy.optimizer.pth' in z.namelist(),'Policy/Adam missing')
    U.require(d.get('num_timesteps')==SOURCE_STEP and d.get('_n_updates')==status['ppo_epoch_counter'] and d.get('seed')==42 and d.get('n_envs')==8,'Checkpoint counters/settings differ')
    software=U.read(PACKAGE/'evidence/uploaded_B124_plan.json')['software']
    U.require(sb3==software['stable-baselines3'],'Original SB3 version differs')
    snapshot=base/'source_snapshot'
    for n,h in r['runtime_hashes'].items():
        U.require(proto['snapshot_hash'].get(n)==h and (snapshot/n).is_file() and U.sha(snapshot/n)==h,'Own frozen ablation source missing/changed '+str(snapshot/n))
    protected={str(run/n):U.sha(run/n) for n in required}
    protected.update({str(base/'protocol.json'):U.sha(base/'protocol.json'),str(mf):U.sha(mf),str(model):U.sha(model)})
    logs=[]
    for rank in range(8):
        f=run/f'map_order_rank{rank}.csv';U.require(f.is_file(),'Original sampler history missing '+str(f));rr=U.rows(f)
        U.require(rr and all(None not in x and all(v is not None for v in x.values()) for x in rr),'Malformed sampler log '+str(f))
        pos=[int(x['sequence_position']) for x in rr]
        U.require(pos==list(range(pos[0],pos[-1]+1)) and pos[0]>=1,'Non-contiguous sampler log')
        U.require(all(int(x['rank'])==rank and int(x['episode'])==p for x,p in zip(rr,pos)),'Sampler rank/episode mismatch')
        logs.append(f);protected[str(f)]=U.sha(f)
    # Relocate data only after original identity and membership have been verified.
    for x in mm:
        candidates=[Path(x['path']),root.parent/x['map_id']]
        if '/uav_chapter4_suite_v2/' in x['path']:candidates.append(root/x['path'].split('/uav_chapter4_suite_v2/',1)[1])
        f=next((q for q in candidates if q.is_file()),None)
        U.require(f is not None,'Map missing: '+x['map_id']);x['path']=str(f.resolve())
    return dict(base=base,run=run,spec=sp,settings=st,status=status,checkpoint=dict(cp[0],path=str(model)),manifest=mm,logs=logs,protected=protected,software=software,runtime_hashes=r['runtime_hashes'],version=r['version'])


def make_plan(root,top,case,gpu,explicit=None,full_root=None):
    root,top=Path(root).resolve(),Path(top).resolve();out=top/case;code=codes()
    U.require(gpu>=0 and gpu!=1,'GPU1 is reserved for the existing FULL B6 job')
    if (out/'plan.json').is_file():
        p=U.read(out/'plan.json');U.require(p.get('version')==VERSION and p.get('case')==case and p['package_hashes']==code,'Output belongs to another code/case')
        U.require(p['root']==str(root) and p['out']==str(out) and p['gpus']==[gpu],'Resume root/device changed')
        if explicit:U.require(str(source_root(root,case,explicit)[1])==p['existing_source']['original_run'],'Resume source changed')
        if full_root:U.require(str(resolve(root,full_root))==p['full_reference_root'],'FULL reference changed')
        E.verify_plan(p);return p
    base,run=source_root(root,case,explicit)
    fr=resolve(root,full_root or DEFAULT_FULL)
    for path in (root,PACKAGE,base,fr):
        U.require(top!=path and top not in path.parents and (path not in top.parents or path==root),'Output overlaps protected input '+str(path))
    allowed={'initializing.json','source5M','_runtime','manifest.csv','audit'}
    if out.exists():U.require(not set(x.name for x in out.iterdir())-allowed,'Unrecognized nonempty case output')
    src=inspect_source(root,base,run,case)
    U.freeze(out/'initializing.json',dict(version=VERSION,case=case,gpu=gpu,source=str(run),source_checkpoint_sha256=src['checkpoint']['sha256'],package_hashes=code))
    snap=out/'_runtime'/'relaxed'
    for name in src['runtime_hashes']:copy_verified(base/'source_snapshot'/name,snap/name)
    imported=out/'source5M'
    for n in ('run_spec.json','training_settings.json','status.json','checkpoints.json','last_model.zip'):copy_verified(run/n,imported/n)
    copy_verified(base/'protocol.json',imported/'source_protocol.json')
    for f in src['logs']:copy_verified(f,imported/f.name)
    U.csv_write(out/'manifest.csv',src['manifest'])
    protected={str(f):U.sha(f) for f in imported.iterdir() if f.is_file()}
    # Source metadata is immutable; the source model itself is copied, not edited.
    for f,h in src['protected'].items():
        if not f.endswith('.zip'):protected[f]=h
    e=dict(original_base=str(base),original_run=str(run),snapshot_run=str(imported),checkpoint_path=str(imported/'last_model.zip'),checkpoint_sha256=src['checkpoint']['sha256'],actual_step=SOURCE_STEP,episodes=src['status']['episodes'],epoch_counter=src['status']['ppo_epoch_counter'],source_training_identity=src['status']['identity'])
    p=dict(version=VERSION,case=case,root=str(root),out=str(out),top_out=str(top),Bs=[6],gpus=[gpu],beta=.5,seed=42,stage_targets=[5_000_000,20_000_000,40_000_000],active_stages=[1,2],target=40_000_000,source_actual_step=SOURCE_STEP,expected_validation_milestones=list(range(6,41)),checkpoint_interval=5_000_000,validation_interval=1_000_000,optimizer_block=8192,initial_seed=20260907,evaluation_seed=42,template_spec=src['spec'],template_settings=src['settings'],template_training_identity=src['status']['identity'],software=src['software'],runtime={'relaxed':dict(path=str(snap),hashes=src['runtime_hashes'],version=src['version'])},manifest=str(out/'manifest.csv'),manifest_sha256=U.sha(out/'manifest.csv'),protected=protected,package_hashes=code,baseline_hashes={},existing_source=e,full_reference_root=str(fr),raw_only=True,connection_refinement=False,initial_training='own original ablation5M policy+Adam, NOT FULL warm start, NOT fresh',segment_boundaries='original0->5M retained; new5->20M and20->40M; policy+Adam and sampler progress kept; partial episodes/global RNG restart at segment boundaries; later interruptions use native full-state recovery',full_comparison='same final40M COST11 B6 beta=.5 settings; different reward and individual training histories; final Refined comparison requires actual separate common refinement')
    U.write(out/'audit/source_import.json',dict(case=case,selected=e,own_reward_source=True,FULL_weights_used=False,original_files_sha256=src['protected'],native_source_hashes=src['runtime_hashes']))
    U.write(out/'plan.json',p);E.verify_plan(p);return p


def segment_paths(plan,B,stage):
    U.require(B==6 and stage in (1,2),'Only B6 existing5M->20M->40M is supported')
    base=Path(plan['out'])/('continue_5_20M' if stage==1 else 'continue_20_40M')
    return base,base/'runs'/f'ppo_COST11_{plan["case"]}_B6_beta05_seed42_to{20 if stage==1 else 40}M'


def segment_spec(plan,B,stage):
    base,run=segment_paths(plan,B,stage)
    sp,st=deepcopy(plan['template_spec']),deepcopy(plan['template_settings'])
    for k in ('nrg1_protocol_sha256','continuation','continuation_protocol_sha256','source_protocol_sha256'):sp.pop(k,None);st.pop(k,None)
    sp.update(run_id=run.name,configuration_id=run.name,stage='own_ablation_continuation',fresh_weights=False,source_weights_used=True)
    sp['reward_horizon_ablation'].update(fresh_weights=False,source_weights_used=True,continuation_source='own original '+plan['case']+'5M (not FULL)')
    st.update(total_timesteps=E.STAGES[stage],checkpoint_every_timesteps=5_000_000,device='cuda:0',retain_completed_resume=True)
    st['ppo']['learning_rate_initial']=st['ppo']['learning_rate_floor']=5e-5
    if stage==1:
        e=plan['existing_source'];source_run=e['snapshot_run'];path=e['checkpoint_path'];h=e['checkpoint_sha256'];step=e['actual_step'];episodes=e['episodes'];epochs=e['epoch_counter']
    else:
        _,old=segment_paths(plan,B,1);cp,status=E.final_checkpoint(old)
        source_run=str(old);path=cp['path'];h=cp['sha256'];step=int(cp['num_timesteps']);episodes=status['episodes'];epochs=status['ppo_epoch_counter']
        U.require(step==20_004_864,'Stage2 must start from this ablation final20M')
    entry=dict(B=B,beta=.5,reward_case=plan['case'],stage_index=stage,target=E.STAGES[stage],source_run=source_run,source_model=path,source_sha256=h,source_step=step,source_episodes=episodes,source_epoch_counter=epochs)
    st['b124_segment']=entry;sp['b124_protocol']=deepcopy(entry)
    return sp,st

_NATIVE_EXTRACT=E.extract_train

def extract_train(source,continued):
    U.require(continued,'Fresh/FULL warm-start training is not allowed')
    text=_NATIVE_EXTRACT(source,True)
    before='            _b124_start(self.model, spec, settings, out, checkpoints, save_resume)\n'
    after=('            if int(self.model.num_timesteps) > int(settings["b124_segment"]["source_step"]):\n'
           '                _b124_start(self.model, spec, settings, out, checkpoints, save_resume)\n')
    U.require(text.count(before)==1,'Native validation start hook changed')
    text=text.replace(before,after,1);compile(text,'own_ablation_continue_patch.py','exec');return text
