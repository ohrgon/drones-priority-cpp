"""Use original case-specific reward/CNN/physics modules without changing them."""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import importlib, importlib.metadata, sys, math
import b124_engine as E
import b124_native_support as U
import ablation_plan as P


def runtime(plan,B,family='relaxed',train=False):
    U.require(B==6 and family=='relaxed','Only own B6 ablation runtime is allowed')
    info=plan['runtime']['relaxed'];snap=Path(info['path']).resolve();hashes=info['hashes']
    for n,h in hashes.items():U.require(U.sha(snap/n)==h,'Frozen ablation runtime changed '+n)
    sys.dont_write_bytecode=True;sys.path.insert(0,str(snap));importlib.invalidate_caches()
    mods=[]
    for n in (P.TRAINER,'full_v2_utils',P.CORE,P.FEATURES,P.LOGGER,'resume_ch4','core_ch4'):
        m=importlib.import_module(n);U.require(Path(m.__file__).resolve().parent==snap,'Wrong imported native module '+n);mods.append(m)
    trainer,utils,core,features,logger,recovery,initial=mods
    for m in list(sys.modules.values()):
        f=getattr(m,'__file__',None)
        if f and Path(f).suffix=='.py' and Path(f).resolve().parent==snap:
            U.require(Path(f).name in hashes and U.sha(f)==hashes[Path(f).name],'Unauthenticated dependency '+str(f))
    for name in ('torch','numpy','gymnasium','stable-baselines3','sb3-contrib'):
        actual=importlib.metadata.version(name);expected=plan['software'].get(name)
        U.require(actual==expected,f'Use original dqn_env: {name}: expected {expected}, got {actual}; no automatic upgrades')
    cv,term=(1.,0.) if plan['case']=='NTERM' else (0.,2.)
    U.require(core.VERSION==info['version']==logger.C3NT_VERSION and core.COST_MULTIPLIER==11. and core.NORMALIZATION_STEP_FACTOR==5.,'Wrong native version/COST')
    U.require(core.FIRST_VISIT_SCALE==cv and core.SUCCESS_REWARD==term and core.ABLATION_CASE==plan['case'].lower()+'_h5','Wrong native reward removal')
    import torch
    torch.set_num_threads(plan['template_settings']['torch_threads'])
    if train:U.require(torch.cuda.is_available() and torch.cuda.device_count()==1,'Assigned physical GPU is unavailable; no CPU/fresh fallback')
    logger.install(trainer,utils)
    cfg=trainer.ExperimentEnvConfig(**plan['template_spec']['environment']);c=trainer.make_core(cfg)
    U.require(isinstance(c,core.C3NoClockMixin) and c.config==cfg,'Reward core not installed')
    rr=utils.load_manifest(plan['manifest'],50,verify_files=False)
    tr=[r for r in rr if r.source=='synthetic' and r.split=='train']
    va=sorted([r for r in rr if r.source=='synthetic' and r.split=='validation'],key=lambda r:(r.source,str(r.tier),r.pattern,r.map_id))
    te=sorted([r for r in rr if r.split=='test'],key=lambda r:(0 if r.source=='synthetic' else 1,str(r.tier),r.pattern,r.map_id))
    U.require((len(tr),len(va),len(te))==(900,180,1220),'Dataset partitions changed')
    U.require(trainer.run_identity(plan['template_spec'],plan['template_settings'],tr)==plan['template_training_identity'],'Native training identity mismatch')
    return SimpleNamespace(trainer=trainer,utils=utils,core=core,features=features,recovery=recovery,initial=initial,cfg=cfg,train=tr,val=va,tests=te)


def audit_reward(rt,case):
    """Check reward-only intervention, singleton success, exact cap, timeout."""
    import numpy as np
    cv,term=(1.,0.) if case=='NTERM' else (0.,2.)
    checked=0
    for n in (1,10,100):
        for beta in (0.,.5,1.):
            for complete in (False,True):
                d=rt.core.reward_parts(new_count=1,n_active=n,mass_before=2*n,total_mass=3*n,dt=2.,time_cap=5*n*3.,beta=beta,completed=complete,exhausted=True)
                exp={'coverage':cv/n,'latency':-11*beta*2/3*2/(15*n),'mission_time':-11*(1-beta)*2/(15*n),'terminal':term if complete else 0.,'invalid':0.}
                U.require(all(math.isclose(d[k],v,rel_tol=1e-12,abs_tol=1e-12) for k,v in exp.items()),'Reward formula differs');checked+=1
    outcomes=[]
    for name,endcol in [('singleton',None),('success',2),('exactcap',11),('timeout',48)]:
        arr=np.zeros((50,50),np.uint8);arr[1,1]=1
        if endcol is not None:arr[1,endcol]=5
        c=rt.trainer.make_core(rt.cfg);obs,_=c.reset(arr,start=(1,1),heading=1,seed=42,map_name='preflight_'+name)
        previews=[]
        while not c._done:
            a=0 if c.complete_at_reset else 1
            pr=c.immediate_reward(a)
            obs,r,done,trunc,info=c.step(a)
            U.require(abs(pr-r)<1e-8,'Preview/actual reward differs');previews.append(r)
        c.assert_consistent();i=c.info(final=True)
        success=name!='timeout'
        U.require(bool(i['is_success'])==success and bool(i['c3nt_is_complete'])==success,'Completion depends incorrectly on positive terminal reward')
        U.require(abs(i['nrg_return_identity_error'])<1e-7,'Return identity mismatch')
        U.require(i['ablation_coverage_multiplier']==cv and i['ablation_success_reward']==term,'Wrong delivered reward metadata')
        if name=='timeout':U.require(i['c3nt_truncated'] and U.number(i[U.LW]) is None,'Timeout/Lw handling changed')
        outcomes.append(dict(probe=name,success=success,steps=c.steps,total_return=sum(previews)))
    return dict(case=case,scalar_checks=checked,probes=outcomes,optimizer_updates=0,coverage_multiplier=cv,success_terminal_reward=term)


def source_model_check(plan):
    rt=runtime(plan,6,train=True)
    from stable_baselines3.common.save_util import load_from_zip_file
    from sb3_contrib import MaskablePPO
    e=plan['existing_source'];cp=e['checkpoint_path']
    U.require(U.sha(cp)==e['checkpoint_sha256'],'Source checkpoint changed')
    _,params,_=load_from_zip_file(cp,device='cpu',load_data=False)
    U.require(params and 'policy' in params and 'policy.optimizer' in params,'Policy/Adam absent')
    expected=U.tensor_digest(params);model=MaskablePPO.load(cp,device='cpu')
    U.require(U.tensor_digest(model.get_parameters())==expected,'Source policy/Adam round trip differs')
    U.require(model.num_timesteps==e['actual_step'] and model._n_updates==e['epoch_counter'],'Source counters differ')
    U.require(model.policy.optimizer.state_dict()['state'],'Adam moments absent')
    sp,st=P.segment_spec(plan,6,1)
    # The original 5M uses a decaying schedule. Check that schedule first, then the
    # continuation schedule used after loading; parameters/moments stay unchanged.
    E.assert_ppo(model,plan['template_spec'],plan['template_settings'])
    model.learning_rate=5e-5;model._setup_lr_schedule()
    for g in model.policy.optimizer.param_groups:g['lr']=5e-5
    U.require(U.tensor_digest(model.get_parameters())==expected,'Original optimizer was not at LR floor')
    E.assert_ppo(model,sp,st);rt.features.audit_cnn3_model(model);rt.core.audit_model(model)
    orders=U.rebuild_orders(rt,dict(settings=plan['template_settings'],source_run=e['snapshot_run']))
    reward=audit_reward(rt,plan['case'])
    U.write(Path(plan['out'])/'audit/source_model_preflight.json',dict(case=plan['case'],source_step=e['actual_step'],checkpoint_sha256=e['checkpoint_sha256'],policy_Adam_exact=True,tensor_digest=expected,sampler_positions=[o['episode'] for o in orders],reward=reward,optimizer_updates=0,assigned_physical_GPU=plan['gpus'][0]))
    print(f'[SOURCE PASS] {plan["case"]}: OWN5M={e["actual_step"]:,}; policy+Adam+sampler verified; reward {reward["coverage_multiplier"]}/N + terminal{reward["success_terminal_reward"]}; no optimizer updates',flush=True)
