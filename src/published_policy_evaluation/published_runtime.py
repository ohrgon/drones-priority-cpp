"""Published MyNatureCNN policy in the current native Strict simulator.
No torch/SB3/cloudpickle loading; policy tensors use the frozen restricted reader.
This module is shared by P0 and S0. Evaluation horizon is current H, not original4096.
"""
from __future__ import annotations
import hashlib,sys,time
from pathlib import Path
import numpy as np
from common import PACKAGE,require,sha
sys.path.insert(0,str(PACKAGE/'original13'))
import sb3_safe as S
from policy_math import Fast,state13
sys.path.insert(0,str(PACKAGE/'frozen_selectors'))
import run_mask_only as N
TO_MODEL=(0,3,1,2)

def load_policy(model_path):
    model_path=Path(model_path);require(model_path.is_file() and not model_path.is_symlink(),'Model is missing/symlink')
    data=S.read_data(model_path)
    expected={'gamma':.999,'n_steps':40960,'n_envs':1,'batch_size':2048,'n_epochs':5,'gae_lambda':.97,'target_kl':.05}
    for k,v in expected.items(): require(data.get(k)==v,'Original13 model setting mismatch: '+k)
    sd=S.load_state_dict(model_path)
    shapes={'features_extractor.cnn.0.weight':(32,3,8,8),'features_extractor.cnn.2.weight':(64,32,4,4),
            'features_extractor.cnn.4.weight':(64,64,3,3),'features_extractor.linear.0.weight':(512,256),
            'mlp_extractor.policy_net.0.weight':(64,512),'mlp_extractor.policy_net.2.weight':(64,64),
            'action_net.weight':(4,64),'action_net.bias':(4,)}
    for k,v in shapes.items(): require(k in sd and sd[k].shape==v,'Original13 tensor shape mismatch: '+k)
    require(all(np.isfinite(v).all() for v in sd.values()),'Nonfinite model tensor')
    model=Fast(sd);model.model_sha256=sha(model_path);model.model_path=str(model_path);return model

def selftest_policy(model_path):
    sd=S.load_state_dict(model_path);fast=load_policy(model_path);reference=S.Policy(sd)
    rng=np.random.default_rng(5);worst=0.
    stored=S.read_data(model_path).get('_last_obs')
    obs0=S.decode_array(stored)[0] if isinstance(stored,dict) and ':serialized:' in stored else np.zeros((3,50,50),np.float32)
    for i in range(40):
        obs=obs0 if i==0 else rng.random((3,50,50)).astype(np.float32)*(rng.random((3,50,50))>.5)
        worst=max(worst,float(np.max(np.abs(fast.logits(obs)-reference.logits_value(obs)[0]))))
    require(worst<1e-9,'Fast/reference policy mismatch')
    return {'observations':40,'maximum_logit_difference':worst,'model_sha256':fast.model_sha256}

def native_rollout(a,rec,policy,*,condition='P0',train_seed=None,model_sha256=''):
    require(condition in ('P0','S0'),'Only original13 observation/network conditions')
    core=N.ExperimentCore(N.ExperimentEnvConfig(**N.PHYSICS))
    start=(int(rec['start_r']),int(rec['start_c']))
    core.reset(a,start=start,heading=int(rec['start_heading']),seed=42,map_name=rec['map_id'])
    w32=a.astype(np.float32).copy();w32[w32==0]=-1
    max_w=np.clip(w32[w32>0].max() if np.any(w32>0) else 1.,1.,None)
    visited=np.zeros(a.shape,dtype=bool);visited[start]=True;repeats=0
    actions=[];choices=0;gap=np.inf;began=time.perf_counter()
    while not (core._done or core.complete_at_reset):
        mask,_=core.mask_details();allowed=np.flatnonzero(mask).tolist()
        require(allowed,'No permitted action in nonterminal state')
        if len(allowed)==1:action=int(allowed[0])
        else:
            logits=policy.logits(state13(w32,max_w,tuple(map(int,core.drone_pos)),visited,repeats))
            require(logits.shape==(4,) and np.isfinite(logits).all(),'Invalid logits')
            order=sorted(allowed,key=lambda x:(-logits[TO_MODEL[x]],TO_MODEL[x]));action=int(order[0])
            gap=min(gap,float(logits[TO_MODEL[order[0]]]-logits[TO_MODEL[order[1]]]));choices+=1
        require(bool(mask[action]),'Policy chose masked action');core.step(action);actions.append(action)
        pos=tuple(map(int,core.drone_pos))
        if visited[pos]:repeats+=1
        else:visited[pos]=True
        require(len(actions)<=int(rec['max_steps']),'Native action cap overrun')
    core.assert_consistent();info=core.info(final=True)
    require(int(info['invalid_action_count'])==0 and core.max_steps==int(rec['max_steps']),'Native invalid action/horizon')
    times=core.first_visit_time[core.active_mask];w=core.weight_map[core.active_mask].astype(float)
    seen=np.isfinite(times);success=bool(seen.all());elapsed=float(core.elapsed_time_sec)
    cap=core.max_steps*core.time_turn_sec;mass=float(w.sum());remaining=float(w[~seen].sum());vsum=float(np.dot(w[seen],times[seen]))
    L=(vsum+cap*remaining)/mass;T=elapsed if success else cap
    require(success==bool(info['is_success']),'Native success mismatch')
    require(success or len(actions)==core.max_steps,'Incomplete before H')
    require(abs(L-(float(info['censored_weighted_waiting_time_sec'])+(cap-elapsed)*remaining/mass))<2e-6,'Failure-inclusive latency identity')
    row={k:rec[k] for k in ('map_id','map_sha256','source','split','pattern','tier','initial_pair_id')}
    row.update({k:int(rec[k]) for k in ('start_r','start_c','start_heading','active_cells','max_steps')})
    row.update(policy=condition,method=condition,condition=condition,seed=0 if train_seed is None else int(train_seed),
        rule_run_seed=0,train_seed=train_seed,is_success=int(success),mask_family='strict',family='strict',effective_B=0,
        mask_mode='progress',stage='Raw',refinement_applied=False,policy_kind='published_policy' if condition=='P0' else 'original13_retrained',
        model_sha256=model_sha256 or policy.model_sha256,model_checkpoints_loaded=1,optimizer_updates=0,
        time_straight_sec=core.time_straight_sec,time_turn_sec=core.time_turn_sec,
        T_sec=elapsed if success else None,Lw_sec=L if success else None,J_sec=.5*(elapsed+L) if success else None,
        Tdagger_sec=T,Ltilde_sec=L,Jdagger_sec=.5*(T+L),Z_sec=cap,Ltilde_over_Z=L/cap,
        elapsed_prefix_sec=elapsed,covered_priority_ratio=1-remaining/mass,
        censored_weighted_waiting_time_sec=float(info['censored_weighted_waiting_time_sec']),weighted_visited_time_sum=vsum,
        unvisited_priority_mass=remaining,total_priority_mass=mass,steps=len(actions),turns=int(info['turn_count']),invalid_actions=0,
        first_visit_count=int(info['first_visit_count']),coverage_pct=float(info['coverage_pct']),choice_steps=choices,
        choice_fraction=choices/max(1,len(actions)),raw_native_termination_reason=info['termination_reason'],
        evaluation_stop_kind='complete' if success else 'external_action_cap',evaluation_seed=42,initial_seed=20260907,
        original13_repeat_count=repeats,minimum_allowed_logit_gap=float(gap) if np.isfinite(gap) else None,
        rollout_wall_sec_instrumented=time.perf_counter()-began,numpy_version=np.__version__,selection_portfolio_member=False)
    for k in ('revisit_steps','zero_transit_steps','oscillation_steps','nonprogress_steps','mask_k1_count','mask_k2_count','mask_k3_count','mask_k4_count'):row[k]=int(info[k])
    return row,dict(actions=np.asarray(actions,dtype=np.uint8),first_visit_time_sec=core.first_visit_time.copy())

def refine_rollout(array,raw,trace):
    refined,rtrace,audit,segments=N.refine_route(array,raw,trace,'strict')
    if raw.get('condition') in ('P0','S0'):
        refined['raw_original13_repeat_count']=raw.get('original13_repeat_count')
        refined['raw_minimum_allowed_logit_gap']=raw.get('minimum_allowed_logit_gap')
        refined['minimum_allowed_logit_gap']=None
        seen={(int(raw['start_r']),int(raw['start_c']))};pos=next(iter(seen));repeats=0
        moves=((-1,0),(0,1),(1,0),(0,-1))
        for action in rtrace['actions']:
            dr,dc=moves[int(action)];pos=(pos[0]+dr,pos[1]+dc)
            if pos in seen:repeats+=1
            else:seen.add(pos)
        refined['original13_repeat_count']=repeats
        refined['policy_logits_apply_to']='Raw only; Refined route is not a policy rollout'
    return refined,rtrace,audit,segments

def compare_reference(row,trace,reference,array):
    require(row['map_id']==reference['map_id'],'Reference identity mismatch')
    require(row['split']==reference['split'] and row['pattern']==reference['pattern'] and row['tier']==reference['tier'],'Reference cohort mismatch')
    checks=[]
    for k,rk,tol in [('is_success','kjrs13_ok',0),('active_cells','N',0),('max_steps','H',0),('T_sec','kjrs13_T',1e-6),
                     ('Lw_sec','kjrs13_L',1e-6),('steps','kjrs13_steps',0),('turns','kjrs13_turns',0),
                     ('revisit_steps','kjrs13_revisit',0),('choice_steps','kjrs13_choice_steps',0),('original13_repeat_count','kjrs13_repeats13',0)]:
        actual=row[k];expected=float(reference[rk]);delta=None if actual is None else float(actual)-expected
        checks.append(dict(map_id=row['map_id'],metric=k,actual=actual,expected=expected,difference=delta,tolerance=tol,matched=delta is not None and abs(delta)<=tol))
    actions=''.join(map(str,np.asarray(trace['actions'],dtype=int)))
    wh=hashlib.sha256(np.ascontiguousarray(array,dtype=np.uint8).tobytes()).hexdigest()
    for name,value,expected in [('actions_sha256',hashlib.sha256(actions.encode()).hexdigest(),hashlib.sha256(reference['actions'].encode()).hexdigest()),('weights_sha256',wh,reference['weights_sha256'])]:
        checks.append(dict(map_id=row['map_id'],metric=name,actual=value,expected=expected,matched=value==expected))
    return checks
