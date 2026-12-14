"""Adapter to byte-original Strict/Relaxed runtimes and Stage 2 refiner."""
from __future__ import annotations
import time,sys
import numpy as np
from common import PACKAGE,require
sys.path.insert(0,str(PACKAGE/'frozen_selectors'))
import run_mask_only as N
from ratio_rule import choose_ratio

def native_rollout(a,rec,family):
    require(family in ('strict','relaxed'),'Unexpected family')
    core=(N.ExperimentCore(N.ExperimentEnvConfig(**N.PHYSICS)) if family=='strict' else N.relaxed_runtime().make_core())
    core.reset(a,start=(int(rec['start_r']),int(rec['start_c'])),heading=int(rec['start_heading']),seed=42,map_name=rec['map_id'])
    actions=[];choices=0;began=time.perf_counter()
    while not (core._done or core.complete_at_reset):
        mask,phase=core.mask_details();choices+=int(np.count_nonzero(mask)>1)
        action=choose_ratio(core,mask)
        require(action in range(4) and bool(mask[action]),'Ratio chose an invalid native action')
        if family=='relaxed':N.audited_step(core,action)
        else:core.step(action)
        actions.append(action)
        require(len(actions)<=int(rec['max_steps']),'Native action cap overrun')
    core.assert_consistent();info=core.info(final=True)
    require(int(info['invalid_action_count'])==0,'Invalid native action')
    require(core.max_steps==int(rec['max_steps']),'Native horizon mismatch')
    times=core.first_visit_time[core.active_mask];w=core.weight_map[core.active_mask].astype(float)
    visited=np.isfinite(times);success=bool(visited.all());elapsed=float(core.elapsed_time_sec)
    cap=core.max_steps*core.time_turn_sec;mass=float(w.sum());remaining=float(w[~visited].sum())
    visited_sum=float(np.dot(w[visited],times[visited]));latency=(visited_sum+cap*remaining)/mass
    total_time=elapsed if success else cap
    require(success==bool(info['is_success']),'Native success mismatch')
    require(success or len(actions)==core.max_steps,'Incomplete before H')
    if success:require(abs(latency-float(info['priority_weighted_first_visit_latency_sec']))<2e-6,'Latency identity')
    require(abs(latency-(float(info['censored_weighted_waiting_time_sec'])+(cap-elapsed)*remaining/mass))<2e-6,'Failure-inclusive identity')
    row={k:rec[k] for k in ('map_id','map_sha256','source','split','pattern','tier','initial_pair_id')}
    row.update({k:int(rec[k]) for k in ('start_r','start_c','start_heading','active_cells','max_steps')})
    row.update(policy='ratio',method='ratio-'+family.capitalize(),rule_run_seed=0,train_seed=None,
        is_success=int(success),mask_family=family,family=family,effective_B=0 if family=='strict' else 6,
        mask_mode='progress' if family=='strict' else 'relaxed',stage='Raw',refinement_applied=False,
        optimizer_updates=0,model_checkpoints_loaded=0,policy_kind='deterministic_rule',
        time_straight_sec=core.time_straight_sec,time_turn_sec=core.time_turn_sec,
        T_sec=elapsed if success else None,Lw_sec=latency if success else None,J_sec=.5*(elapsed+latency) if success else None,
        Tdagger_sec=total_time,Ltilde_sec=latency,Jdagger_sec=.5*(total_time+latency),Z_sec=cap,Ltilde_over_Z=latency/cap,
        elapsed_prefix_sec=elapsed,covered_priority_ratio=1-remaining/mass,
        censored_weighted_waiting_time_sec=float(info['censored_weighted_waiting_time_sec']),weighted_visited_time_sum=visited_sum,
        unvisited_priority_mass=remaining,total_priority_mass=mass,steps=len(actions),turns=int(info['turn_count']),invalid_actions=0,
        first_visit_count=int(info['first_visit_count']),coverage_pct=float(info['coverage_pct']),choice_steps=choices,
        choice_fraction=choices/max(1,len(actions)),raw_native_termination_reason=info['termination_reason'],
        evaluation_stop_kind='complete' if success else 'external_action_cap',evaluation_seed=42,initial_seed=20260907,
        rollout_wall_sec_instrumented=time.perf_counter()-began,numpy_version=np.__version__,selection_portfolio_member=False)
    for key in ('revisit_steps','zero_transit_steps','oscillation_steps','nonprogress_steps','mask_k1_count','mask_k2_count','mask_k3_count','mask_k4_count'):
        row[key]=int(info[key])
    trace=dict(actions=np.asarray(actions,dtype=np.uint8),first_visit_time_sec=core.first_visit_time.copy())
    return row,trace

def compare_independent(row,reference):
    require(row['family']=='strict' and row['stage']=='Raw','Independent gate applies only to Strict Raw')
    require(row['map_id']==reference['map_id'],'Reference map ID differs')
    require(row['pattern']==reference['pattern'] and row['tier']==reference['tier'],'Reference stratum differs')
    checks=[]
    fields=[('is_success','ratio_ok',0),('active_cells','N',0),('max_steps','H',0),
            ('T_sec','ratio_T_sec',2e-6),('Lw_sec','ratio_Lw_sec',2e-6),('steps','ratio_steps',0),
            ('turns','ratio_turns',0),('revisit_steps','ratio_revisit',0),('choice_steps','ratio_choice_steps',0)]
    for key,refkey,tol in fields:
        actual=row[key];expected=float(reference[refkey]);delta=None if actual is None else float(actual)-expected
        checks.append(dict(map_id=row['map_id'],metric=key,actual=actual,expected=expected,tolerance=tol,
                           difference=delta,matched=delta is not None and abs(delta)<=tol))
    return checks
