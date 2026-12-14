"""Functions copied verbatim from the authenticated seed42 own5M-to40M evaluator.
Native simulator/actions are unchanged; queue and artifact wrappers are separate.
"""
from __future__ import annotations
import math
from types import SimpleNamespace
from vendor import native_support as U

def normalized_budget(core, obs):
    import numpy as np
    B = int(core.config.detour_budget_max) if core.config.mask_mode == 'relaxed' else 0
    expected = float(core.detour_budget) / B if B else 0.
    value = float(np.asarray(obs['detour_budget']).reshape(-1)[0])
    U.require(abs(value - expected) < 1e-6, f'Budget observation is not remaining/B: {value} vs {expected}')
    U.require(set(obs) == {'map', 'heading', 'detour_budget'}, 'Unexpected clock or other observation')
    U.require(np.asarray(obs['map']).shape == (6, 50, 50), 'Wrong spatial observation schema')

def audit_step(core, obs, action):
    """Use the native transition, checking B semantics without modifying it."""
    import numpy as np
    normalized_budget(core, obs)
    mask = np.asarray(core.action_masks(), dtype=bool)
    strict, _ = core.strict_mask_details_no_cache()
    before = int(core.detour_budget)
    U.require(mask.shape == (4,) and mask.any() and mask[action], 'Action violates native mask')
    if core.config.mask_mode == 'relaxed':
        expected_mask = core.feasible_mask() if before > 0 else strict
        U.require(np.array_equal(mask, expected_mask), 'Budget-open/exhausted action mask mismatch')
    next_obs, reward, terminated, truncated, info = core.step(action)
    if core.config.mask_mode == 'relaxed':
        expected = (int(core.config.detour_budget_max) if bool(info.get('is_new_active_cell', 0))
                    else max(0, before - 1) if not strict[action] else before)
        U.require(int(core.detour_budget) == expected, 'Budget decrement/reset rule mismatch')
    normalized_budget(core, next_obs)
    U.require(info.get('nrg_reward_replaced') and math.isfinite(float(reward)), 'Native COST11 reward missing')
    U.require(not (terminated and truncated), 'Invalid termination flags')
    return next_obs, reward, terminated, truncated, info

E = SimpleNamespace(audit_step=audit_step)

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

def validate_row(row, version, B):
    U.require(row.get('nrg_version') == version, 'Wrong evaluated native core')
    U.require(U.near(row.get('c3nt_cost_multiplier'), 11) and
              U.near(row.get('c3nt_normalization_step_factor'), 5), 'Wrong COST11 normalization')
    U.require(int(row['max_steps']) == math.ceil(5 * int(row['active_cells'])), 'Wrong execution horizon')
    U.require(int(row['invalid_action_count']) == 0, 'Invalid movement in evaluated path')
    error = U.number(row.get('nrg_return_identity_error'))
    U.require(error is not None and abs(error) < 1e-6, 'Native reward identity failed')
    t, lw = U.number(row.get(U.T)), U.number(row.get(U.LW))
    U.require(t is not None and t >= 0, 'Invalid mission duration')
    if U.truth(row['is_success']):
        U.require(U.near(row['coverage_pct'], 100) and lw is not None and 0 <= lw <= t + 1e-7,
                  'Completed-path metric mismatch')
    else:
        U.require(row.get('termination_reason') == 'external_step_cap' and
                  row.get('c3nt_stop_kind') == 'safety_cap' and U.truth(row['c3nt_truncated']) and
                  int(row['steps']) == int(row['max_steps']) and lw is None,
                  'Failed path must retain undefined Lw and native timeout flags')
    counts = [int(row[f'allowed_actions_k{k}_count']) for k in range(1, 5)]
    decisions = int(row['decision_steps'])
    U.require(sum(counts) == decisions and sum((k+1)*v for k, v in enumerate(counts)) == int(row['allowed_actions_sum']),
              'Action-count accounting failed')
    U.require(int(row['effective_B']) == B, 'Evaluation used incorrect B')

def evaluate_one(rt, B, model, rec, array, ic):
    import numpy as np
    import torch
    core = rt.trainer.make_core(rt.cfg)
    obs, _ = core.reset(array, start=tuple(ic['start']), heading=ic['heading'],
                        seed=42, map_name=rec.map_id)
    ent, norm, counts = [], [], [0, 0, 0, 0]
    strict_steps = steps = budget_open = 0
    if core.complete_at_reset:
        core.step(0)
    else:
        while not core._done:
            mask = np.asarray(core.action_masks(), dtype=bool)
            U.require(mask.shape == (4,) and mask.any(), 'Empty action mask')
            strict, _ = core.strict_mask_details_no_cache()
            with torch.no_grad():
                ob, _ = model.policy.obs_to_tensor(obs)
                distribution = model.policy.get_distribution(ob, action_masks=mask.reshape(1, -1))
                probabilities = distribution.distribution.probs[0].detach().cpu().numpy().astype(float)
            U.require(np.isfinite(probabilities).all() and abs(probabilities.sum()-1) < 1e-5 and
                      np.all(probabilities[~mask] < 1e-6), 'Invalid masked probabilities')
            action = int(np.argmax(probabilities))
            K = int(mask.sum()); counts[K-1] += 1
            positive = probabilities[probabilities > 0]
            entropy = -float(np.sum(positive * np.log(positive)))
            ent.append(entropy)
            if K > 1:
                norm.append(entropy / math.log(K))
            strict_steps += int(strict[action])
            budget_open += int(core.detour_budget > 0)
            obs, _, terminated, truncated, _ = E.audit_step(core, obs, action)
            steps += 1
            U.require(steps <= int(core.max_steps)+1, 'Safety cap failed')
    core.assert_consistent()
    row = core.info(final=True)
    row.update(map_id=rec.map_id, map_sha256=rec.sha256, source=rec.source, split=rec.split,
               pattern=rec.pattern, tier=rec.tier, beta=.5, effective_B=B, deterministic=True,
               initial_pair_id=ic['pair_id'], start_r=ic['start'][0], start_c=ic['start'][1],
               start_heading=ic['heading'], decision_steps=steps,
               masked_entropy_mean=U.mean(ent), multiaction_normalized_entropy_mean=U.mean(norm),
               allowed_actions_sum=sum((k+1)*v for k,v in enumerate(counts)),
               allowed_actions_mean=sum((k+1)*v for k,v in enumerate(counts))/steps if steps else None,
               chosen_strict_ratio=strict_steps/steps if steps else None,
               budget_open_ratio=budget_open/steps if steps else None,
               raw_only=True, connection_refinement=False)
    for k, v in enumerate(counts, 1):
        row[f'allowed_actions_k{k}_count'] = v
    row = U.safe(row)
    validate_row(row, rt.core.VERSION, B)
    return row
