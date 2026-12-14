"""Exact Table 18 Stage 2 for new B0/B6 nonlearning selector routes.

Original common_refine, helper evaluator, solver and NumPy runtime files are
copied unchanged. Only the input/output schema adapter in this file is new.
No trained model, trainer, checkpoint, GPU, or historical output is opened.
"""
from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
ATOL = 2e-6
FAMILY_B = {'strict': 0, 'relaxed': 6}
NATIVE_NAMES = ('coverage_core', 'core_ch4', 'core_ch4_bounded_b6',
                'full_v2_utils', 'c3nt_cost_sweep_generated_core')
ORIGINAL_HASHES = {
    'ch5_common.py': '03c48ff80321ee4f1738de0884ba9f629a68df1d0a157ed58e3d541c1d4d07c8',
    'ch5_vendor/test8_original.py': '9df5d48ab150c77df8b05074374bcfbe9dee49def83648235b94d41cd9576ab6',
    'ch5_vendor/segment_graph_original.py': '17fae45921bf966613a7053dd8e8fcf0a8a6bc28f12359e46f1d0fdb2d6b601e',
}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_sources():
    evidence = json.loads((HERE/'REFINEMENT_SOURCES.json').read_text())['files']
    for name, item in evidence.items():
        require(_sha(HERE/name) == item['sha256'], 'Refinement source changed: '+name)
    for name, expected in ORIGINAL_HASHES.items():
        require(_sha(HERE/'refinement_original'/name) == expected,
                'Table 18 refinement source differs: '+name)
    return {name: item['sha256'] for name, item in evidence.items()}


@contextmanager
def _module_scope(names):
    """Original absolute imports remain isolated from the caller's runtime."""
    def selected(name):
        return any(name == root or name.startswith(root+'.') for root in names)
    old = {k: v for k, v in sys.modules.items() if selected(k)}
    for name in old:
        sys.modules.pop(name)
    path = list(sys.path)
    try:
        yield
    finally:
        sys.path[:] = path
        for name in list(sys.modules):
            if selected(name):
                sys.modules.pop(name)
        sys.modules.update(old)


@lru_cache(maxsize=1)
def original_refiner():
    verify_sources()
    with _module_scope(('ch5_common', 'ch5_vendor')):
        sys.path.insert(0, str(HERE/'refinement_original'))
        common = importlib.import_module('ch5_common')
        require(Path(common.__file__).resolve() == HERE/'refinement_original/ch5_common.py',
                'Wrong common refiner imported')
        return common


@lru_cache(maxsize=2)
def native_runtime(family):
    """Return the byte-original MAIN COST11 NumPy runtime for B0 or B6."""
    require(family in FAMILY_B, 'Only Strict B0 and Relaxed B6 are registered')
    sources = verify_sources()
    directory = HERE/'refinement_native'/family
    config = json.loads((directory/'configuration.json').read_text())
    require(config['family'] == family and config['effective_B'] == FAMILY_B[family],
            'Runtime family/B configuration mismatch')
    job = dict(snapshot=str(directory), native_version=config['native_version'],
               spec={'environment': config['environment']},
               sources={name+'.py': {'sha256': sources[
                   'refinement_native/'+family+'/'+name+'.py']} for name in NATIVE_NAMES})
    common = original_refiner()
    with _module_scope(NATIVE_NAMES):
        runtime = common.load_native(job)
    return runtime


def _number(row, key):
    value = row.get(key)
    require(value is not None and math.isfinite(float(value)), 'Missing/nonfinite '+key)
    return float(value)


def _truth(value):
    if value is True or str(value).lower() in ('1','1.0','true'):
        return True
    if value is False or str(value).lower() in ('0','0.0','false'):
        return False
    raise RuntimeError('Invalid is_success value')


def _native_input(priority_map, raw_row, raw_trace, family, runtime):
    """Map the new runner schema into the original replay's audited schema."""
    common = original_refiner()
    raw = dict(raw_row)
    require(raw.get('stage', 'Raw') == 'Raw', 'Expected an unrefined Raw route')
    require(raw.get('family', family) == family, 'Raw route family differs')
    expected_mask = 'progress' if family == 'strict' else 'relaxed'
    require(raw.get('mask_mode', expected_mask) == expected_mask, 'Raw route mask differs')
    actions = np.asarray(raw_trace['actions'])
    require(actions.ndim == 1 and actions.dtype != np.bool_, 'Invalid raw action vector')
    require(len(actions) == int(raw['steps']), 'Raw action count differs')
    priority = np.asarray(priority_map)
    if 'priority_map' in raw_trace:
        require(np.array_equal(priority, raw_trace['priority_map']), 'Raw trace map differs')
    require(runtime.utils.array_hash(priority) == raw['map_sha256'], 'Raw map hash differs')
    require('first_visit_time_sec' in raw_trace, 'Raw first-visit trace missing')
    success = _truth(raw['is_success'])
    elapsed = _number(raw, 'elapsed_prefix_sec')
    if success:
        common.near(_number(raw, 'T_sec'), elapsed, 'Raw elapsed/T')
        _number(raw, 'Lw_sec')
    else:
        require(raw.get('T_sec') is None and raw.get('Lw_sec') is None,
                'Incomplete complete-route T/Lw must remain undefined')
    adapted = dict(raw)
    adapted.update(method=str(raw.get('policy', raw.get('method', 'nonlearning_selector'))),
                   label=str(raw.get('policy', raw.get('label', 'nonlearning selector'))),
                   family=family, effective_B=FAMILY_B[family], beta=.5,
                   native_reward_beta=.5, nominal_m=0, checkpoint_step=0,
                   checkpoint_sha256=None, evaluation_seed=42, initial_seed=20260907,
                   mission_time_sec=elapsed,
                   priority_weighted_first_visit_latency_sec=raw.get('Lw_sec'),
                   turn_count=int(raw['turns']),
                   path_length_m=len(actions)*float(runtime.cfg.cell_size_m))
    # common_refine's first replay checks every primitive move, original mask,
    # budget, stop condition, stored first visits, and raw physical metrics.
    for key in ('steps','max_steps','active_cells','coverage_pct','revisit_steps',
                'zero_transit_steps','time_straight_sec','time_turn_sec'):
        _number(adapted, key)
    trace = dict(raw_trace)
    trace['priority_map'] = priority
    return adapted, trace


def _scores(priority_map, metrics, arrays):
    common = original_refiner()
    priority = np.asarray(priority_map)
    active = priority > 0
    weights = priority[active].astype(float)
    first = np.asarray(arrays['first_visit_time_sec'], dtype=float)[active]
    require(not np.isinf(first).any(), 'Unexpected infinite first-visit times')
    visited = np.isfinite(first)
    success = bool(visited.all())
    require(success == _truth(metrics['is_success']), 'Refined success/FVT differs')
    elapsed = float(metrics[common.T])
    cap = int(metrics['max_steps'])*float(metrics['time_turn_sec'])
    mass = float(weights.sum())
    visited_sum = float(np.dot(weights[visited], first[visited]))
    remaining = float(weights[~visited].sum())
    latency = (visited_sum+cap*remaining)/mass
    capped_time = elapsed if success else cap
    if success:
        common.near(latency, metrics[common.LW], 'Refined latency identity')
    common.near(latency, float(metrics['censored_weighted_waiting_time_sec'])+
                (cap-elapsed)*remaining/mass, 'Refined fixed-cap latency identity')
    return dict(is_success=int(success), T_sec=elapsed if success else None,
                Lw_sec=latency if success else None,
                J_sec=.5*(elapsed+latency) if success else None,
                Tdagger_sec=capped_time, Ltilde_sec=latency,
                Jdagger_sec=.5*(capped_time+latency), Z_sec=cap,
                Ltilde_over_Z=latency/cap, elapsed_prefix_sec=elapsed,
                covered_priority_ratio=1-remaining/mass,
                weighted_visited_time_sum=visited_sum,
                unvisited_priority_mass=remaining, total_priority_mass=mass)


def refine_route(priority_map, raw_row, raw_trace, family='strict'):
    """Return (refined_row, full_native_trace, audit, connector_rows).

    Successful routes are actually searched with the original B0/B6 constraints.
    Failed H-limited prefixes are replayed and retained exactly; refinement does
    not repair failures, truncate a tail, or force a complete route.
    """
    started = time.perf_counter()
    runtime = native_runtime(family)
    common = original_refiner()
    native_raw, trace = _native_input(priority_map, raw_row, raw_trace, family, runtime)
    metric, arrays, audit, segments = common.common_refine(runtime, native_raw, trace)
    result = dict(raw_row)
    # A caller may retain native fields in addition to the compact schema.
    # Any such field must describe the refined replay, never its Raw prefix.
    result.update({key: value for key, value in metric.items() if key in result})
    result['censored_weighted_waiting_time_sec'] = float(metric['censored_weighted_waiting_time_sec'])
    result.update(_scores(priority_map, metric, arrays))
    result.update(stage='Refined', family=family, effective_B=FAMILY_B[family],
                  refinement_attempted=True,
                  refinement_applied=bool(_truth(raw_row['is_success'])),
                  refinement_path_changed=audit['path_changed'],
                  refinement_status=audit['status'], refinement_solver=audit['solver'],
                  native_replay_verified=True, changed_segments=audit['changed_segments'],
                  steps=int(metric['steps']), turns=int(metric['turn_count']),
                  invalid_actions=int(metric['invalid_action_count']),
                  coverage_pct=float(metric['coverage_pct']),
                  raw_native_termination_reason=metric['termination_reason'],
                  evaluation_stop_kind='complete' if result['is_success'] else 'external_action_cap',
                  refinement_wall_sec_instrumented=time.perf_counter()-started,
                  raw_T_sec=raw_row.get('T_sec'), raw_Lw_sec=raw_row.get('Lw_sec'),
                  saved_T_sec=float(raw_row['elapsed_prefix_sec'])-result['elapsed_prefix_sec'],
                  saved_Lw_sec=(float(raw_row['Lw_sec'])-result['Lw_sec']) if result['is_success'] else None,
                  native_greedy_checks=0,
                  raw_native_greedy_checks=int(raw_row.get('native_greedy_checks',0)))
    for key in ('revisit_steps','zero_transit_steps','oscillation_steps','nonprogress_steps',
                'mask_k1_count','mask_k2_count','mask_k3_count','mask_k4_count'):
        result[key] = int(metric[key])
    choice = int(np.count_nonzero(np.asarray(arrays['pre_action_masks']).sum(axis=1)>1))
    result.update(choice_steps=choice, choice_fraction=choice/max(1,result['steps']))
    for key in ('Tdagger_sec','Ltilde_sec','Jdagger_sec'):
        require(float(result[key]) <= float(raw_row[key])+ATOL,
                'Refinement increased fixed-cap score '+key)
    if not result['is_success']:
        require(np.array_equal(arrays['actions'],raw_trace['actions']), 'Failed actions changed')
        require(np.allclose(arrays['first_visit_time_sec'],raw_trace['first_visit_time_sec'],
                            atol=ATOL,rtol=1e-9,equal_nan=True), 'Failed first visits changed')
        for key in ('Tdagger_sec','Ltilde_sec','Jdagger_sec','elapsed_prefix_sec'):
            common.near(result[key],raw_row[key],'Failed-prefix '+key)
    audit.update(refiner_sources=ORIGINAL_HASHES,
                 refiner_source_relation='byte-identical to Table18 common_refine/V/solver; MAIN differs only by B124 guards',
                 runtime_family=family, native_runtime_version=runtime.core.VERSION,
                 failed_prefix_optimization=False, fixed_cap_scores_verified=True)
    return result, arrays, audit, segments


def check_reference(refined_row, expected, label='historical_refined'):
    """Explicit gate against a matching original Raw/Refined reference pair."""
    common = original_refiner()
    checks = []
    for key in ('map_sha256','initial_pair_id'):
        require(refined_row[key] == expected[key], label+' identity differs: '+key)
    for key in ('T_sec','Lw_sec','is_success','steps','turns'):
        if key not in expected:
            continue
        common.near(refined_row[key],expected[key],label+' '+key)
        checks.append(dict(metric=key, actual=refined_row[key], expected=expected[key], matched=True))
    return checks
