"""Nonblocking numerical diagnostics against historical classical refinement."""
from __future__ import annotations

import math


ABS_TOL = 2e-6
REL_TOL = 1e-9


def _finite_number(value, name):
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError('Non-numeric refined reference field: '+name) from exc
    if not math.isfinite(number):
        raise ValueError('Non-finite refined reference field: '+name)
    return number


def _success(value):
    if isinstance(value, str):
        if value.lower() in ('true', '1'):
            return True
        if value.lower() in ('false', '0'):
            return False
    elif value == 1:
        return True
    elif value == 0:
        return False
    raise ValueError('Invalid native is_success value.')


def refined_reference_fields(row, old):
    """Return audit columns without rejecting a valid numerical difference.

    This function is for actual BCD/WLG Refined rows, not selector copies.
    Identity/key mismatches still fail: a comparison of another map, initial
    condition, method or stage is invalid. For a new incomplete run, deltas
    are explicitly failure-inclusive scores, not actual completion times.
    """
    required = ('method', 'stage', 'map_id', 'map_sha256', 'initial_pair_id')
    for key in required:
        if key not in row or key not in old or row[key] != old[key]:
            raise ValueError('Refined reference identity/key mismatch: '+key)
    if row['method'] not in ('BCD', 'WLG') or row['stage'] != 'refined':
        raise ValueError('Refined reference comparison requires BCD/WLG refined rows.')
    if 'source' in row and 'source' in old and row['source'] != old['source']:
        raise ValueError('Refined reference identity/key mismatch: source')
    old_success = _finite_number(old['success_pp'], 'success_pp')
    if old_success != 100.:
        raise ValueError('Historical BCD/WLG refined reference must be complete.')
    new_t = _finite_number(row['fixed_cap_completion_score_sec'], 'fixed_cap_completion_score_sec')
    new_l = _finite_number(row['fixed_cap_weighted_first_visit_latency_sec'], 'fixed_cap_weighted_first_visit_latency_sec')
    old_t = _finite_number(old['T_dagger_sec'], 'T_dagger_sec')
    old_l = _finite_number(old['L_tilde_sec'], 'L_tilde_sec')
    complete = _success(row['is_success'])
    t_match = math.isclose(new_t, old_t, abs_tol=ABS_TOL, rel_tol=REL_TOL)
    l_match = math.isclose(new_l, old_l, abs_tol=ABS_TOL, rel_tol=REL_TOL)
    match = complete and t_match and l_match
    status = ('complete_match' if match else 'complete_difference') if complete else 'new_incomplete'
    return {
        'reference_refined_method': old['method'],
        'reference_refined_success_pp': old_success,
        'reference_refined_T_sec': old_t,
        'reference_refined_Lw_sec': old_l,
        'delta_T_vs_reference_sec': new_t-old_t,
        'delta_Lw_vs_reference_sec': new_l-old_l,
        'reference_refined_T_score_match': t_match,
        'reference_refined_Lw_score_match': l_match,
        'reference_refined_values_match': match,
        'reference_refined_comparison_status': status,
        'reference_refined_delta_scope': 'complete_T_Lw' if complete else 'failure_inclusive_Tdagger_Ltilde',
        'reference_refined_abs_tol_sec': ABS_TOL,
        'reference_refined_rel_tol': REL_TOL,
        'reference_refined_numeric_difference_is_blocking': False,
    }
