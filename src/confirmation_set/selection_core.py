"""Frozen route selection helpers; consume scores, never generate a route.

Candidates: dictionaries with name, family, T, L, success. Input order is the
fixed tie order. T/L are failure-inclusive native scores in seconds.
"""
from __future__ import annotations
import math

TOLERANCE_SEC = 1e-6
BETAS = (0., .25, .5, .75, 1.)


def objective(candidate, beta):
    return (1.-beta)*candidate['T'] + beta*candidate['L']


def nondominated(candidates, tolerance=TOLERANCE_SEC):
    """Tolerance-aware weak Pareto dominance among feasible candidates only."""
    feasible = [c for c in candidates if c['success']]
    return [c for c in feasible if not any(
        other['T'] <= c['T']+tolerance and other['L'] <= c['L']+tolerance and
        (other['T'] < c['T']-tolerance or other['L'] < c['L']-tolerance)
        for other in feasible)]


def select(candidates, beta=.5, tolerance=TOLERANCE_SEC):
    """Return actual one-route choice and separate family-fraction diagnostics.

    No completed route -> abstain: selected is None. diagnostic_fallback retains
    a failure-inclusive score for reporting; it is not a deployable selection.
    Family-fraction shares match the preview definition and are never used to
    create a synthetic average route. Pareto filtering matters at beta=0 or1.
    """
    if not math.isfinite(beta) or not 0 <= beta <= 1:
        raise ValueError('beta must be in [0,1]')
    if not candidates:
        raise ValueError('Empty candidate set')
    for c in candidates:
        if not all(math.isfinite(c[k]) for k in ('T','L')):
            raise ValueError('Non-finite native score: '+c['name'])
    if len({c['name'] for c in candidates}) != len(candidates):
        raise ValueError('Duplicate candidate names')
    feasible = [c for c in candidates if c['success']]
    frontier = nondominated(feasible, tolerance)
    if not feasible:
        best = min(objective(c,beta) for c in candidates)
        fallback = next(c for c in candidates if objective(c,beta)<=best+tolerance)
        return dict(selected=None, diagnostic_fallback=fallback, deployable=False,
                    frontier=[], tied_names=[], tied_families=[], family_shares={})
    # Minimum over the nondominated routes: a dominated route at an endpoint
    # must not win solely because it appeared first in the fixed order.
    best = min(objective(c,beta) for c in frontier)
    tied = [c for c in frontier if objective(c,beta)<=best+tolerance]
    selected = tied[0]
    # Preview family fractions were based on all feasible scalar ties. Keep
    # that definition explicitly separate from the actual Pareto-filtered pick.
    all_best = min(objective(c,beta) for c in feasible)
    all_tied = [c for c in feasible if objective(c,beta)<=all_best+tolerance]
    families = sorted({c['family'] for c in all_tied})
    return dict(selected=selected, diagnostic_fallback=None, deployable=True,
                frontier=frontier, tied_names=[c['name'] for c in tied],
                tied_families=families,
                family_shares={f:1./len(families) for f in families})


def scored_choice(candidates, beta=.5):
    """Choice for numerical reporting, including a marked all-failed fallback."""
    result = select(candidates,beta)
    return result['selected'] or result['diagnostic_fallback'], result
