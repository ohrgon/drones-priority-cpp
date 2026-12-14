"""Frozen addendum 2 ratio selector. Canonical actions U/R/D/L = 0/1/2/3.

This is an action selector inside an unchanged native mask, not an unmasked
WLG path or a member of the frozen C21 portfolio. Priorities are original
positive map grades (1..5), not COST11 reward coefficients.
"""
from __future__ import annotations
import numpy as np

MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))
TIE_TOL = 1e-9

def minimum_access_time(heading, dr, dc, ts, tr):
    """Unconstrained arrival heading, obstacle-free rectangle, tr >= ts.

    A 180-degree reversal is one direction-changing *move* in the original
    simulator. Axis-aligned shortest routes stay within the rectangle joining
    their endpoints, so this formula is valid at the bounding-box boundary.
    """
    if not (0 < ts <= tr and np.isfinite(ts) and np.isfinite(tr)):
        raise ValueError('Original positive move costs with tr >= ts required.')
    if int(heading) not in range(4): raise ValueError('Invalid heading')
    dr, dc = np.asarray(dr), np.asarray(dc)
    n = np.abs(dr) + np.abs(dc)
    ar, ac = MOVES[int(heading)]
    along = dr * ar + dc * ac
    side = dr * ac - dc * ar
    changes = np.where(side == 0, np.where(along > 0, 0, 1),
                       np.where(along >= 0, 1, 2))
    changes = np.where(n == 0, 0, changes)
    return ts * n + (tr - ts) * changes

def choose_ratio(core, mask):
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != (4,) or not mask.any(): raise ValueError('Empty/invalid native mask')
    allowed = np.flatnonzero(mask)
    if len(allowed) == 1: return int(allowed[0])
    ur, uc = np.nonzero(core.uncovered_mask())
    if len(ur) == 0: raise ValueError('Do not select an action after completion')
    priorities = core.weight_map[ur, uc].astype(np.float64)
    if not np.all(priorities > 0): raise ValueError('Unvisited mandatory set contains zero priority')
    r, c = core.drone_pos
    heading = int(core.heading)
    ts, tr = float(core.time_straight_sec), float(core.time_turn_sec)
    scores = {}
    for action in allowed:
        a = int(action)
        nr, nc = r + MOVES[a][0], c + MOVES[a][1]
        dt = ts if a == heading else tr
        scores[a] = float(np.min((dt + minimum_access_time(a, ur-nr, uc-nc, ts, tr))/priorities))
    best = min(scores.values())
    # Compare all candidates with the global minimum, avoiding a chained
    # non-transitive floating point tie test.
    ties = [a for a in scores if scores[a] - best <= TIE_TOL]
    return min(ties, key=lambda a: (0 if a == heading else 1, a))
