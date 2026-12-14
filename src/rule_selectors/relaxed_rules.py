"""Frozen, non-learning destination selectors under an unchanged native mask.

Visitation means first visitation of a positive-priority target. Empty transit
cells never receive a priority bonus, whether or not the aircraft traversed them.
These rules do not change the environment's stored weights, mask, or B budget.
"""
from __future__ import annotations

import numpy as np

MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))
POLICIES = ("priority_original", "priority_visited", "unvisited_first_heading")
PRIMARY_POLICY = "priority_visited"


def _allowed(core, mask):
    if not getattr(core, "_ready", False) or core._done or core.complete_at_reset:
        raise ValueError("A rule requires a reset, nonterminal native core")
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != (4,) or not mask.any():
        raise ValueError("Expected a nonempty native four-action mask")
    if not np.array_equal(mask, np.asarray(core.action_masks(), dtype=bool)):
        raise ValueError("The supplied mask must equal the current native mask")
    heading = core.heading
    if isinstance(heading, bool) or not isinstance(heading, (int, np.integer)) or int(heading) not in range(4):
        raise ValueError("Native heading must be U/R/D/L = 0/1/2/3")
    r, c = core.drone_pos
    allowed = [a for a in range(4) if mask[a]]
    if any(not core._in_bbox(r + MOVES[a][0], c + MOVES[a][1]) for a in allowed):
        raise ValueError("Rules do not support masks permitting invalid movement")
    return allowed


def choose(core, mask, policy, *, reference_priority_action=None):
    """Choose once; no RNG, state update, learning, or candidate-result selection.

    priority_original:
        Call the byte-original test8.priority_action function supplied by the
        runtime. Original destination weight -> keep heading -> U/R/D/L.
    priority_visited (primary):
        Use original weight only for an unvisited active destination, otherwise
        zero. Max effective weight -> keep heading -> U/R/D/L. Thus any direct
        unvisited target wins over a covered target or empty transit cell.
    unvisited_first_heading (secondary):
        Restrict to allowed unvisited active destinations if any exist; otherwise
        keep all allowed actions. Keep heading -> U/R/D/L within that set.

    Empty/visited transit choices do not reset B: the native engine alone owns
    the budget update. A positive B is not silently replaced by a Strict mask.
    """
    if policy not in POLICIES:
        raise ValueError("Unknown Relaxed fixed rule: " + str(policy))
    allowed = _allowed(core, mask)
    if policy == "priority_original":
        if reference_priority_action is None:
            raise ValueError("Original Priority-Greedy requires its frozen reference function")
        action = int(reference_priority_action(core, mask))
        if action not in allowed:
            raise RuntimeError("Reference Priority-Greedy returned a masked action")
        return action

    r, c = core.drone_pos
    new_target = {}
    effective_weight = {}
    for action in allowed:
        dr, dc = MOVES[action]
        destination = (r + dr, c + dc)
        new_target[action] = bool(core.active_mask[destination] and not core.covered_map[destination])
        effective_weight[action] = int(core.weight_map[destination]) if new_target[action] else 0

    if policy == "priority_visited":
        return max(allowed, key=lambda a: (effective_weight[a], int(a == core.heading), -a))
    unvisited = [a for a in allowed if new_target[a]]
    candidates = unvisited or allowed
    return max(candidates, key=lambda a: (int(a == core.heading), -a))
