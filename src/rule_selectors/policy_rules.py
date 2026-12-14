"""Frozen non-learning tie selectors inside the native Strict progress mask.

The policy RNG must be recreated for every (map, policy, replicate seed).
Only ``random`` at multiaction states and ``straight_rand`` at multiaction
states without an allowed current heading consume it. These are rollout
seeds, not PPO training seeds. The deterministic families use seed 0 as a
metadata placeholder and consume no random numbers.
"""
from __future__ import annotations

import numpy as np

MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))

DETERMINISTIC_POLICIES = (
    "straight", "straight_rev", "straight_right", "straight_left",
    "first", "priority",
)
STOCHASTIC_SEEDS = {"random": (1, 2, 3), "straight_rand": (11, 12, 13)}
PLAN = (
    ("straight", (0,)),
    ("straight_rev", (0,)),
    ("straight_right", (0,)),
    ("straight_left", (0,)),
    ("first", (0,)),
    ("priority", (0,)),
    ("random", (1, 2, 3)),
    ("straight_rand", (11, 12, 13)),
)
POLICY_NAMES = frozenset(policy for policy, _ in PLAN)


def choose(core, mask, phase, heading, policy, rng):
    """Return one allowed U/R/D/L action without changing the native core.

    ``priority`` is a visited-aware direct-step rule, not the original
    manuscript Priority-Greedy: during progress it uses keep-heading, rather
    than ranking already visited neighboring cells by their original weights.
    ``straight`` matches native immediate-reward greedy under this Strict
    mask and fixed positive turn/straight cost model (verified separately).
    """
    if policy not in POLICY_NAMES:
        raise ValueError("Unknown mask-only policy: " + str(policy))
    if not isinstance(heading, (int, np.integer)) or isinstance(heading, bool) or int(heading) not in range(4):
        raise ValueError("Heading must be an action ID 0..3")
    heading = int(heading)
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != (4,):
        raise ValueError("Expected the native four-action mask")
    if phase not in ("direct", "progress"):
        raise ValueError("A selector requires a nonterminal Strict mask phase")
    allowed = [a for a in range(4) if mask[a]]
    if not allowed:
        raise ValueError("Native Strict mask has no allowed action")
    if len(allowed) == 1:
        return allowed[0]
    if policy == "random":
        return int(rng.choice(allowed))
    if policy == "first":
        return allowed[0]
    if policy == "priority" and phase == "direct":
        r, c = core.drone_pos
        return max(allowed, key=lambda a: (
            int(core.weight_map[r + MOVES[a][0], c + MOVES[a][1]]),
            a == heading,
            -a,
        ))
    if heading in allowed:
        return heading
    if policy in ("straight", "priority"):
        return allowed[0]
    if policy == "straight_rev":
        return allowed[-1]
    if policy == "straight_rand":
        return int(rng.choice(allowed))
    if policy == "straight_right":
        order = ((heading + 1) % 4, (heading - 1) % 4, (heading + 2) % 4)
    else:  # straight_left; policy is validated above
        order = ((heading - 1) % 4, (heading + 1) % 4, (heading + 2) % 4)
    return next(a for a in order if a in allowed)


def repeat_id(policy, seed):
    """Unambiguous persisted ID without conflating rollout and training seeds."""
    if policy not in POLICY_NAMES:
        raise ValueError("Unknown mask-only policy: " + str(policy))
    return policy if policy in DETERMINISTIC_POLICIES else f"{policy}_rng{int(seed)}"


def make_rng(seed):
    return np.random.default_rng(int(seed))
