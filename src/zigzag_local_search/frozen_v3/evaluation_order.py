"""Outcome-independent, frozen priority order for the existing Test1220."""
from __future__ import annotations

from collections import Counter


UNIFORM_PATTERNS = frozenset((
    'checkerboard_sparse', 'uniform_lattice', 'uniform_random',
))
GROUP_ORDER = ('uniform_tier5', 'uniform_tier4', 'other_tier5', 'remaining')
EXPECTED_GROUP_COUNTS = {
    'uniform_tier5': 24,
    'uniform_tier4': 24,
    'other_tier5': 120,
    'remaining': 1052,
}


def test_order_group(rec):
    """Use only declared domain, pattern and tier; never observed scores."""
    synthetic = rec.get('source') == 'synthetic'
    uniform = rec.get('pattern') in UNIFORM_PATTERNS
    if synthetic and uniform and rec.get('tier') == 'tier_5':
        return 'uniform_tier5'
    if synthetic and uniform and rec.get('tier') == 'tier_4':
        return 'uniform_tier4'
    if synthetic and rec.get('tier') == 'tier_5':
        return 'other_tier5'
    return 'remaining'


def prioritize_test(records, verify_full_set=True):
    """Return the same rows in fixed groups, then ascending map_id.

    Full-set checks prevent the scheduling change from silently selecting or
    dropping maps. Existing map/hash/initial-condition checks remain the
    runner's responsibility. ``verify_full_set=False`` supports small tests,
    while duplicate IDs and explicitly non-Test rows are still rejected.
    """
    records = list(records)
    ids = [r['map_id'] for r in records]
    if any(not isinstance(mid, str) or not mid for mid in ids):
        raise ValueError('Test order requires nonempty string map IDs.')
    if len(set(ids)) != len(ids):
        raise ValueError('Test order has duplicate map IDs.')
    if any(r.get('split', 'test') != 'test' for r in records):
        raise ValueError('Test order received a non-Test row.')
    if verify_full_set:
        if len(records) != 1220:
            raise ValueError('Test order requires all 1220 maps.')
        if Counter(r.get('source') for r in records) != {'synthetic': 720, 'osm': 500}:
            raise ValueError('Test order domains must be Synthetic720 and OSM500.')
        if Counter(test_order_group(r) for r in records) != EXPECTED_GROUP_COUNTS:
            raise ValueError('Test order group counts must be 24/24/120/1052.')
    rank = {name: index for index, name in enumerate(GROUP_ORDER)}
    return sorted(records, key=lambda r: (rank[test_order_group(r)], r['map_id']))
