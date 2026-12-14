"""Per-map results of the evaluation sets, read into one common record type.

A record holds the completion flag, the completion time T and the priority-weighted first-visit
latency L_w of one route. For a route that did not complete, ``T`` and ``L`` are the
failure-inclusive values of Section 4.7 (the completion time and the first-visit times of the
unvisited cells set to Z), and ``raw_T``/``raw_L`` hold the times of the executed prefix.
"""
from .common import read_csv

SEEDS = (8, 42, 77)
BUDGETS = (0, 1, 2, 4, 6)
TIERS = ('tier_1', 'tier_2', 'tier_3', 'tier_4', 'tier_5')
SPATIAL_FAMILIES = (
    ('Clustered/patch', ('single_cluster', 'multi_cluster', 'island_chain', 'perlin_patch', 'perlin_ridge')),
    ('Corridor/separated', ('barrier_split', 'branching_corridor', 'linear_corridor', 'serpentine_corridor')),
    ('Gradient', ('band_gradient', 'directional_gradient', 'radial_decay')),
    ('Ring/boundary', ('crescent_open_ring', 'ring_loop', 'edge_frame')),
    ('Uniform/alternating', ('checkerboard_sparse', 'uniform_lattice', 'uniform_random')),
)
FAMILY_OF_PATTERN = {p: name for name, patterns in SPATIAL_FAMILIES for p in patterns}

def _number(text):
    return float(text) if text not in (None, '') else float('nan')


def failure_inclusive(row):
    """T and L_w of a route that did not complete: the completion time is Z = H t_r and every
    unvisited cell is given the first-visit time Z. Files that do not store these two values store
    the latency with the unvisited cells counted at the end of the executed prefix, from which the
    value is rebuilt with the unvisited priority mass."""
    if row.get('fixed_cap_completion_score_sec'):
        return float(row['fixed_cap_completion_score_sec']), float(row['fixed_cap_weighted_first_visit_latency_sec'])
    z = float(row['max_steps']) * float(row['time_turn_sec'])
    censored = float(row['censored_weighted_waiting_time_sec'])
    unvisited = float(row['remaining_priority_mass']) / float(row['total_priority_mass'])
    return z, censored + unvisited * (z - float(row['mission_time_sec']))


class Record(object):
    __slots__ = ('ok', 'T', 'L', 'raw_T', 'raw_L', 'source', 'pattern', 'tier', 'coverage', 'extra')

    def __init__(self, row, extra=()):
        self.ok = row['is_success'] in ('1', '1.0', 'True', 'true')
        self.raw_T = _number(row.get('mission_time_sec'))
        self.raw_L = _number(row.get('priority_weighted_first_visit_latency_sec'))
        if self.ok:
            self.T, self.L = self.raw_T, self.raw_L
        else:
            self.T, self.L = failure_inclusive(row)
        self.source, self.pattern, self.tier = row['source'], row.get('pattern', ''), row.get('tier', '')
        self.coverage = _number(row.get('coverage_pct'))
        self.extra = {k: row[k] for k in extra}

    def J(self, lam=0.5):
        return (1.0 - lam) * self.T + lam * self.L


def _stage(text):
    return 'raw' if text.lower().startswith('raw') else 'refined'


_CACHE = {}


def _load(rel, extra=()):
    """{(method, stage, split): {map_id: Record}} of one per-map file."""
    key = (rel, tuple(extra))
    if key not in _CACHE:
        out = {}
        rows = read_csv(rel)
        for r in rows:
            k = (r.get('method', ''), _stage(r.get('stage', 'refined')), r.get('split', 'test'))
            out.setdefault(k, {})[r['map_id']] = Record(r, extra)
        _CACHE[key] = out
    return _CACHE[key]


def ppo_test(budget, seed, stage='refined', extra=()):
    """Test-set runs (720 Synthetic and 500 OSM maps) of the policy trained with detour budget
    ``budget`` (0 is Strict) and training seed ``seed``."""
    if seed == 42:
        if budget == 6:
            return _load('results/refinement_b6_common/report/all_B6_raw_refined_per_map.csv', extra)[('B6', stage, 'test')]
        return _load('src/refinement_relaxed_b6_40m/reference/previous_B0124_classical_Raw_Refined.csv.gz',
                     extra)[('B%d' % budget, stage, 'test')]
    if budget in (0, 6):
        folder = 'results/main_seeds_8_77/%s_seed%d/evaluation/test' % ('strict' if budget == 0 else 'relaxed', seed)
    else:
        folder = 'results/budget_b1_b2_b4_seeds_8_77/B%d_seed%d/evaluation/test' % (budget, seed)
    table = _load('%s/%s_per_map.csv' % (folder, stage), extra)
    runs = {}
    for (method, st, split), maps in table.items():
        runs.update(maps)
    return runs


def classical_test(method, stage='refined', extra=()):
    """Test-set runs of BCD, WLG or one zigzag configuration."""
    return _load('results/zigzag_sweeps/sweep-test/per_map.csv.gz', extra)[(method, stage, 'test')]


def maps_of(runs, source):
    return sorted(m for m, r in runs.items() if r.source == source)
