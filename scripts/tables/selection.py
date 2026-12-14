"""Selection experiment on the Synthetic Confirmation set.

Tables 4 and 5 of the article and Tables S22, S36, S43 (Confirmation entries), S47 and S51 of the
Supplementary Materials, and the post hoc summaries of Tables S52-S54 (candidate pools between those
of Conditions A and B, the mission score with the planning time added, and the mean T and L_w of
the selected routes at five values of lambda).

Inputs
    results/selection_experiment/inputs/normalized_inputs.csv.gz
        Refined T, L_w and completion of the 33 candidate configurations and of the keep-heading
        rule on the 900 Confirmation maps (split ``replication``) and the 180 Validation maps.
    results/confirmation_set/all_candidates_raw_refined.csv.gz
        the same runs with the rule-based planners under the Strict mask (Table 5).
    results/selection_planning_time/candidate_map_medians.csv
        planning time of every candidate on one map of each pattern-tier combination.
    results/ratio_rule_controls/refined_per_run.csv.gz
        the ratio rule under the Strict mask and under the Relaxed mask (B = 6) (Table S51).
"""
from .common import (Report, SEEDS, interval, mean, num, paired_bootstrap, percentile, read_csv)

TOLERANCE = 1e-6
LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0)
ZIGZAG = ['Sweep-%s-%s-%s' % (v, c, a) for v in ('full', 'trimmed')
          for c in ('NW', 'NE', 'SW', 'SE') for a in ('rows', 'columns')]
NON_LEARNING = ['BCD', 'WLG'] + ZIGZAG
BUDGETS = (1, 2, 4, 6)
FAMILY_ORDER = ('BCD', 'WLG', 'Zigzag', 'Strict', 'Relaxed')
PATTERN_FAMILIES = (
    ('Clustered/patch', ('single_cluster', 'multi_cluster', 'island_chain', 'perlin_patch', 'perlin_ridge')),
    ('Corridor/separated', ('barrier_split', 'branching_corridor', 'linear_corridor', 'serpentine_corridor')),
    ('Gradient', ('band_gradient', 'directional_gradient', 'radial_decay')),
    ('Ring/boundary', ('crescent_open_ring', 'ring_loop', 'edge_frame')),
    ('Uniform/alternating', ('checkerboard_sparse', 'uniform_lattice', 'uniform_random')),
)
TIERS = ('tier_1', 'tier_2', 'tier_3', 'tier_4', 'tier_5')


def learned(seed):
    """The five policies of one training seed, in the fixed configuration order."""
    return ['Strict_seed%d' % seed] + ['Relaxed_B%d_seed%d' % (b, seed) for b in BUDGETS]


def family_of(name):
    if name.startswith('Sweep-'):
        return 'Zigzag'
    if name.startswith('Strict'):
        return 'Strict'
    if name.startswith('Relaxed'):
        return 'Relaxed'
    return name


class Run(object):
    __slots__ = ('ok', 'T', 'L')

    def __init__(self, ok, T, L):
        self.ok, self.T, self.L = ok, T, L

    def J(self, lam=0.5):
        return (1.0 - lam) * self.T + lam * self.L


def load_inputs(split='replication'):
    """({candidate: {map_id: Run}}, {map_id: (pattern, tier)}) for one split of the input file."""
    rows = read_csv('results/selection_experiment/inputs/normalized_inputs.csv.gz',
                    keep=('split', 'name', 'map_id', 'pattern', 'tier', 'T', 'L', 'success'))
    runs, info = {}, {}
    for r in rows:
        if r['split'] != split:
            continue
        runs.setdefault(r['name'], {})[r['map_id']] = Run(r['success'] in ('1', '1.0', 'True'),
                                                          float(r['T']), float(r['L']))
        info[r['map_id']] = (r['pattern'], r['tier'])
    return runs, info


def _less(a, b):
    """Lexicographic comparison of (J, T, L) with the tie tolerance of Section 4.7."""
    for x, y in zip(a, b):
        if x < y - TOLERANCE:
            return True
        if x > y + TOLERANCE:
            return False
    return False


def select(runs, candidates, map_id, lam=0.5):
    """Equation (17): the completed route with the lowest score; ties by T, then L_w, then the
    fixed configuration order. Where no candidate completes, the lowest failure-inclusive score."""
    best = None
    for completed in (True, False):
        for name in candidates:
            run = runs[name][map_id]
            if run.ok != completed:
                continue
            key = (run.J(lam), run.T, run.L)
            if best is None or _less(key, best[0]):
                best = (key, name, run)
        if best is not None:
            return best[1], best[2]
    raise ValueError('no candidate for ' + map_id)


def validation_choice(names, lam):
    """The configuration among ``names`` that completes the most Validation maps; ties by the lowest
    mean score over its completed routes, then by the order of ``names``. Returns the name, the
    number of Validation maps it completes and the number of Validation maps."""
    runs, info = load_inputs('validation')
    maps = sorted(info)
    best = None
    for name in names:
        done = [runs[name][m] for m in maps if runs[name][m].ok]
        key = (-len(done), mean(r.J(lam) for r in done) if done else float('inf'))
        if best is None or key[0] < best[0][0] or (key[0] == best[0][0] and key[1] < best[0][1] - TOLERANCE):
            best = (key, name)
    return best[1], -best[0][0], len(maps)


def fixed_configuration(lam):
    """Condition A: the configuration that completes the most Validation maps; ties by the lowest
    mean score over its completed routes, then by the fixed configuration order."""
    return validation_choice(NON_LEARNING + [c for s in SEEDS for c in learned(s)], lam)[0]


def fixed_zigzag(lam=0.5):
    """The zigzag configuration of the candidate pools between those of Conditions A and B
    (Tables S52 and S53): the rule of Condition A applied to the 16 zigzag configurations."""
    return validation_choice(ZIGZAG, lam)


def conditions(runs, maps, lam=0.5, fixed='BCD'):
    """Per-map (completed, T, L, J) of Conditions A, B and C; C is the mean over training seeds."""
    out = {'A': [], 'B': [], 'C': [], 'C by seed': []}
    chosen = {'B': [], 'C': []}
    for m in maps:
        a = runs[fixed][m]
        out['A'].append((float(a.ok), a.T, a.L, a.J(lam)))
        name, b = select(runs, NON_LEARNING, m, lam)
        out['B'].append((float(b.ok), b.T, b.L, b.J(lam)))
        chosen['B'].append(name)
        per_seed, names = [], []
        for s in SEEDS:
            name, c = select(runs, NON_LEARNING + learned(s), m, lam)
            per_seed.append((float(c.ok), c.T, c.L, c.J(lam)))
            names.append(name)
        out['C'].append(tuple(mean(v[k] for v in per_seed) for k in range(4)))
        out['C by seed'].append(per_seed)
        chosen['C'].append(names)
    return out, chosen


def planning_times():
    """{candidate: {map_id: median wall time}} on the 90 timing maps."""
    out = {}
    for r in read_csv('results/selection_planning_time/candidate_map_medians.csv'):
        name = r['candidate']
        if name.startswith('strict_seed'):
            name = 'Strict_seed' + name[len('strict_seed'):]
        elif name[0] == 'B' and '_seed' in name:
            name = 'Relaxed_' + name
        out.setdefault(name, {})[r['map_id']] = float(r['wall_median_sec'])
    return out


def condition_times():
    times = planning_times()
    maps = sorted(times['BCD'])
    seq_b = [sum(times[c][m] for c in NON_LEARNING) for m in maps]
    seq_c = [mean(sum(times[c][m] for c in NON_LEARNING + learned(s)) for s in SEEDS) for m in maps]
    par_b = [max(times[c][m] for c in NON_LEARNING) for m in maps]
    par_c = [mean(max(times[c][m] for c in NON_LEARNING + learned(s)) for s in SEEDS) for m in maps]
    return times, maps, seq_b, seq_c, par_b, par_c


# ------------------------------------------------------------------------------------------ tables
def table_4():
    runs, info = load_inputs('replication')
    maps = sorted(info)
    fixed = fixed_configuration(0.5)
    cond, _ = conditions(runs, maps, 0.5, fixed)
    times, tmaps, seq_b, seq_c, _, _ = condition_times()
    t = {'A': [times[fixed][m] for m in tmaps], 'B': seq_b, 'C': seq_c}
    rep = Report('Table 4')
    rep.note('fixed configuration chosen on the Validation maps at lambda = 0.5: ' + fixed)
    for i, c in enumerate('ABC', 1):
        v = cond[c]
        rep.row(i, [num(100 * mean(x[0] for x in v), 1), num(mean(x[1] for x in v)), num(mean(x[2] for x in v)),
                    num(mean(x[3] for x in v)), '%s / %s' % (num(percentile(t[c], 50)), num(percentile(t[c], 95)))])
    return [rep]


def table_s36():
    runs, info = load_inputs('replication')
    maps = sorted(info)
    strata = [info[m] for m in maps]
    cond, _ = conditions(runs, maps, 0.5, fixed_configuration(0.5))
    rep = Report('Table S36')
    for i, (second, first) in enumerate((('B', 'A'), ('C', 'A'), ('C', 'B')), 1):
        cells = []
        for k in (3, 1, 2):                      # J, T, L_w
            diff = [y[k] - x[k] for x, y in zip(cond[first], cond[second])]
            m, lo, hi = paired_bootstrap(diff, strata)
            cells.append(interval(m, lo, hi))
            if k == 3:
                relative = 100 * m / mean(x[3] for x in cond[first])
                if second == 'C':        # share of maps with a lower score, averaged over the training seeds
                    lower = 100 * mean(mean(1.0 if y[3] < x[3] - TOLERANCE else 0.0 for y in ys)
                                       for x, ys in zip(cond[first], cond['C by seed']))
                else:
                    lower = 100 * mean(1.0 if y[3] < x[3] - TOLERANCE else 0.0
                                       for x, y in zip(cond[first], cond[second]))
        rep.row(i, [cells[0], num(relative), cells[1], cells[2], num(lower, 1)])
    return [rep]


def confirmation_rows():
    """Refined runs of every planner on the Confirmation set: {(method, seed): {map_id: record}}."""
    rows = read_csv('results/confirmation_set/all_candidates_raw_refined.csv.gz',
                    keep=('map_id', 'pattern', 'tier', 'method', 'stage', 'seed', 'success', 'T', 'L'))
    runs, info = {}, {}
    for r in rows:
        if r['stage'] != 'Refined':
            continue
        runs.setdefault((r['method'], r['seed']), {})[r['map_id']] = Run(r['success'] == '1', float(r['T']), float(r['L']))
        info[r['map_id']] = (r['pattern'], r['tier'])
    return runs, info


def family_values(runs, maps, lam=0.5):
    """Per-map (completed, T, L, J) of the five planner families and of the per-map selection among
    the non-learning candidates, all maps included (failed routes carry their Z-based times)."""
    def one(key):
        return [(float(runs[key][m].ok), runs[key][m].T, runs[key][m].L, runs[key][m].J(lam)) for m in maps]

    def seed_mean(method):
        per_seed = [one((method, str(s))) for s in SEEDS]
        return [tuple(mean(v[i][k] for v in per_seed) for k in range(4)) for i in range(len(maps))]

    def choice(names):
        named = {n: runs[(n, '')] for n in names}
        out = []
        for m in maps:
            _, r = select(named, names, m, lam)
            out.append((float(r.ok), r.T, r.L, r.J(lam)))
        return out
    return {'BCD': one(('BCD', '')), 'WLG': one(('WLG', '')), 'Zigzag': choice(ZIGZAG),
            'Strict': seed_mean('Strict-PPO'), 'Relaxed': seed_mean('Relaxed-PPO'),
            'Selection': choice(NON_LEARNING),
            'Keep-heading': one(('straight', '0')), 'Priority-Greedy': one(('original_priority_greedy', '42')),
            'Random': one(('original_random', '42'))}


def table_5():
    runs, info = confirmation_rows()
    maps = sorted(info)
    fam = family_values(runs, maps)
    rep = Report('Table 5')
    for i, key in enumerate(('BCD', 'WLG', 'Zigzag', 'Strict', 'Relaxed', 'Keep-heading', 'Priority-Greedy',
                             'Random', 'Selection'), 1):
        v = fam[key]
        rep.row(i, [num(100 * mean(x[0] for x in v), 1)] + [num(mean(x[k] for x in v)) for k in (1, 2, 3)])
    return [rep]


def lowest_family_counts(values, info, maps):
    """Number of pattern-tier combinations in which each family has the lowest mean J, by tier."""
    counts = {t: dict.fromkeys(FAMILY_ORDER, 0) for t in TIERS}
    groups = {}
    for i, m in enumerate(maps):
        groups.setdefault(info[m], []).append(i)
    for (pattern, tier), idx in groups.items():
        means = [(mean(values[f][i][3] for i in idx), k, f) for k, f in enumerate(FAMILY_ORDER)]
        counts[tier][min(means)[2]] += 1
    return counts


def table_s22():
    runs, info = load_inputs('replication')
    maps = sorted(info)
    _, chosen = conditions(runs, maps, 0.5, 'BCD')
    counts = {}
    for m, names in zip(maps, chosen['C']):
        c = counts.setdefault(info[m], dict.fromkeys(FAMILY_ORDER, 0))
        for n in names:
            c[family_of(n)] += 1
    rep = Report('Table S22')
    i = 0
    for _, patterns in PATTERN_FAMILIES:
        for p in patterns:
            i += 1
            assert rep.rows[i][1] == p, (rep.rows[i], p)
            rep.row(i, [' / '.join(str(counts[(p, t)][f]) for f in FAMILY_ORDER) for t in TIERS], first_column=2)
    return [rep]


def table_s47():
    times, maps, seq_b, seq_c, par_b, par_c = condition_times()

    def pooled(names):
        return [times[n][m] for n in names for m in maps]
    rows = [('BCD', pooled(['BCD'])), ('WLG', pooled(['WLG'])), ('Zigzag', pooled(ZIGZAG)),
            ('Keep-heading', pooled(['straight'])), ('Strict', pooled(['Strict_seed%d' % s for s in SEEDS]))]
    rows += [('B = %d' % b, pooled(['Relaxed_B%d_seed%d' % (b, s) for s in SEEDS])) for b in BUDGETS]
    rows += [('A', pooled(['BCD'])), ('B', seq_b), ('C', seq_c), ('parallel', par_b)]
    rep = Report('Table S47')

    def cells(v):
        return [num(percentile(v, 50)), num(percentile(v, 95)), num(max(v))]
    for i, (_, v) in enumerate(rows, 1):
        rep.row(i, cells(v), first_column=2)
    if cells(par_c) != cells(par_b):
        rep.note('in parallel, Condition C gives %s, which differs from Condition B' % ' / '.join(cells(par_c)))
    return [rep]


def ratio_rule_runs(split='replication'):
    """Refined routes of the ratio rule under the two masks: {'ratio-strict' | 'ratio-relaxed': {map_id: Run}}."""
    out = {}
    for r in read_csv('results/ratio_rule_controls/refined_per_run.csv.gz',
                      keep=('split', 'map_id', 'mask_family', 'is_success', 'T_sec', 'Lw_sec')):
        if r['split'] == split:
            out.setdefault('ratio-' + r['mask_family'], {})[r['map_id']] = Run(
                r['is_success'] in ('1', '1.0', 'True'), float(r['T_sec']), float(r['Lw_sec']))
    return out


def table_s51():
    """Per-map selection among 18, 19 and 21 non-learning candidates, without and with the five
    learned candidates of one training seed (mean over the training seeds). The added rules follow
    the zigzag configurations and precede the learned policies in the fixed configuration order."""
    runs, info = load_inputs('replication')
    runs.update(ratio_rule_runs('replication'))
    maps = sorted(info)
    strata = [info[m] for m in maps]
    pools = (NON_LEARNING, NON_LEARNING + ['straight'],
             NON_LEARNING + ['straight', 'ratio-strict', 'ratio-relaxed'])
    rep = Report('Table S51')
    for i, pool in enumerate(pools, 1):
        without = [select(runs, pool, m)[1].J() for m in maps]
        by_seed = [[select(runs, pool + learned(s), m)[1].J() for s in SEEDS] for m in maps]
        with_learned = [mean(v) for v in by_seed]
        m_, lo, hi = paired_bootstrap([b - a for a, b in zip(without, with_learned)], strata)
        lower = sum(1 for a, v in zip(without, by_seed) for b in v if b < a - TOLERANCE)
        pairs = len(maps) * len(SEEDS)
        rep.row(i, [num(mean(without)), num(mean(with_learned)), interval(m_, lo, hi),
                    num(100 * m_ / mean(without)), '%d (%s%%)' % (lower, num(100.0 * lower / pairs, 1))])
    return [rep]


# ------------------------------------------------------------------------------ post hoc summaries
def selected(runs, maps, pool, lam=0.5):
    """Per-map (T, L_w, J) of the route selected among ``pool``."""
    out = []
    for m in maps:
        run = select(runs, pool, m, lam)[1]
        out.append((run.T, run.L, run.J(lam)))
    return out


def selected_by_seed(runs, maps, pool, lam=0.5):
    """Per map, the (T, L_w, J) selected among ``pool`` and the five learned candidates of each
    training seed, in the order of SEEDS."""
    per_seed = [selected(runs, maps, pool + learned(s), lam) for s in SEEDS]
    return [[v[i] for v in per_seed] for i in range(len(maps))]


def seed_mean(values):
    return [tuple(mean(v[k] for v in per_seed) for k in range(3)) for per_seed in values]


def lower_count(first, second):
    """Number of maps on which the score of ``second`` is lower than that of ``first``."""
    return sum(1 for x, y in zip(first, second) if y[2] < x[2] - TOLERANCE)


def exchange_counts(first, second):
    """Maps by the differences of ``second`` from ``first`` in T and L_w: (same T and L_w, both
    lower, T lower and L_w higher, L_w lower and T higher, any other case)."""
    same = both = t_only = l_only = other = 0
    for x, y in zip(first, second):
        d_t, d_l = y[0] - x[0], y[1] - x[1]
        if abs(d_t) <= TOLERANCE and abs(d_l) <= TOLERANCE:
            same += 1
        elif d_t < -TOLERANCE and d_l < -TOLERANCE:
            both += 1
        elif d_t < -TOLERANCE and d_l > TOLERANCE:
            t_only += 1
        elif d_t > TOLERANCE and d_l < -TOLERANCE:
            l_only += 1
        else:
            other += 1
    return same, both, t_only, l_only, other


def table_s52():
    """Per-map selection within candidate pools between those of Conditions A and B: BCD; BCD and
    WLG; BCD, WLG and the zigzag configuration fixed on the Validation maps; the 18 non-learning
    candidates; and these with the learned candidates of one training seed. The two pools between
    A and B were not specified in advance (post hoc)."""
    runs, info = load_inputs('replication')
    maps = sorted(info)
    strata = [info[m] for m in maps]
    zigzag, completed, validation_maps = fixed_zigzag()
    by_seed = selected_by_seed(runs, maps, NON_LEARNING)
    pools = [selected(runs, maps, [fixed_configuration(0.5)]), selected(runs, maps, ['BCD', 'WLG']),
             selected(runs, maps, ['BCD', 'WLG', zigzag]), selected(runs, maps, NON_LEARNING), seed_mean(by_seed)]
    rep = Report('Table S52')
    rep.note('zigzag configuration fixed on the Validation maps: %s (completed %d of %d maps)'
             % (zigzag, completed, validation_maps))
    for i, values in enumerate(pools, 1):
        cells = [num(mean(v[k] for v in values)) for k in range(3)]
        if i > 1:
            previous = pools[i - 2]
            m_, lo, hi = paired_bootstrap([y[2] - x[2] for x, y in zip(previous, values)], strata)
            if i == 5:           # Condition C: map-seed pairs with a lower score than under Condition B
                lower = sum(1 for x, per_seed in zip(previous, by_seed) for y in per_seed if y[2] < x[2] - TOLERANCE)
                count = '%s of %s pairs' % (format(lower, ','), format(len(maps) * len(SEEDS), ','))
            else:
                count = '%d maps' % lower_count(previous, values)
            cells += [interval(m_, lo, hi), count]
        rep.row(i, cells)
    for label, values in (('third row', pools[2]), ('row B', pools[3])):
        m_, lo, hi = paired_bootstrap([y[2] - x[2] for x, y in zip(pools[0], values)], strata)
        rep.note('%s relative to row A: %s s, lower J on %d maps' % (label, interval(m_, lo, hi), lower_count(pools[0], values)))
    rep.note('BCD and WLG relative to row A: mean L_w %s s, mean T %s s'
             % (num(mean(y[1] - x[1] for x, y in zip(pools[0], pools[1]))),
                num(mean(y[0] - x[0] for x, y in zip(pools[0], pools[1])))))
    rep.note('Condition B against Condition A by map (same T and L_w / both lower / T lower and L_w higher / '
             'L_w lower and T higher / other): %s' % ' / '.join(str(n) for n in exchange_counts(pools[0], pools[3])))
    return [rep]


def table_s53():
    """Mission score with the sequential planning time of each pool added, on the 90 maps on which
    the planning time was measured (one map of each pattern-tier combination). Not specified in
    advance (post hoc)."""
    runs, info = load_inputs('replication')
    times = planning_times()
    maps = sorted(times['BCD'])
    zigzag = fixed_zigzag()[0]
    pools = [[fixed_configuration(0.5)], ['BCD', 'WLG'], ['BCD', 'WLG', zigzag], NON_LEARNING]
    rows = [([sum(times[c][m] for c in pool) for m in maps], [v[2] for v in selected(runs, maps, pool)])
            for pool in pools]
    rows.append(([mean(sum(times[c][m] for c in NON_LEARNING + learned(s)) for s in SEEDS) for m in maps],
                 [v[2] for v in seed_mean(selected_by_seed(runs, maps, NON_LEARNING))]))
    rep = Report('Table S53')
    for i, (t, j) in enumerate(rows, 1):
        rep.row(i, [num(percentile(t, 50)), num(percentile(t, 95)), num(mean(j)),
                    num(mean(a + b for a, b in zip(j, t)))])
    for label, second, first in (('B - A', 3, 0), ('C - B', 4, 3), ('third row - A', 2, 0), ('second row - A', 1, 0)):
        (t1, j1), (t2, j2) = rows[first], rows[second]
        routes = [b - a for a, b in zip(j1, j2)]
        delayed = [(b + tb) - (a + ta) for a, b, ta, tb in zip(j1, j2, t1, t2)]
        rep.note('%s on the %d timed maps: %s s for the routes alone (lower on %d maps), %s s with the planning '
                 'time added (lower on %d maps)'
                 % (label, len(maps), num(mean(routes), sign=True), sum(1 for d in routes if d < -TOLERANCE),
                    num(mean(delayed), sign=True), sum(1 for d in delayed if d < -TOLERANCE)))
    return [rep]


def lambda_selections(runs, maps):
    """{lambda: (Condition B per map, Condition C per map and training seed)} at the five values
    of lambda; the candidate routes are unchanged and Equation (17) is applied at each value."""
    return {lam: (selected(runs, maps, NON_LEARNING, lam), selected_by_seed(runs, maps, NON_LEARNING, lam))
            for lam in LAMBDAS}


def table_s54():
    """Mean T and L_w of the routes selected under Conditions B and C at five values of lambda
    (the values plotted in Figure 4). The comparison across lambda was not specified in advance."""
    runs, info = load_inputs('replication')
    maps = sorted(info)
    chosen = lambda_selections(runs, maps)
    rep = Report('Table S54')
    for i, lam in enumerate(LAMBDAS, 1):
        b, c = chosen[lam][0], seed_mean(chosen[lam][1])
        rep.row(i, [num(mean(v[0] for v in b)), num(mean(v[1] for v in b)),
                    num(mean(v[0] for v in c)), num(mean(v[1] for v in c))])
    return [rep]


TABLES = {'Table 4': table_4, 'Table 5': table_5, 'Table S22': table_s22, 'Table S36': table_s36,
          'Table S47': table_s47, 'Table S51': table_s51, 'Table S52': table_s52, 'Table S53': table_s53,
          'Table S54': table_s54}
