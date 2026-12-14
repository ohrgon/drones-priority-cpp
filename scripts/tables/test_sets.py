"""The five planner families on the Test sets, with the corresponding Confirmation entries.

Tables S21, S41 and S43 of the Supplementary Materials.

Inputs
    results/zigzag_sweeps/sweep-test/per_map.csv.gz          BCD, WLG and the 16 zigzag configurations
    results/main_seeds_8_77/, results/refinement_b6_common/,
    src/refinement_relaxed_b6_40m/reference/                 Strict and Relaxed (B = 6), three seeds
    results/confirmation_set/all_candidates_raw_refined.csv.gz
"""
from . import data, selection
from .common import Report, SEEDS, mean, num, paired_bootstrap, read_csv, sd

UNIFORM_ALTERNATING = ('checkerboard_sparse', 'uniform_lattice', 'uniform_random')


def test_family_values(source, lam=0.5):
    """Per-map (completed, T, L, J) of the planner families on one Test set, all maps included."""
    bcd = data.classical_test('BCD')
    maps = data.maps_of(bcd, source)
    info = {m: (bcd[m].pattern, bcd[m].tier) for m in maps}
    classical = {name: data.classical_test(name) for name in selection.NON_LEARNING}

    def one(runs):
        return [(float(runs[m].ok), runs[m].T, runs[m].L, runs[m].J(lam)) for m in maps]

    def seed_mean(budget):
        per_seed = [one(data.ppo_test(budget, s)) for s in SEEDS]
        return [tuple(mean(v[i][k] for v in per_seed) for k in range(4)) for i in range(len(maps))]

    def choice(names):
        out = []
        for m in maps:
            _, r = selection.select(classical, names, m, lam)
            out.append((float(r.ok), r.T, r.L, r.J(lam)))
        return out
    values = {'BCD': one(classical['BCD']), 'WLG': one(classical['WLG']), 'Zigzag': choice(selection.ZIGZAG),
              'Strict': seed_mean(0), 'Relaxed': seed_mean(6), 'Selection': choice(selection.NON_LEARNING)}
    return values, maps, info


def table_s41():
    rep = Report('Table S41')
    row = 0
    for source in ('synthetic', 'osm'):
        values, maps, _ = test_family_values(source)
        for key in ('BCD', 'WLG', 'Zigzag', 'Strict', 'Relaxed', 'Selection'):
            row += 1
            v = values[key]
            rep.row(row, [num(100 * mean(x[0] for x in v))] + [num(mean(x[k] for x in v)) for k in (1, 2, 3)],
                    first_column=2)
    return [rep]


def table_s43():
    values, maps, info = test_family_values('synthetic')
    test = selection.lowest_family_counts(values, info, maps)
    runs, cinfo = selection.confirmation_rows()
    cmaps = sorted(cinfo)
    confirmation = selection.lowest_family_counts(selection.family_values(runs, cmaps), cinfo, cmaps)
    rep = Report('Table S43')
    for i, tier in enumerate(selection.TIERS, 1):
        rep.row(i, ['%d / %d' % (test[tier][f], confirmation[tier][f]) for f in selection.FAMILY_ORDER])
    rep.row(6, ['%d / %d' % (sum(test[t][f] for t in selection.TIERS), sum(confirmation[t][f] for t in selection.TIERS))
                for f in selection.FAMILY_ORDER])
    return [rep]


def sign_flip_p(differences):
    """Exact two-sided sign-flip permutation p value of the mean difference: all 2^n sign
    assignments are counted by splitting the maps into two halves. The manuscript used 100,000
    random assignments; the two agree at the printed precision."""
    import numpy as np
    d = np.asarray(differences, dtype=float)
    half = len(d) // 2

    def signed_sums(v):
        out = np.zeros(1)
        for x in v:
            out = np.concatenate([out + x, out - x])
        return out
    a, b = signed_sums(d[:half]), np.sort(signed_sums(d[half:]))
    t = abs(d.sum()) * (1 - 1e-12)
    count = (len(b) - np.searchsorted(b, t - a, side='left')).sum() + np.searchsorted(b, -t - a, side='right').sum()
    return float(count) / 2.0 ** len(d)


def holm(p_values):
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted, running = [0.0] * len(p_values), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, p_values[i] * (len(p_values) - rank)))
        adjusted[i] = running
    return adjusted


def p_text(p):
    if p < 0.001:
        return '<0.001'
    return '%.3f' % p if p < 0.1 else '%.2f' % p


def _subset_rows(get, maps, pattern_of):
    """Eight comparisons (tier x baseline x metric) of Relaxed (three-seed mean) with BCD and WLG."""
    rows = []
    for tier in ('tier_4', 'tier_5'):
        subset = [m for m in maps if pattern_of[m][1] == tier and pattern_of[m][0] in UNIFORM_ALTERNATING]
        strata = [pattern_of[m][0] for m in subset]
        for base in ('BCD', 'WLG'):
            for metric in ('T', 'L'):
                diff = [mean(get('Relaxed', s, m, metric) for s in SEEDS) - get(base, None, m, metric) for m in subset]
                m_, lo, hi = paired_bootstrap(diff, strata, sort_strata=False)
                rows.append({'n': len(subset), 'cell': '%s (%s, %s)' % (num(m_, sign=True), num(lo, sign=True), num(hi, sign=True)),
                             'dz': num(m_ / sd(diff), sign=True), 'p': sign_flip_p(diff),
                             'lower': str(sum(1 for x in diff if x < 0))})
    for r, p in zip(rows, holm([r['p'] for r in rows])):
        r['p'] = p_text(p)
    return rows


def table_s21():
    bcd, wlg = data.classical_test('BCD'), data.classical_test('WLG')
    relaxed = {s: data.ppo_test(6, s) for s in SEEDS}
    tmaps = data.maps_of(bcd, 'synthetic')

    def test_get(name, seed, m, metric):
        runs = relaxed[seed] if name == 'Relaxed' else (bcd if name == 'BCD' else wlg)
        return getattr(runs[m], metric)
    runs, cinfo = selection.confirmation_rows()

    def conf_get(name, seed, m, metric):
        key = ('Relaxed-PPO', str(seed)) if name == 'Relaxed' else (name, '')
        return getattr(runs[key][m], metric)
    # the strata (patterns) are visited in the order of the maps: sorted identifiers on the Test
    # set and the order of the evaluation manifest on the Confirmation set
    manifest = [r['map_id'] for r in read_csv('results/confirmation_set/evaluation_manifest900.csv', keep=('map_id',))]
    rows = _subset_rows(test_get, tmaps, {m: (bcd[m].pattern, bcd[m].tier) for m in tmaps})
    rows += _subset_rows(conf_get, manifest, cinfo)
    rep = Report('Table S21')
    for i, r in enumerate(rows, 1):
        rep.row(i, [r['cell'], r['dz'], r['p'], r['lower']], first_column=4)
    rep.note('maps per tier: Test %d, Confirmation %d; p values by exact enumeration' % (rows[0]['n'], rows[8]['n']))
    return [rep]


def table_s31():
    """Table S31 describes the map sets of each comparison; its one numeric entry is the size of
    the two Test sets."""
    bcd = data.classical_test('BCD')
    rep = Report('Table S31')
    rep.cell(1, 1, 'Synthetic %d / OSM %d' % (len(data.maps_of(bcd, 'synthetic')), len(data.maps_of(bcd, 'osm'))))
    return [rep]


TABLES = {'Table S21': table_s21, 'Table S31': table_s31, 'Table S41': table_s41, 'Table S43': table_s43}
