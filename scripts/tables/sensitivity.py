"""Sensitivity evaluation with modified priority maps and start positions.

Tables S27, S28 and S29 of the Supplementary Materials.

Inputs
    results/sensitivity_priority_start/per_route.csv.gz
        Refined T and L_w of the 33 candidate configurations on 180 Synthetic and 100 OSM Test
        maps in the original condition and in five modified conditions. ``T_pen`` and ``Lw_pen``
        are the failure-inclusive values (unvisited cells and the completion time set to Z).
"""
from . import selection
from .common import Report, SEEDS, mean, num, paired_bootstrap, read_csv

CONDITIONS = (('original', 'Original'), ('flat', 'Uniform priority'), ('binary', 'Two-level priority'),
              ('relocate5', 'Grade 5 relocated'), ('opposite', 'Opposite start'), ('random', 'Hashed start'))
DOMAINS = ('synthetic', 'osm')
_DATA = None
_UNCHANGED = set()


def name_of(candidate):
    if candidate.startswith('strict_seed'):
        return 'Strict_seed' + candidate[len('strict_seed'):]
    if candidate[0] == 'B' and '_seed' in candidate:
        return 'Relaxed_' + candidate
    return candidate


def load():
    """{(domain, condition): ({candidate: {map_id: Run}}, {map_id: (pattern, tier)})}"""
    global _DATA
    if _DATA is None:
        _DATA = {}
        for r in read_csv('results/sensitivity_priority_start/per_route.csv.gz'):
            runs, info = _DATA.setdefault((r['domain'], r['condition']), ({}, {}))
            runs.setdefault(name_of(r['candidate_id']), {})[r['map_id']] = selection.Run(
                r['success'] == '1', float(r['T_pen']), float(r['Lw_pen']))
            info[r['map_id']] = (r['pattern'], r['tier'])
            if r['condition'] == 'relocate5' and float(r['relocate_m'] or 0) == 0:
                _UNCHANGED.add((r['domain'], r['map_id']))
    return _DATA


def maps_of(domain, condition):
    """Maps of a condition. A map without grade-5 cells is unchanged by the relocation and is left
    out of the relocated condition (two OSM maps)."""
    info = load()[(domain, condition)][1]
    if condition == 'relocate5':
        return sorted(m for m in info if (domain, m) not in _UNCHANGED)
    return sorted(info)


def strata_of(domain, info, maps):
    return [info[m] if domain == 'synthetic' else 'all' for m in maps]


def families(runs, maps, lam=0.5):
    """Per-map (completed, T, L, J) of the five planner families."""
    def one(name):
        return [(float(runs[name][m].ok), runs[name][m].T, runs[name][m].L, runs[name][m].J(lam)) for m in maps]

    def seed_mean(pattern):
        per_seed = [one(pattern % s) for s in SEEDS]
        return [tuple(mean(v[i][k] for v in per_seed) for k in range(4)) for i in range(len(maps))]
    zigzag = []
    for m in maps:
        _, r = selection.select(runs, selection.ZIGZAG, m, lam)
        zigzag.append((float(r.ok), r.T, r.L, r.J(lam)))
    return {'BCD': one('BCD'), 'WLG': one('WLG'), 'Zigzag': zigzag, 'Strict': seed_mean('Strict_seed%d'),
            'Relaxed': seed_mean('Relaxed_B6_seed%d')}


def table_s27():
    rep = Report('Table S27')
    row = 0
    for domain in DOMAINS:
        for condition, _ in CONDITIONS:
            runs, info = load()[(domain, condition)]
            maps = maps_of(domain, condition)
            fam = families(runs, maps)
            for k, key in enumerate(('BCD', 'WLG', 'Zigzag', 'Strict', 'Relaxed')):
                row += 1
                v = fam[key]
                if k == 0 and rep.rows[row][2] != str(len(maps)):
                    rep.cell(row, 2, str(len(maps)))
                rep.row(row, [num(100 * mean(x[0] for x in v), 1)] + [num(mean(x[i] for x in v)) for i in (1, 2, 3)],
                        first_column=4)
    return [rep]


def table_s28():
    rep = Report('Table S28')
    row = 0
    for domain in DOMAINS:
        for condition, _ in CONDITIONS:
            row += 1
            runs, info = load()[(domain, condition)]
            maps = maps_of(domain, condition)
            strata = strata_of(domain, info, maps)
            cond, chosen = selection.conditions(runs, maps, 0.5, 'BCD')
            cells = [str(len(maps))] + [num(mean(x[3] for x in cond[c])) for c in 'ABC']
            for second, first in (('B', 'A'), ('C', 'B')):
                diff = [y[3] - x[3] for x, y in zip(cond[first], cond[second])]
                m, lo, hi = paired_bootstrap(diff, strata)
                cells.append('%s (%s, %s)' % (num(m), num(lo), num(hi)))
            picked = [selection.family_of(n) for names in chosen['C'] for n in names]
            cells += [num(100.0 * picked.count(f) / len(picked), 1) for f in selection.FAMILY_ORDER]
            rep.row(row, cells, first_column=2)
    return [rep]


def table_s29():
    rep = Report('Table S29')
    row = 0
    for domain in DOMAINS:
        runs0, info = load()[(domain, 'original')]
        for condition, _ in CONDITIONS[1:]:
            maps = maps_of(domain, condition)
            strata = strata_of(domain, info, maps)
            base = families(runs0, maps)
            fam = families(load()[(domain, condition)][0], maps)
            for k in ((1,) if condition in ('flat', 'binary', 'relocate5') else (1, 2, 3)):
                row += 1
                cells = []
                for key in ('BCD', 'WLG', 'Strict', 'Relaxed'):
                    diff = [y[k] - x[k] for x, y in zip(base[key], fam[key])]
                    m, lo, hi = paired_bootstrap(diff, strata)
                    cells.append('%s (%s, %s)' % (num(m, 1, True), num(lo, 1, True), num(hi, 1, True)))
                rep.row(row, cells, first_column=3)
    return [rep]


TABLES = {'Table S27': table_s27, 'Table S28': table_s28, 'Table S29': table_s29}
