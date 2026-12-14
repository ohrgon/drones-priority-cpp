"""Detour budgets, reward components, mask settings and the reward coefficient.

Tables S14, S15, S23, S33, S34 and S44 of the Supplementary Materials.

Inputs
    budgets            results/budget_b1_b2_b4_seeds_8_77/, results/main_seeds_8_77/,
                       results/refinement_b6_common/, src/refinement_relaxed_b6_40m/reference/
    reward components  results/reward_components/seeds_8_77/, results/reward_components/seed42/
    mask settings      results/mask_controls_three_seeds/
    reward coefficient results/strict_beta_seed42/
"""
from . import data
from .common import Report, SEEDS, mean, num
from .three_seed import pm

SOURCES = ('synthetic', 'osm')


def _maps(runs, source):
    return sorted(m for m, r in runs.items() if r.source == source)


# ------------------------------------------------------------------------------ detour budgets
def budgets():
    """{seed: {budget: (Synthetic completed, [Syn T, Syn L, OSM T, OSM L])}} on the seed's
    common-success set across the five budgets."""
    out, common_n = {}, {}
    for s in SEEDS:
        runs = {b: data.ppo_test(b, s) for b in data.BUDGETS}
        out[s] = {}
        for source in SOURCES:
            maps = _maps(runs[0], source)
            common = [m for m in maps if all(runs[b][m].ok for b in data.BUDGETS)]
            common_n[(s, source)] = len(common)
            for b in data.BUDGETS:
                done, values = out[s].setdefault(b, [0, []])
                if source == 'synthetic':
                    out[s][b][0] = sum(1 for m in maps if runs[b][m].ok)
                values += [mean(runs[b][m].T for m in common), mean(runs[b][m].L for m in common)]
    return out, common_n


def table_s14():
    res, common_n = budgets()
    rep = Report('Table S14')
    row = 0
    for b in data.BUDGETS:
        for s in SEEDS:
            row += 1
            done, values = res[s][b]
            rep.row(row, ['%d/720' % done] + [num(v) for v in values], first_column=2)
    rep.note('common-success n by seed: Synthetic %s, OSM %s' % (
        ', '.join(str(common_n[(s, 'synthetic')]) for s in SEEDS), ', '.join(str(common_n[(s, 'osm')]) for s in SEEDS)))
    return [rep]


def table_s33():
    res, _ = budgets()
    rep = Report('Table S33')
    for row, b in enumerate(data.BUDGETS, 1):
        rep.row(row, [' / '.join(str(res[s][b][0]) for s in SEEDS)]
                + [pm([res[s][b][1][k] for s in SEEDS]) for k in range(4)])
    return [rep]


# --------------------------------------------------------------------------- reward components
def reward_runs(condition, seed):
    """Raw Test-set runs of the Relaxed (B = 6) policy trained with the complete reward (FULL),
    without the completion reward (NTERM) or without the new-visit reward (NCOV)."""
    if condition == 'FULL':
        return data.ppo_test(6, seed, 'raw')
    if seed == 42:
        table = data._load('results/reward_components/seed42/seed42_raw_per_map.csv.gz')
        return table[('ppo_B6_%s_beta05_40M_schedule' % condition, 'refined', 'test')]
    table = data._load('results/reward_components/seeds_8_77/%s_seed%d/evaluation/test/raw_per_map.csv.gz' % (condition, seed))
    runs = {}
    for maps in table.values():
        runs.update(maps)
    return runs


CONDITIONS = ('FULL', 'NTERM', 'NCOV')


def reward_components():
    out = {}
    for source in SOURCES:
        for s in SEEDS:
            runs = {c: reward_runs(c, s) for c in CONDITIONS}
            maps = _maps(runs['FULL'], source)
            common = [m for m in maps if all(runs[c][m].ok for c in CONDITIONS)]
            full = None
            for c in CONDITIONS:
                # the percentage changes of Table S15 and the three-seed means of Table S34 were
                # computed from the tabulated times (0.01 s)
                T, L = (round(mean(getattr(runs[c][m], k) for m in common), 2) for k in ('raw_T', 'raw_L'))
                full = full or (T, L)
                out[(source, s, c)] = {'done': sum(1 for m in maps if runs[c][m].ok), 'total': len(maps), 'n': len(common),
                                       'T': T, 'L': L, 'dT': 100 * (T - full[0]) / full[0], 'dL': 100 * (L - full[1]) / full[1]}
    return out


def table_s15():
    res = reward_components()
    rep = Report('Table S15')
    row = 0
    for source in SOURCES:
        for s in SEEDS:
            for c in CONDITIONS:
                row += 1
                v = res[(source, s, c)]
                rep.row(row, ['%d/%d' % (v['done'], v['total']), str(v['n']), num(v['T']), num(v['dT'], sign=c != 'FULL'),
                              num(v['L']), num(v['dL'], sign=c != 'FULL')], first_column=3)
    return [rep]


def table_s34():
    res = reward_components()
    rep = Report('Table S34')
    row = 0
    for source in SOURCES:
        for c in CONDITIONS:
            row += 1
            per_seed = [res[(source, s, c)] for s in SEEDS]
            delta = (lambda k: '–') if c == 'FULL' else (lambda k: pm([v[k] for v in per_seed], sign=True))
            rep.row(row, [' / '.join(str(v['done']) for v in per_seed), pm([v['T'] for v in per_seed]), delta('dT'),
                          pm([v['L'] for v in per_seed]), delta('dL')], first_column=2)
    return [rep]


# -------------------------------------------------------------------------------- mask settings
def mask_runs(setting, seed):
    if setting == 'Relaxed':
        return data.ppo_test(6, seed, 'raw')
    if setting == 'Strict':
        return data.ppo_test(0, seed, 'raw')
    table = data._load('results/mask_controls_three_seeds/%s_seed%d/evaluation/test/raw_per_map.csv.gz' % (setting, seed))
    runs = {}
    for maps in table.values():
        runs.update(maps)
    return runs


def table_s44():
    rep = Report('Table S44')
    for row, setting in enumerate(('none', 'boundary', 'Relaxed', 'Strict'), 1):
        cells = []
        for source in SOURCES:
            done, visited = [], []
            for s in SEEDS:
                runs = mask_runs(setting, s)
                maps = _maps(runs, source)
                done.append(str(sum(1 for m in maps if runs[m].ok)))
                visited.append(num(mean(runs[m].coverage for m in maps)))
            cells += [' / '.join(done), ' / '.join(visited)]
        rep.row(row, cells)
    return [rep]


# --------------------------------------------------------------------------- reward coefficient
def beta_runs(beta):
    if beta == 0.5:
        return data.ppo_test(0, 42, 'raw')
    table = data._load('results/strict_beta_seed42/strict_b%d/test/raw_per_map.csv.gz' % int(beta))
    runs = {}
    for maps in table.values():
        runs.update(maps)
    return runs


def table_s23():
    rep = Report('Table S23')
    row = 0
    for source in SOURCES:
        for beta in (0, 0.5, 1):
            row += 1
            runs = beta_runs(beta)
            maps = _maps(runs, source)
            done = [m for m in maps if runs[m].ok]
            rep.row(row, ['%s of %s' % (num(len(done), 0), num(len(maps), 0)), num(mean(runs[m].T for m in maps)),
                          num(mean(runs[m].L for m in maps)), num(mean(runs[m].J() for m in maps))], first_column=2)
    return [rep]


TABLES = {'Table S14': table_s14, 'Table S15': table_s15, 'Table S23': table_s23, 'Table S33': table_s33,
          'Table S34': table_s34, 'Table S44': table_s44}
