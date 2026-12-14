"""Strict and Relaxed (B = 6) policies of training seeds 8, 42 and 77 on the Test sets.

Tables S1-S4, S6, S32, S38, S42 and S46 of the Supplementary Materials.

Inputs
    results/main_seeds_8_77/{strict,relaxed}_seed{8,77}/evaluation/test/{raw,refined}_per_map.csv
    results/refinement_b6_common/report/all_B6_raw_refined_per_map.csv              Relaxed, seed 42
    src/refinement_relaxed_b6_40m/reference/previous_B0124_classical_Raw_Refined.csv.gz   Strict, seed 42
    results/zigzag_sweeps/sweep-test/per_map.csv.gz                                 BCD and WLG
"""
from . import data
from .common import Report, SEEDS, mean, num, sd

QUARTILES = ('priority_arrival_25_sec', 'priority_arrival_50_sec', 'priority_arrival_75_sec')
EXTRA = QUARTILES + ('path_changed',)
SOURCES = (('synthetic', 'Syn.'), ('osm', 'OSM'))
VARIANTS = (('Strict', 0), ('Relaxed', 6))


def pm(values, digits=2, sign=False):
    return '%s ± %s' % (num(mean(values), digits, sign), num(sd(values), digits))


def runs(stage='refined'):
    """{(variant, seed): {map_id: Record}} and the two baselines."""
    ppo = {(name, s): data.ppo_test(b, s, stage, EXTRA if stage == 'refined' else QUARTILES)
           for name, b in VARIANTS for s in SEEDS}
    base = {name: data.classical_test(name, 'refined', QUARTILES) for name in ('BCD', 'WLG')}
    return ppo, base


def common_set(maps, groups):
    return [m for m in maps if all(g[m].ok for g in groups)]


def metrics(run, maps):
    """Mean T25, T50, T75, T and L_w over ``maps``."""
    return ([mean(float(run[m].extra[q]) for m in maps) for q in QUARTILES]
            + [mean(run[m].T for m in maps), mean(run[m].L for m in maps)])


def overall():
    ppo, base = runs()
    out = {}
    for source, _ in SOURCES:
        maps = data.maps_of(base['BCD'], source)
        common = common_set(maps, list(ppo.values()) + list(base.values()))
        out[source] = {'maps': maps, 'common': common,
                       'ppo': {k: (sum(1 for m in maps if r[m].ok), metrics(r, common)) for k, r in ppo.items()},
                       'base': {k: (sum(1 for m in maps if r[m].ok), metrics(r, common)) for k, r in base.items()}}
    return out


def table_s1():
    res = overall()
    rep = Report('Table S1')
    row = 0
    for source, _ in SOURCES:
        n = len(res[source]['maps'])
        for name, _ in VARIANTS:
            for s in SEEDS:
                row += 1
                done, values = res[source]['ppo'][(name, s)]
                rep.row(row, ['%d/%d' % (done, n)] + [num(v) for v in values], first_column=3)
    return [rep]


def table_s42():
    res = overall()
    rep = Report('Table S42')
    row = 0
    for source, _ in SOURCES:
        row += 1                                    # the panel heading carries the common-success n
        n = len(res[source]['maps'])
        heading = rep.rows[row][0]
        if 'n = %d' % len(res[source]['common']) not in heading or '%d maps' % n not in heading:
            rep.cell(row, 0, 'n = %d of %d maps' % (len(res[source]['common']), n))
        for name, _ in VARIANTS:
            row += 1
            per_seed = [res[source]['ppo'][(name, s)] for s in SEEDS]
            rep.row(row, [pm([100.0 * d / n for d, _ in per_seed])]
                    + [pm([v[k] for _, v in per_seed]) for k in range(5)])
        for name in ('BCD', 'WLG'):
            row += 1
            done, values = res[source]['base'][name]
            rep.row(row, [num(100.0 * done / n)] + [num(v) for v in values])
    return [rep]


def by_tier():
    ppo, base = runs()
    maps = data.maps_of(base['BCD'], 'synthetic')
    out = []
    for tier in data.TIERS:
        subset = [m for m in maps if base['BCD'][m].tier == tier]
        common = common_set(subset, list(ppo.values()))
        out.append((tier, subset, common, ppo))
    return out


def table_s2():
    rep = Report('Table S2')
    row = 0
    for tier, subset, common, ppo in by_tier():
        for s in SEEDS:
            row += 1
            strict, relaxed = ppo[('Strict', s)], ppo[('Relaxed', s)]
            rep.row(row, ['%d / %d' % (sum(1 for m in subset if strict[m].ok), sum(1 for m in subset if relaxed[m].ok)),
                          str(len(common)), num(mean(strict[m].T for m in common)), num(mean(relaxed[m].T for m in common)),
                          num(mean(strict[m].L for m in common)), num(mean(relaxed[m].L for m in common))], first_column=2)
    return [rep]


def table_s38():
    rep = Report('Table S38')
    for row, (tier, subset, common, ppo) in enumerate(by_tier(), 1):
        def rate(name):
            return [100.0 * sum(1 for m in subset if ppo[(name, s)][m].ok) / len(subset) for s in SEEDS]

        def col(name, metric):
            return pm([mean(getattr(ppo[(name, s)][m], metric) for m in common) for s in SEEDS])
        strict_rate = rate('Strict')
        strict_text = num(mean(strict_rate)) if sd(strict_rate) == 0 else pm(strict_rate)
        rep.row(row, ['%s / %s' % (strict_text, pm(rate('Relaxed'))), str(len(common)),
                      col('Strict', 'T'), col('Relaxed', 'T'), col('Strict', 'L'), col('Relaxed', 'L')])
    return [rep]


def table_s3():
    """Maps on which a PPO route has lower L_w than BCD and lower T than WLG, by family and tier."""
    ppo, base = runs()
    maps = data.maps_of(base['BCD'], 'synthetic')
    rep = Report('Table S3')
    row = 0
    for family, patterns in data.SPATIAL_FAMILIES + (('All', None),):
        cells = {}
        for tier in data.TIERS:
            subset = [m for m in maps if base['BCD'][m].tier == tier
                      and (patterns is None or base['BCD'][m].pattern in patterns)]
            common = common_set(subset, list(ppo.values()))
            for name, _ in VARIANTS:
                for s in SEEDS:
                    r = ppo[(name, s)]
                    count = sum(1 for m in common if r[m].L < base['BCD'][m].L and r[m].T < base['WLG'][m].T)
                    cells.setdefault((name, s), []).append('%d/%d' % (count, len(common)))
        for name, _ in VARIANTS:
            for s in SEEDS:
                row += 1
                if row < len(rep.rows):
                    rep.row(row, cells[(name, s)], first_column=3)
    return [rep]


SUBSETS = (('All Tier 4', 'tier_4', None), ('All Tier 5', 'tier_5', None),
           ('Uniform/alternating Tier 4', 'tier_4', 'Uniform/alternating'),
           ('Uniform/alternating Tier 5', 'tier_5', 'Uniform/alternating'))


def high_density():
    """Per subset and seed: n, gains of Relaxed over BCD and WLG in T and L_w (percent of the
    baseline mean; positive when Relaxed is lower) and the number of maps on which Relaxed is lower
    than both baselines in both metrics."""
    ppo, base = runs()
    maps = data.maps_of(base['BCD'], 'synthetic')
    out = []
    for label, tier, family in SUBSETS:
        subset = [m for m in maps if base['BCD'][m].tier == tier
                  and (family is None or data.FAMILY_OF_PATTERN[base['BCD'][m].pattern] == family)]
        common = common_set(subset, list(ppo.values()))
        per_seed = []
        for s in SEEDS:
            r = ppo[('Relaxed', s)]
            gains = []
            for b in ('BCD', 'WLG'):
                for metric in ('T', 'L'):
                    reference = mean(getattr(base[b][m], metric) for m in common)
                    gains.append(100.0 * (reference - mean(getattr(r[m], metric) for m in common)) / reference)
            joint = sum(1 for m in common if all(r[m].T < base[b][m].T and r[m].L < base[b][m].L for b in ('BCD', 'WLG')))
            per_seed.append((gains, joint))
        out.append((label, len(common), per_seed))
    return out


def table_s4():
    rep = Report('Table S4')
    row = 0
    for label, n, per_seed in high_density():
        for gains, joint in per_seed:
            row += 1
            rep.row(row, [str(n)] + [num(g, sign=True) for g in gains] + ['%d/%d' % (joint, n)], first_column=2)
    return [rep]


def table_s32():
    rep = Report('Table S32')
    for row, (label, n, per_seed) in enumerate(high_density(), 1):
        rep.row(row, [str(n)] + [pm([g[k] for g, _ in per_seed], sign=True) for k in range(4)])
    return [rep]


def raw_refined():
    """Per domain and variant: common-success maps of the variant (all three seeds), the number of
    paths changed by the refinement and the Raw and Refined means for every seed."""
    refined, base = runs('refined')
    raw, _ = runs('raw')
    out = []
    for source, short in SOURCES:
        maps = data.maps_of(base['BCD'], source)
        for name, _ in VARIANTS:
            common = common_set(maps, [refined[(name, s)] for s in SEEDS])
            per_seed = []
            for s in SEEDS:
                a, b = raw[(name, s)], refined[(name, s)]
                changed = sum(1 for m in common if abs(a[m].raw_T - b[m].T) > 1e-9 or abs(a[m].raw_L - b[m].L) > 1e-9)
                per_seed.append({'changed': changed, 'raw_T': mean(a[m].raw_T for m in common),
                                 'T': mean(b[m].T for m in common), 'raw_L': mean(a[m].raw_L for m in common),
                                 'L': mean(b[m].L for m in common)})
            out.append((short, name, len(common), per_seed))
    return out


def table_s6():
    rep = Report('Table S6')
    row = 0
    for short, name, n, per_seed in raw_refined():
        for v in per_seed:
            row += 1
            rep.row(row, ['%d/%d' % (v['changed'], n), num(100 * (v['raw_T'] - v['T']) / v['raw_T']),
                          num(100 * (v['raw_L'] - v['L']) / v['raw_L'])], first_column=3)
    return [rep]


def table_s46():
    rep = Report('Table S46')
    for row, (short, name, n, per_seed) in enumerate(raw_refined(), 1):
        rep.row(row, [str(n), ' / '.join(str(v['changed']) for v in per_seed)]
                + [pm([v[k] for v in per_seed]) for k in ('raw_T', 'T', 'raw_L', 'L')], first_column=2)
    return [rep]


TABLES = {'Table S1': table_s1, 'Table S2': table_s2, 'Table S3': table_s3, 'Table S4': table_s4,
          'Table S6': table_s6, 'Table S32': table_s32, 'Table S38': table_s38, 'Table S42': table_s42,
          'Table S46': table_s46}
