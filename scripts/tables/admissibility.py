"""Admissibility of the stored BCD and WLG routes under the progress constraints.

Tables S7, S12 and S13 of the Supplementary Materials.

Inputs
    results/baseline_admissibility/mapwise_mask_compatibility.csv.gz
        replay of every stored BCD and WLG action sequence of the Test sets: number of actions
        outside the Strict set, minimum detour budget B_min and admissibility for B = 0, 1, 2, 4, 6.
    Relaxed (B = 6) policies as in three_seed.py
"""
from . import data
from .common import Report, SEEDS, mean, num, percentile, read_csv
from .three_seed import pm

_ROWS = None


def replay(stage='refined'):
    global _ROWS
    if _ROWS is None:
        _ROWS = read_csv('results/baseline_admissibility/mapwise_mask_compatibility.csv.gz')
    return [r for r in _ROWS if r['stage'] == stage]


def yes(text):
    return text in ('1', '1.0', 'True', 'true')


def table_s12():
    rep = Report('Table S12')
    row = 0
    for source in ('synthetic', 'osm'):
        for method in ('BCD', 'WLG'):
            row += 1
            rows = [r for r in replay() if r['source'] == source and r['method'] == method]
            n = len(rows)
            strict = sum(1 for r in rows if yes(r['strict_compatible']))
            b6 = sum(1 for r in rows if yes(r['relaxed_B6_compatible']))
            outside = 100.0 * sum(float(r['strict_violation_steps']) for r in rows) / sum(float(r['steps']) for r in rows)
            b_min = [float(r['B_min']) for r in rows]
            rep.row(row, ['%d/%d (%s%%)' % (strict, n, num(100.0 * strict / n)), num(outside),
                          '%d/%d (%s%%)' % (b6, n, num(100.0 * b6 / n)), num(percentile(b_min, 50), 0),
                          num(percentile(b_min, 90), 0)], first_column=2)
    return [rep]


def groups():
    """Tier 4 and Tier 5 maps split by whether the stored Refined BCD route is admissible at B = 6,
    with the seed-wise paired Relaxed - BCD differences."""
    admissible = {r['map_id']: yes(r['relaxed_B6_compatible']) for r in replay()
                  if r['method'] == 'BCD' and r['source'] == 'synthetic'}
    bcd = data.classical_test('BCD')
    relaxed = {s: data.ppo_test(6, s) for s in SEEDS}
    out = []
    for tier in ('tier_4', 'tier_5'):
        for flag in (True, False):
            maps = [m for m in sorted(admissible) if bcd[m].tier == tier and admissible[m] == flag
                    and bcd[m].ok and all(relaxed[s][m].ok for s in SEEDS)]
            per_seed = []
            for s in SEEDS:
                r = relaxed[s]
                per_seed.append((mean(r[m].T - bcd[m].T for m in maps), mean(r[m].L - bcd[m].L for m in maps),
                                 sum(1 for m in maps if bcd[m].T < r[m].T and bcd[m].L < r[m].L),
                                 sum(1 for m in maps if r[m].T < bcd[m].T and r[m].L < bcd[m].L)))
            out.append((len(maps), per_seed))
    return out


def table_s13():
    rep = Report('Table S13')
    for row, (n, per_seed) in enumerate(groups(), 1):
        rep.row(row, [str(n), pm([v[0] for v in per_seed], sign=True), pm([v[1] for v in per_seed], sign=True)],
                first_column=2)
    return [rep]


def table_s7():
    rep = Report('Table S7')
    row = 0
    for n, per_seed in groups():
        for dT, dL, bcd_wins, relaxed_wins in per_seed:
            row += 1
            rep.row(row, [str(n), num(dT, sign=True), num(dL, sign=True), str(bcd_wins), str(relaxed_wins)],
                    first_column=3)
    return [rep]


TABLES = {'Table S7': table_s7, 'Table S12': table_s12, 'Table S13': table_s13}
