"""Rule-based selectors under the progress constraints compared with the learned policies.

Tables S5 and S45 of the Supplementary Materials.

Inputs
    results/fixed_selectors/rule_per_map.csv.gz          Random, Priority-Greedy and keep-heading rules
    results/ratio_rule_controls/refined_per_run.csv.gz   ratio rule
    Strict and Relaxed (B = 6) policies as in three_seed.py
"""
from . import data
from .common import Report, SEEDS, mean, num, read_csv
from .three_seed import pm

SOURCES = (('synthetic', 'Syn.'), ('osm', 'OSM'))


class Rule(object):
    __slots__ = ('ok', 'T', 'L')

    def __init__(self, ok, T, L):
        self.ok, self.T, self.L = ok, T, L


_RULES = {}


def rule_runs(mask, policy, source):
    """{map_id: Rule} of one rule on one Test set under the Strict or Relaxed mask (Refined)."""
    if not _RULES:
        for r in read_csv('results/fixed_selectors/rule_per_map.csv.gz'):
            if r['stage'] == 'refined' and r['split'] == 'test':
                ok = r['is_success'] in ('1', '1.0', 'True')
                _RULES.setdefault((r['mask_family'], r['policy'], r['source']), {})[r['map_id']] = Rule(
                    ok, float(r['T_sec']) if ok else float(r['Tdagger_sec']), float(r['Lw_sec']) if ok else float(r['Ltilde_sec']))
        for r in read_csv('results/ratio_rule_controls/refined_per_run.csv.gz'):
            if r['split'] == 'test':
                ok = r['is_success'] in ('1', '1.0', 'True')
                _RULES.setdefault((r['mask_family'], 'ratio', r['source']), {})[r['map_id']] = Rule(
                    ok, float(r['T_sec']) if ok else float(r['Tdagger_sec']), float(r['Lw_sec']) if ok else float(r['Ltilde_sec']))
    return _RULES[(mask, policy, source)]


def table_s45a():
    rep = Report('Table S45', 0)
    rows = (('original_random', 1), ('original_priority_greedy', 2), ('straight', 4), ('ratio', 5))
    for policy, row in rows:
        cells = []
        for source, _ in SOURCES:
            runs = rule_runs('strict', policy, source)
            assert all(r.ok for r in runs.values())
            cells += [num(mean(r.T for r in runs.values())), num(mean(r.L for r in runs.values()))]
        rep.row(row, cells)
    cells = []
    for source, _ in SOURCES:
        per_seed = []
        for s in SEEDS:
            runs = data.ppo_test(0, s)
            maps = data.maps_of(runs, source)
            per_seed.append((mean(runs[m].T for m in maps), mean(runs[m].L for m in maps)))
        cells += [pm([v[0] for v in per_seed]), pm([v[1] for v in per_seed])]
    rep.row(3, cells)
    return rep


def table_s45b():
    rep = Report('Table S45', 1)
    for policy, row in (('original_random', 1), ('original_priority_greedy', 2), ('ratio', 4)):
        rep.row(row, [num(100 * mean(float(r.ok) for r in rule_runs('relaxed', policy, source).values()))
                      for source, _ in SOURCES])
    cells = []
    for source, _ in SOURCES:
        rates = []
        for s in SEEDS:
            runs = data.ppo_test(6, s)
            maps = data.maps_of(runs, source)
            rates.append(100 * mean(float(runs[m].ok) for m in maps))
        cells.append(pm(rates))
    rep.row(3, cells)
    return rep


CONTROLS = (('original_random', 'Random'), ('original_priority_greedy', 'Priority-Greedy'), ('ratio', 'Ratio'))


def relaxed_common():
    """Per control and domain: the common-success maps of the control and of the three Relaxed
    policies, the control means and the seed-wise PPO means and joint-dominance counts."""
    out = []
    ppo = {s: data.ppo_test(6, s) for s in SEEDS}
    for policy, label in CONTROLS:
        for source, short in SOURCES:
            control = rule_runs('relaxed', policy, source)
            maps = data.maps_of(ppo[8], source)
            common = [m for m in maps if control[m].ok and all(ppo[s][m].ok for s in SEEDS)]
            per_seed = [(mean(ppo[s][m].T for m in common), mean(ppo[s][m].L for m in common),
                         sum(1 for m in common if ppo[s][m].T < control[m].T and ppo[s][m].L < control[m].L))
                        for s in SEEDS]
            out.append((label, short, len(common), mean(control[m].T for m in common),
                        mean(control[m].L for m in common), per_seed))
    return out


def table_s45c():
    rep = Report('Table S45', 2)
    for row, (label, short, n, cT, cL, per_seed) in enumerate(relaxed_common(), 1):
        rep.row(row, [str(n), num(cT), pm([v[0] for v in per_seed]), num(cL), pm([v[1] for v in per_seed]),
                      pm([100.0 * v[2] / n for v in per_seed])], first_column=2)
    return rep


def table_s45():
    return [table_s45a(), table_s45b(), table_s45c()]


def table_s5():
    rep = Report('Table S5')
    row = 0
    for label, short, n, cT, cL, per_seed in relaxed_common():
        if label == 'Ratio':                 # the seed-wise table lists Random and Priority-Greedy
            continue
        for T, L, joint in per_seed:
            row += 1
            rep.row(row, [str(n), num(T), num(L), '%d/%d' % (joint, n)], first_column=3)
    return [rep]


TABLES = {'Table S5': table_s5, 'Table S45': table_s45}
