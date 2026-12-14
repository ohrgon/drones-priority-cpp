"""Offline planning times.

Tables S8, S25 and S35 of the Supplementary Materials (Table S47 is in selection.py).

Inputs
    results/cpu_timing/analysis/per_pair_analysis.csv
        per model-map pair of the Test sets: medians over three measurements of the Stage 1
        rollout, the Stage 2 refinement with replay verification, their total and the policy
        action selection, and the largest single measurement of the total.
    results/selection_planning_time/candidate_map_medians.csv
        planning time of every candidate on one Confirmation map of each pattern-tier combination.
    results/confirmation_set/evaluation_manifest900.csv   number of mandatory cells of these maps
"""
from . import selection
from .common import Report, SEEDS, mean, num, percentile, read_csv

GROUPS = (('synthetic', 'strict'), ('synthetic', 'relaxed'), ('osm', 'strict'), ('osm', 'relaxed'))


def pairs():
    return read_csv('results/cpu_timing/analysis/per_pair_analysis.csv')


def cells(rows):
    done = [r for r in rows if r['refined_success'] == 'True']

    def column(name):
        return [float(r[name]) for r in done]
    total = column('total_plan_wall_sec_median')
    return ['%s / %s' % (num(len(done), 0), num(len(rows), 0)), num(mean(column('raw_wall_sec_median'))),
            num(mean(column('refine_validate_wall_sec_median'))), num(mean(total)), num(percentile(total, 50)),
            num(percentile(total, 95)), num(max(column('total_plan_wall_sec_max'))),
            num(mean(column('policy_action_only_wall_sec_median')))]


def table_s35():
    rows = pairs()
    rep = Report('Table S35')
    for i, (source, method) in enumerate(GROUPS, 1):
        rep.row(i, cells([r for r in rows if r['source'] == source and r['method'] == method]), first_column=2)
    return [rep]


def table_s8():
    rows = pairs()
    rep = Report('Table S8')
    i = 0
    for source, method in GROUPS:
        for s in SEEDS:
            i += 1
            rep.row(i, cells([r for r in rows if r['source'] == source and r['method'] == method
                              and r['train_seed'] == str(s)]), first_column=3)
    return [rep]


def table_s25():
    times = selection.planning_times()
    maps = sorted(times['BCD'])
    active = {r['map_id']: int(r['active_cells'])
              for r in read_csv('results/confirmation_set/evaluation_manifest900.csv', keep=('map_id', 'active_cells'))}
    rep = Report('Table S25')
    columns = [['BCD'], ['WLG'], ['Strict_seed%d' % s for s in SEEDS]]
    columns += [['Relaxed_B%d_seed%d' % (b, s) for s in SEEDS] for b in selection.BUDGETS]
    for row in range(1, len(rep.rows)):
        low, high = [int(x.replace(',', '')) for x in rep.rows[row][0].replace('–', '-').split('-')]
        group = [m for m in maps if low <= active[m] <= high]
        texts = [str(len(group))]
        for names in columns:
            pooled = [times[n][m] for n in names for m in group]
            texts.append('%s (%s)' % (num(percentile(pooled, 50)), num(max(pooled))))
        rep.row(row, texts)
        found = (min(active[m] for m in group), max(active[m] for m in group))
        if found != (low, high):
            rep.note('row %d: the maps of this group have %d-%d mandatory cells' % (row, found[0], found[1]))
    return [rep]


TABLES = {'Table S8': table_s8, 'Table S25': table_s25, 'Table S35': table_s35}
