"""Values plotted in the figures.

Figure 2 (recorded flights), Figure 3 (family selected most often under Condition C), Figure 4
(mean T and L_w of the selected routes at five values of lambda), Figure S2 (three-seed results
relative to BCD), Figure S3 (Validation results at nine checkpoints) and Figure S4 (candidate
routes and selections on five maps). Figures 1, S1 and S5 are schematic drawings or maps and have
no computed values.

Every function returns (header, rows, statements): the plotted values as a table and the
statements of the captions and of the text that can be checked against them.
"""
from . import flight, routes, selection, three_seed
from .common import SEEDS, interval, mean, paired_bootstrap, read_csv, sd

FAMILY_COLORS = {'BCD': '#257de0', 'WLG': '#00b894', 'Zigzag': '#f2a600', 'Strict': '#008a17', 'Relaxed': '#ec4647'}


# ---------------------------------------------------------------- Figure 2

def figure_2():
    """The four panels: recorded positions of the executions and the cumulative execution time."""
    header = ['panel', 'domain', 'route', 'trajectory_file', 'samples', 'T_exec_s']
    rows = []
    wanted = (('a', 'synthetic', 'Strict', 'refined'), ('b', 'synthetic', 'Relaxed', 'refined'),
              ('c', 'osm', 'Strict', 'refined'), ('d', 'osm', 'Relaxed', 'refined'))
    by_route = {(e[1], e[2], e[3]): e[4] for e in flight.executions()[:9]}
    for panel, domain, method, stage in wanted:
        sections = by_route[(domain, method, stage)]
        name = 'data/flight_logs/routes/%s_%s_%s_%s.csv' % (domain, method.lower(), stage, '-'.join(s['run_id'] for s in sections))
        rows.append([panel, domain, '%s-%s' % (method, stage.capitalize()), name, len(flight.samples(sections)),
                     '%.1f' % flight.execution_time(sections)])
    return header, rows, []


# ---------------------------------------------------------------- Figure 3

def figure_3():
    """Family selected on the largest share of the 30 map-seed pairs of every pattern-tier combination."""
    runs, info = selection.load_inputs('replication')
    maps = sorted(info)
    _, chosen = selection.conditions(runs, maps, 0.5, selection.fixed_configuration(0.5))
    counts = {}
    for m, names in zip(maps, chosen['C']):
        cell = counts.setdefault(info[m], dict.fromkeys(selection.FAMILY_ORDER, 0))
        for name in names:
            cell[selection.family_of(name)] += 1
    header = ['spatial_family', 'pattern', 'tier', 'most_frequent_family', 'share_percent', 'pairs'] + list(selection.FAMILY_ORDER)
    rows, top, split = [], dict.fromkeys(selection.FAMILY_ORDER, 0), []
    for family, patterns in selection.PATTERN_FAMILIES:
        for pattern in patterns:
            for tier in selection.TIERS:
                cell = counts[(pattern, tier)]
                total = sum(cell.values())
                best = max(cell.values())
                first = [f for f in selection.FAMILY_ORDER if cell[f] == best]
                if len(first) > 1:
                    split.append('%s %s (%s)' % (pattern, tier, ' = '.join(first)))
                else:
                    top[first[0]] += 1
                rows.append([family, pattern, tier, ' / '.join(first), '%.1f' % (100.0 * best / total), total]
                            + [cell[f] for f in selection.FAMILY_ORDER])
    statements = ['combinations by most frequently selected family: ' + ', '.join('%s %d' % (f, top[f]) for f in selection.FAMILY_ORDER)
                  + '; two families selected equally often in %d: %s' % (len(split), '; '.join(split))]
    return header, rows, statements


# ---------------------------------------------------------------- Figure 4

def figure_4():
    """Mean completion time and mean weighted first-visit latency of the routes selected under
    Conditions B and C at the five values of lambda (Table S54), with the changes between
    lambda = 0, 0.5 and 1 and the numbers of maps on which the selected (T, L_w) pair changes."""
    runs, info = selection.load_inputs('replication')
    maps = sorted(info)
    strata = [info[m] for m in maps]
    chosen = selection.lambda_selections(runs, maps)
    means = {lam: (b, selection.seed_mean(c)) for lam, (b, c) in chosen.items()}
    header = ['condition', 'lambda', 'mean_T_s', 'mean_Lw_s']
    rows = []
    for k, condition in enumerate(('B', 'C')):
        for lam in selection.LAMBDAS:
            values = means[lam][k]
            rows.append([condition, '%g' % lam, '%.2f' % mean(v[0] for v in values), '%.2f' % mean(v[1] for v in values)])

    def differs(x, y):
        return abs(x[0] - y[0]) > selection.TOLERANCE or abs(x[1] - y[1]) > selection.TOLERANCE
    statements = []
    for low, high in ((0.0, 0.5), (0.5, 1.0)):
        for k, condition in enumerate(('B', 'C')):
            first, second = means[low][k], means[high][k]
            d_t = paired_bootstrap([y[0] - x[0] for x, y in zip(first, second)], strata)
            d_l = paired_bootstrap([y[1] - x[1] for x, y in zip(first, second)], strata)
            statements.append('Condition %s, lambda %g to %g: T %s s, L_w %s s' % (condition, low, high, interval(*d_t), interval(*d_l)))
    for lam in selection.LAMBDAS[1:]:
        changed_b = sum(1 for x, y in zip(chosen[0.0][0], chosen[lam][0]) if differs(x, y))
        changed_c = sum(1 for xs, ys in zip(chosen[0.0][1], chosen[lam][1]) for x, y in zip(xs, ys) if differs(x, y))
        statements.append('selected (T, L_w) pair at lambda = %g differs from that at lambda = 0: Condition B on %d of %d maps, '
                          'Condition C on %s of %s map-seed pairs'
                          % (lam, changed_b, len(maps), format(changed_c, ','), format(len(maps) * len(SEEDS), ',')))
    return header, rows, statements


# ---------------------------------------------------------------- Figure S2

def figure_s2():
    """T and L_w of the Strict and Relaxed policies and of WLG relative to BCD, in percent, on the
    fixed common-success sets of Table S42."""
    res = three_seed.overall()
    header = ['domain', 'n_maps', 'planner', 'seed', 'T_relative_to_BCD_percent', 'Lw_relative_to_BCD_percent']
    rows, statements = [], []
    for source, _ in three_seed.SOURCES:
        n = len(res[source]['common'])
        bcd = res[source]['base']['BCD'][1]
        statements.append('%s: n = %d' % (source, n))

        def relative(values):
            return [100.0 * (values[k] - bcd[k]) / bcd[k] for k in (0, 1)]
        for name, _ in three_seed.VARIANTS:
            per_seed = [relative(res[source]['ppo'][(name, s)][1]) for s in SEEDS]
            for s, v in zip(SEEDS, per_seed):
                rows.append([source, n, name, s, '%.4f' % v[0], '%.4f' % v[1]])
            rows.append([source, n, name, 'mean', '%.4f' % mean(v[0] for v in per_seed), '%.4f' % mean(v[1] for v in per_seed)])
            rows.append([source, n, name, 'SD', '%.4f' % sd([v[0] for v in per_seed]), '%.4f' % sd([v[1] for v in per_seed])])
        wlg = relative(res[source]['base']['WLG'][1])
        rows.append([source, n, 'WLG', '', '%.4f' % wlg[0], '%.4f' % wlg[1]])
        rows.append([source, n, 'BCD', '', '0.0000', '0.0000'])
    return header, rows, statements


# ---------------------------------------------------------------- Figure S3

CHECKPOINTS = (('imported_old_1M_20M', '%02dM', (1, 5, 10, 15, 20)),
               ('validation_new', 'step_%d', (25001984, 30007296, 35004416, 40001536)))


def checkpoint_runs():
    """{(variant, millions of interactions): {map: (completed, T, L_w)}} for the seed-42 runs."""
    out = {}
    for variant in ('strict_b05', 'relaxed_b05'):
        for folder, pattern, steps in CHECKPOINTS:
            for step in steps:
                rel = 'results/checkpoint_validation_seed42/%s/%s/%s/per_map.csv' % (folder, variant, pattern % step)
                rows = read_csv(rel)
                key = 'map_id' if 'map_id' in rows[0] else 'map_name'
                done = 'is_success' if 'is_success' in rows[0] else 'success'
                out[(variant, step if step < 100 else int(round(step / 1e6)))] = {
                    r[key].replace('\\\\', '/').split('/')[-1]: (r[done] in ('1', '1.0', 'True', 'true'),
                                                              r['mission_time_sec'], r['priority_weighted_first_visit_latency_sec'])
                    for r in rows}
    return out


def figure_s3():
    runs = checkpoint_runs()
    maps = sorted(next(iter(runs.values())))
    common = [m for m in maps if all(m in r and r[m][0] for r in runs.values())]
    header = ['variant', 'interactions_million', 'maps', 'success_percent', 'common_maps', 'T_s', 'Lw_s']
    rows = []
    for (variant, step), r in sorted(runs.items(), key=lambda kv: (kv[0][0] != 'strict_b05', kv[0][1])):
        rows.append(['Strict' if variant.startswith('strict') else 'Relaxed', step, len(r),
                     '%.2f' % (100.0 * sum(1 for v in r.values() if v[0]) / len(r)), len(common),
                     '%.2f' % mean(float(r[m][1]) for m in common), '%.2f' % mean(float(r[m][2]) for m in common)])
    return header, rows, ['%d Validation maps; %d completed by both variants at all nine checkpoints' % (len(maps), len(common))]


# ---------------------------------------------------------------- Figure S4

PANELS = (('a', 'test', 'synthetic', flight.MAPS['synthetic'][1]),
          ('b', 'test', 'osm', flight.MAPS['osm'][1]),
          ('c', 'replication', 'synthetic', 'uniform_random_tier1_000'),
          ('d', 'replication', 'synthetic', 'uniform_random_tier3_000'),
          ('e', 'replication', 'synthetic', 'uniform_random_tier5_000'))
POOL = selection.NON_LEARNING + selection.learned(42)


def panel_runs(split, domain, key):
    """{candidate: Run} of the seed-42 candidate pool on one map."""
    from . import motion
    out = {}
    if split == 'test':
        groups = ['01_test_refined/test/%s/%s' % (domain, g) for g in ('classical', 'sweep16', 'main_ppo', 'B124_ppo')]
    else:
        groups = [motion.CONFIRMATION + g for g in ('classical', 'sweep16', 'main_ppo', 'B124_ppo')]
    for group in groups:
        for r in routes.read(group, lambda r: r['stage'] == 'Refined' and key in r['map_id']):
            name = motion.candidate_name(r['method'], r['train_seed'], r['rule_run_seed'])
            if name in POOL:
                out[name] = selection.Run(r['is_success'] == '1', float(r['Tdagger_sec']), float(r['Ltilde_sec']))
                map_id = r['map_id']
    assert len(out) == len(POOL), (key, len(out))
    return out, map_id


def figure_s4(steps=1000):
    header = ['panel', 'map', 'candidate', 'family', 'completed', 'T_s', 'Lw_s', 'selected_from_lambda', 'selected_to_lambda']
    rows, statements = [], []
    for panel, split, domain, key in PANELS:
        runs, map_id = panel_runs(split, domain, key)
        named = {name: {map_id: run} for name, run in runs.items()}
        picks = [selection.select(named, POOL, map_id, k / float(steps))[0] for k in range(steps + 1)]
        ranges, changes = {}, []
        for k, name in enumerate(picks):
            lo, hi = ranges.get(name, (k, k))
            ranges[name] = (min(lo, k), max(hi, k))
            if k and name != picks[k - 1]:
                a, b = runs[picks[k - 1]], runs[name]
                changes.append('%s to %s at lambda = %.3f' % (picks[k - 1], name, (a.T - b.T) / ((a.T - b.T) - (a.L - b.L))))
        for name in POOL:
            run = runs[name]
            lo, hi = ranges.get(name, ('', ''))
            rows.append([panel, map_id, name, selection.family_of(name), int(run.ok), '%.2f' % run.T, '%.2f' % run.L,
                         '' if lo == '' else '%.3f' % (lo / float(steps)), '' if hi == '' else '%.3f' % (hi / float(steps))])
        statements.append('(%s) %d of %d candidates completed; selected: %s' % (
            panel, sum(1 for r in runs.values() if r.ok), len(POOL),
            ', '.join(dict.fromkeys(picks)) + ('; ' + '; '.join(changes) if changes else ' for every lambda')))
    return header, rows, statements


FIGURES = {'Figure 2': figure_2, 'Figure 3': figure_3, 'Figure 4': figure_4, 'Figure S2': figure_s2, 'Figure S3': figure_s3,
           'Figure S4': figure_s4}
