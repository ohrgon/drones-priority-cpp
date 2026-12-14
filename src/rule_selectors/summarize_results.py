"""Same-mask selector reports, retaining failures and separating Raw/Refined.

Public API: summarize(rows, ppo_rows, out, completed, bootstrap=False,
                      historical_rows=None).
Historical controls must have distinct policy names, for example
historical_random and historical_priority_greedy, and one rule_run_seed.
No inference of dataset split from map_id prefixes is permitted.
"""
from collections import defaultdict
import csv
import math
from pathlib import Path

import numpy as np

CORE = ('Tdagger_sec', 'Ltilde_sec', 'Jdagger_sec')
ALL_METRICS = ('is_success', 'coverage_pct') + CORE
GROUP = ('mask_family', 'stage', 'split', 'source')
REPEATS = {'random': 3, 'straight_rand': 3}
ANALYSES = {'strict': {'straight': 'primary', 'random': 'diagnostic'},
            'relaxed': {'priority_visited': 'primary', 'unvisited_first_heading': 'secondary'}}
DEFAULT_MAP_COUNTS = {('validation', 'synthetic'): 180,
                      ('test', 'synthetic'): 720, ('test', 'osm'): 500}
BOOT_REPS = 20000
BOOT_SEED = 20261130
TIE_TOL = 1e-6


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _number(value):
    if isinstance(value, str) and value.lower() in ('true', 'false'):
        return float(value.lower() == 'true')
    return float(value)


def _normal(row):
    r = dict(row)
    for key in GROUP:
        _require(key in r, 'Missing grouping field: ' + key)
        r[key] = str(r[key]).strip().lower()
    _require(r['mask_family'] in ('strict', 'relaxed'), 'Unknown mask family.')
    _require(r['stage'] in ('raw', 'refined'), 'Unknown path stage.')
    _require(r['split'] in ('test', 'validation'), 'Unknown dataset split.')
    _require(r['source'] in ('synthetic', 'osm'), 'Unknown domain source.')
    for key in ('map_id', 'map_sha256', 'initial_pair_id'):
        _require(key in r and str(r[key]), 'Missing map identity field: ' + key)
        r[key] = str(r[key])
    for key in ALL_METRICS:
        _require(key in r, 'Missing all-map metric: ' + key)
        r[key] = _number(r[key])
        _require(math.isfinite(r[key]), 'Nonfinite all-map metric: ' + key)
    _require(r['is_success'] in (0.0, 1.0), 'Individual run success must be binary.')
    _require(0 <= r['coverage_pct'] <= 100 + 1e-8, 'Coverage must be a percentage.')
    _require(abs(r['Jdagger_sec'] - .5 * (r['Tdagger_sec'] + r['Ltilde_sec'])) <= 1e-5,
             'Jdagger differs from the fixed beta=0.5 reporting objective.')
    if r['is_success'] == 1:
        for raw, cap in (('T_sec', 'Tdagger_sec'), ('Lw_sec', 'Ltilde_sec')):
            value = _number(r.get(raw, r[cap]))
            _require(math.isfinite(value), 'Complete route has a nonfinite time.')
            _require(abs(value - r[cap]) <= 1e-5, 'Complete-route capped metric differs.')
            r[raw] = value
    else:
        r['T_sec'] = r['Lw_sec'] = float('nan')
    return r


def _write(path, rows):
    """Atomic CSV replacement; union columns permit explicit zero-common rows."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(k for r in rows for k in r))
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        if columns:
            writer.writeheader()
            writer.writerows(rows)
    temp.replace(path)


def _phase(family, split, source):
    suffix = 'validation' if split == 'validation' else source + '_test'
    return family + '_' + suffix


def _sample_sd(values):
    return float(np.std(values, ddof=1)) if len(values) > 1 else float('nan')


def _bootstrap(rr, fields, reps, seed):
    """Paired map bootstrap, retaining stratum sizes and fixed model averaging."""
    rr = sorted(rr, key=lambda r: r['map_id'])
    arr = np.array([[r[f] for f in fields] for r in rr], dtype=float)
    strata = defaultdict(list)
    source = rr[0]['source']
    for i, r in enumerate(rr):
        key = (str(r['pattern']), str(r['tier'])) if source == 'synthetic' else ('all', 'all')
        strata[key].append(i)
    rng = np.random.default_rng(seed)
    boot = np.zeros((reps, len(fields)))
    for key, ids in sorted(strata.items()):
        ids = np.array(ids)
        # Keep per-stratum draw order compatible with the earlier independent audit.
        take = rng.integers(0, len(ids), size=(reps, len(ids)))
        for start in range(0, reps, 1000):
            boot[start:start + 1000] += arr[ids[take[start:start + 1000]]].sum(axis=1)
    boot /= len(rr)
    lo, hi = np.quantile(boot, [.025, .975], axis=0)
    return len(strata), lo, hi


def summarize(rows, ppo_rows, out, completed, bootstrap=False, historical_rows=None,
              *, expected_map_counts=None, bootstrap_reps=BOOT_REPS,
              bootstrap_seed=BOOT_SEED):
    """Report full data available so far. Partial domains get no inferential CI.

    Rows are individual rule repetitions and PPO references are individual training
    seeds. Failures require finite Tdagger/Ltilde/Jdagger values from the evaluator;
    this module never substitutes success-only means or invents failure penalties.
    Optional map counts/reps exist for exception tests; production uses defaults.
    """
    out = Path(out)
    expected_map_counts = expected_map_counts or DEFAULT_MAP_COUNTS
    completed = {str(c).lower() for c in completed}
    pref = defaultdict(dict)
    reference_map_sets = defaultdict(set)
    for original in ppo_rows:
        r = _normal(original)
        seed = int(r['train_seed'])
        key = tuple(r[k] for k in GROUP) + (r['map_id'],)
        _require(seed not in pref[key], 'Duplicate PPO reference seed for a map/stage.')
        pref[key][seed] = r
        reference_map_sets[key[:4]].add(r['map_id'])
    for key, models in pref.items():
        expected_seeds = {8, 77} if key[2] == 'validation' else {8, 42, 77}
        _require(set(models) == expected_seeds,
                 'PPO training-seed reference mismatch: ' + str(key))
        first = next(iter(models.values()))
        _require(all((p['map_sha256'], p['initial_pair_id']) ==
                     (first['map_sha256'], first['initial_pair_id'])
                     for p in models.values()), 'PPO references differ in initial identity.')

    grouped = defaultdict(list)
    for original in list(rows) + list(historical_rows or []):
        r = _normal(original)
        r['rule_run_seed'] = int(r['rule_run_seed'])
        _require('policy' in r and r['policy'], 'Missing policy name.')
        key = tuple(r[k] for k in GROUP) + (r['map_id'], r['policy'])
        grouped[key].append(r)
    per_map = []
    paired = []
    for key, rr in sorted(grouped.items()):
        policy = key[-1]
        expected_runs = REPEATS.get(policy, 1)
        _require(len({r['rule_run_seed'] for r in rr}) == len(rr),
                 'Duplicate selector repetition: ' + str(key))
        _require(len(rr) <= expected_runs, 'Too many selector repetitions: ' + str(key))
        if len(rr) != expected_runs:
            continue
        first = rr[0]
        _require(all((r['map_sha256'], r['initial_pair_id']) ==
                     (first['map_sha256'], first['initial_pair_id']) for r in rr),
                 'Selector repetitions differ in initial identity.')
        refkey = key[:5]
        _require(refkey in pref, 'No PPO reference for selector map/stage: ' + str(refkey))
        models = pref[refkey]
        _require(all((p['map_sha256'], p['initial_pair_id']) ==
                     (first['map_sha256'], first['initial_pair_id']) for p in models.values()),
                 'Selector and PPO map/initial identity differ.')
        q = {k: first.get(k, '') for k in GROUP +
             ('map_id', 'map_sha256', 'initial_pair_id', 'pattern', 'tier')}
        q.update(policy=policy, n_rule_repetitions=expected_runs,
                 rule_run_seeds=';'.join(str(r['rule_run_seed']) for r in sorted(rr, key=lambda x: x['rule_run_seed'])))
        q.update({m: float(np.mean([r[m] for r in rr])) for m in ALL_METRICS})
        q['all_rule_repetitions_succeeded'] = all(r['is_success'] == 1 for r in rr)
        q['all_ppo_seeds_succeeded'] = all(r['is_success'] == 1 for r in models.values())
        q['common_success'] = q['all_rule_repetitions_succeeded'] and q['all_ppo_seeds_succeeded']
        for metric in ('T_sec', 'Lw_sec'):
            q[metric] = float(np.mean([r[metric] for r in rr])) if q['all_rule_repetitions_succeeded'] else float('nan')
        per_map.append(q)
        p = dict(q, ppo_training_seeds=';'.join(str(s) for s in sorted(models)), n_ppo_models=len(models))
        for metric in ALL_METRICS:
            p['ppo_' + metric] = float(np.mean([r[metric] for r in models.values()]))
            p['delta_' + metric] = p[metric] - p['ppo_' + metric]
        paired.append(p)

    _write(out / 'rule_per_map.csv', per_map)
    _write(out / 'same_mask_comparison_per_map.csv', paired)
    grouped = defaultdict(list)
    for r in paired:
        grouped[tuple(r[k] for k in GROUP) + (r['policy'],)].append(r)
    aggregates, comparisons, intervals, common_rows = [], [], [], []
    table18a, table18b, table18c, seed_rows = [], [], [], []
    for key, rr in sorted(grouped.items()):
        family, stage, split, source, policy = key
        n_expected = expected_map_counts[(split, source)]
        expected_ids = reference_map_sets[key[:4]]
        actual_ids = {r['map_id'] for r in rr}
        full = len(rr) == n_expected and len(expected_ids) == n_expected and actual_ids == expected_ids
        base = dict(zip(GROUP + ('policy',), key))
        base.update(n_maps=len(rr), expected_maps=n_expected, full_domain=full,
                    n_rule_repetitions=rr[0]['n_rule_repetitions'],
                    n_ppo_models=rr[0]['n_ppo_models'], ppo_training_seeds=rr[0]['ppo_training_seeds'])
        agg = dict(base)
        for metric in ALL_METRICS:
            agg[metric + '_mean'] = float(np.mean([r[metric] for r in rr]))
            agg['ppo_' + metric + '_mean'] = float(np.mean([r['ppo_' + metric] for r in rr]))
        agg['completed_map_repetitions'] = int(round(sum(r['is_success'] * r['n_rule_repetitions'] for r in rr)))
        agg['n_map_repetitions'] = sum(r['n_rule_repetitions'] for r in rr)
        agg['all_repetitions_complete_maps'] = sum(r['all_rule_repetitions_succeeded'] for r in rr)
        aggregates.append(agg)
        for metric in ALL_METRICS:
            baseline = agg['ppo_' + metric + '_mean']
            delta = agg[metric + '_mean'] - baseline
            comparisons.append(dict(base, metric=metric, rule_mean=agg[metric + '_mean'],
                                    ppo_mean=baseline, delta_rule_minus_ppo=delta,
                                    relative_delta_pct=(100 * delta / baseline if baseline else float('nan'))))

        seeds = sorted(pref[key[:4] + (rr[0]['map_id'],)])
        per_seed = []
        for seed in seeds:
            ps = [pref[key[:4] + (r['map_id'],)][seed] for r in rr]
            item = dict(base, train_seed=seed, map_scope='all_observed_maps',
                        completed_maps=sum(p['is_success'] for p in ps))
            item.update({m + '_mean': float(np.mean([p[m] for p in ps])) for m in ALL_METRICS})
            seed_rows.append(item)
            per_seed.append(item)
        if family == 'relaxed' and stage == 'refined' and split == 'test':
            table18b.append(dict(base,
                control_success_pct=100 * agg['is_success_mean'],
                control_complete_map_repetitions=agg['completed_map_repetitions'],
                control_map_repetitions=agg['n_map_repetitions'],
                ppo_success_pct_mean=100 * agg['ppo_is_success_mean'],
                ppo_success_pct_sd=100 * _sample_sd([p['is_success_mean'] for p in per_seed]),
                ppo_complete_counts=';'.join(str(int(p['completed_maps'])) for p in per_seed),
                aggregation='all observed maps; PPO SD across fixed training seeds; partial rows explicitly flagged'))

        common = [r for r in rr if r['common_success']]
        result = dict(base, common_n=len(common),
                      common_set_definition='all selector repetitions and all PPO training seeds succeeded',
                      comparison_scope='common success only; consult all-map failure-inclusive comparison')
        if common:
            controls_t = np.array([r['T_sec'] for r in common])
            controls_l = np.array([r['Lw_sec'] for r in common])
            controls_j = .5 * (controls_t + controls_l)
            seed_metrics = []
            for seed in seeds:
                ps = [pref[key[:4] + (r['map_id'],)][seed] for r in common]
                pt = np.array([p['T_sec'] for p in ps]); pl = np.array([p['Lw_sec'] for p in ps])
                item = dict(base, train_seed=seed, map_scope='control_specific_common_success',
                            common_n=len(common), T_sec_mean=float(pt.mean()), Lw_sec_mean=float(pl.mean()),
                            J_sec_mean=float(.5 * (pt.mean() + pl.mean())),
                            ppo_joint_dominance_count=int(np.sum((pt < controls_t - TIE_TOL) & (pl < controls_l - TIE_TOL))))
                item['ppo_joint_dominance_pct'] = 100 * item['ppo_joint_dominance_count'] / len(common)
                seed_rows.append(item); seed_metrics.append(item)
            for metric, control in (('T_sec', controls_t), ('Lw_sec', controls_l), ('J_sec', controls_j)):
                result['control_' + metric] = float(control.mean())
                seed_means = [x[metric + '_mean'] for x in seed_metrics]
                result['ppo_' + metric + '_mean'] = float(np.mean(seed_means))
                result['ppo_' + metric + '_sd'] = _sample_sd(seed_means)
                result['delta_control_minus_ppo_' + metric] = float(control.mean() - np.mean(seed_means))
            result['ppo_joint_dominance_pct_mean'] = float(np.mean([x['ppo_joint_dominance_pct'] for x in seed_metrics]))
            result['ppo_joint_dominance_pct_sd'] = _sample_sd([x['ppo_joint_dominance_pct'] for x in seed_metrics])
            result['ppo_joint_dominance_counts'] = ';'.join(str(x['ppo_joint_dominance_count']) for x in seed_metrics)
        common_rows.append(result)
        if split == 'test' and stage == 'refined':
            if family == 'strict':
                table18a.append(dict(result, every_run_completes_full_domain=full and len(common) == n_expected))
            else:
                table18c.append(result)

        if (bootstrap and full and _phase(family, split, source) in completed and
                policy in ANALYSES[family]):
            fields = ['delta_' + m for m in ALL_METRICS]
            n_strata, lo, hi = _bootstrap(rr, fields, bootstrap_reps, bootstrap_seed)
            for j, metric in enumerate(ALL_METRICS):
                intervals.append(dict(base, metric=metric, contrast_role=ANALYSES[family][policy],
                    map_scope='all_maps_failure_inclusive',
                    n_strata=n_strata, delta_rule_minus_ppo=float(np.mean([r['delta_' + metric] for r in rr])),
                    ci95_low=float(lo[j]), ci95_high=float(hi[j]),
                    bootstrap_reps=bootstrap_reps, bootstrap_seed=bootstrap_seed,
                    units=('fraction' if metric == 'is_success' else 'percentage_points' if metric == 'coverage_pct' else 'seconds'),
                    scope='paired map resampling conditional on fixed PPO models and rule repetitions; not training-seed uncertainty; no multiplicity adjustment'))
    _write(out / 'summary.csv', aggregates)
    _write(out / 'same_mask_comparison_summary.csv', comparisons)
    _write(out / 'common_success_comparison.csv', common_rows)
    _write(out / 'ppo_seedwise_comparison.csv', seed_rows)
    _write(out / 'table18a_strict_refined.csv', table18a)
    _write(out / 'table18b_relaxed_success.csv', table18b)
    _write(out / 'table18c_relaxed_refined_common_success.csv', table18c)
    # Periodic reports keep the latest complete-domain CI. End-of-phase reports
    # recompute all completed domains from retained rows, preserving earlier phases.
    if intervals:
        _write(out / 'paired_bootstrap_20000.csv', intervals)
    return {'n_selector_map_groups': len(per_map), 'n_comparison_rows': len(comparisons),
            'n_interval_rows': len(intervals), 'n_full_policy_domains': sum(r['full_domain'] for r in aggregates)}
