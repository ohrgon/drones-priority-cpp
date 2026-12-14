#!/usr/bin/env python3
"""Recompute the values reported for the published policy of the authors' earlier study (reference
[13] of the article) in Section 5.7 and in Note S18 of the Supplementary Materials, and compare
them with the published text.

    python scripts/published_policy.py

The policy was run with its released weights and without further training on the maps of this
study (results/published_policy/, described in the README of that folder). Its Raw routes are the
primary result and its Refined routes a secondary result. On the Synthetic Confirmation set it is
compared with the three-seed mean of Strict PPO and with the keep-heading rule on the same maps;
the intervals are those of the paired bootstrap used by the table scripts. The exit status is the
number of values that differ from the published text.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from tables import data, selection  # noqa: E402
from tables.common import SEEDS, mean, num, paired_bootstrap, read_csv  # noqa: E402

FOLDER = 'results/published_policy/'
TIERS = ('tier_1', 'tier_2', 'tier_3', 'tier_4', 'tier_5')


def published(stage):
    """{'confirmation' | 'synthetic test' | 'osm test': {map_id: row}} of one stage (raw or refined)."""
    out = {}
    keep = ('split', 'source', 'map_id', 'is_success', 'T_sec', 'Lw_sec', 'steps', 'turns')
    if stage == 'refined':
        keep += ('refinement_path_changed',)
    for r in read_csv(FOLDER + stage + '_per_run.csv.gz', keep=keep):
        if r['split'] == 'replication':
            key = 'confirmation'
        elif r['split'] == 'test':
            key = r['source'] + ' test'
        else:
            continue
        out.setdefault(key, {})[r['map_id']] = r
    return out


def scores(rows, maps):
    """Per-map T, L_w and J (lambda = 0.5) in the order of ``maps``."""
    t = [float(rows[m]['T_sec']) for m in maps]
    lw = [float(rows[m]['Lw_sec']) for m in maps]
    return {'T': t, 'L': lw, 'J': [0.5 * (a + b) for a, b in zip(t, lw)]}


def completed(rows):
    return sum(1 for r in rows.values() if r['is_success'] in ('1', '1.0', 'True'))


def strict_moves(maps):
    """Moves and heading-changing moves of the Strict PPO routes on the Confirmation maps (mean over
    the training seeds). The file stores the number of moves; the number of heading-changing moves
    follows from the completion time, which is the sum of the two move times over the moves."""
    names = set('Strict_seed%d' % s for s in SEEDS)
    moves, turns = {}, {}
    for r in read_csv('results/selection_experiment/inputs/normalized_inputs.csv.gz',
                      keep=('split', 'name', 'map_id', 'T', 'steps', 'time_straight_sec', 'time_turn_sec')):
        if r['split'] == 'replication' and r['name'] in names:
            n, ts, tr = float(r['steps']), float(r['time_straight_sec']), float(r['time_turn_sec'])
            moves.setdefault(r['map_id'], []).append(n)
            turns.setdefault(r['map_id'], []).append((float(r['T']) - n * ts) / (tr - ts))
    return mean(mean(moves[m]) for m in maps), mean(mean(turns[m]) for m in maps)


def difference(a, b, strata):
    """'+mean (low, high); relative%' of the paired difference a - b."""
    d = [x - y for x, y in zip(a, b)]
    m, lo, hi = paired_bootstrap(d, strata)
    return '%s (%s, %s); %s%%' % (num(m, sign=True), num(lo), num(hi), num(100 * m / mean(b), 1))


def main():
    checks = []          # (statement, published text, recomputed text)

    def check(statement, text, value):
        checks.append((statement, text, value))

    runs, info = selection.load_inputs('replication')
    maps = sorted(info)
    strata = [info[m] for m in maps]
    raw, refined = published('raw'), published('refined')
    assert sorted(raw['confirmation']) == maps and sorted(refined['confirmation']) == maps
    p_raw, p_ref = scores(raw['confirmation'], maps), scores(refined['confirmation'], maps)

    strict = {'T': [mean(runs['Strict_seed%d' % s][m].T for s in SEEDS) for m in maps],
              'L': [mean(runs['Strict_seed%d' % s][m].L for s in SEEDS) for m in maps]}
    keep = {'T': [runs['straight'][m].T for m in maps], 'L': [runs['straight'][m].L for m in maps]}
    for other in (strict, keep):
        other['J'] = [0.5 * (a + b) for a, b in zip(other['T'], other['L'])]

    def three(v):
        return ', '.join(num(mean(v[k])) for k in ('T', 'L', 'J'))

    # ---- Synthetic Confirmation set
    check('completed maps, Raw / Refined', '900 / 900',
          '%d / %d' % (completed(raw['confirmation']), completed(refined['confirmation'])))
    check('published policy, Raw: mean T, Lw, J (s)', '1,705.22, 771.97, 1,238.60', three(p_raw))
    check('Strict PPO, three-seed mean: mean T, Lw, J (s)', '1,470.72, 648.18, 1,059.45', three(strict))
    check('keep-heading rule: mean T, Lw, J (s)', '1,459.33, 632.75, 1,046.04', three(keep))
    check('Raw - Strict PPO, J (s)', '+179.15 (174.05, 184.16); 16.9%',
          difference(p_raw['J'], strict['J'], strata))
    check('maps with a higher J than Strict PPO', '887',
          str(sum(1 for a, b in zip(p_raw['J'], strict['J']) if a > b + selection.TOLERANCE)))
    check('Raw - Strict PPO, T (s)', '+234.50 (228.03, 240.92); 15.9%',
          difference(p_raw['T'], strict['T'], strata))
    check('Raw - Strict PPO, Lw (s)', '+123.80 (118.31, 129.13); 19.1%',
          difference(p_raw['L'], strict['L'], strata))
    check('Raw - keep-heading rule, J (s)', '+192.56 (187.18, 197.84); 18.4%',
          difference(p_raw['J'], keep['J'], strata))
    by_tier, relative = [], []
    for tier in TIERS:
        idx = [i for i, m in enumerate(maps) if info[m][1] == tier]
        d = mean(p_raw['J'][i] - strict['J'][i] for i in idx)
        by_tier.append(num(d, sign=True))
        relative.append(num(100 * d / mean(strict['J'][i] for i in idx), 1))
    check('Raw - Strict PPO, J in Tiers 1-5 (s)', '+52.93, +99.73, +178.51, +246.25, +318.31',
          ', '.join(by_tier))
    check('the same differences relative to Strict PPO (%)', '11.4, 14.1, 16.6, 17.0, 19.9',
          ', '.join(relative))
    moves = mean(float(raw['confirmation'][m]['steps']) for m in maps)
    turns = mean(float(raw['confirmation'][m]['turns']) for m in maps)
    turns_refined = mean(float(refined['confirmation'][m]['turns']) for m in maps)
    strict_n, strict_turns = strict_moves(maps)
    check('moves per route, published policy / Strict PPO', '866.6 / 875.8',
          '%s / %s' % (num(moves, 1), num(strict_n, 1)))
    check('heading-changing moves per route, published policy / Strict PPO', '347.5 / 174.0',
          '%s / %s' % (num(turns, 1), num(strict_turns, 1)))
    check('routes changed by refinement', '554',
          str(sum(1 for m in maps if refined['confirmation'][m]['refinement_path_changed'] == 'True')))
    check('heading changes removed by refinement, per route', '2.8', num(turns - turns_refined, 1))
    check('published policy, Refined: mean J (s)', '1,236.28', num(mean(p_ref['J'])))
    check('Refined - Strict PPO, J (s)', '+176.83 (171.73, 181.83); 16.7%',
          difference(p_ref['J'], strict['J'], strata))

    # ---- Test sets (examined during development; exploratory)
    strict_test = [data.ppo_test(0, s) for s in SEEDS]
    test_sets = (('synthetic', 'Synthetic Test', '720 / 720', '1,255.10 / 1,252.70 / 1,071.59'),
                 ('osm', 'OSM-derived Test', '500 / 500', '1,626.88 / 1,625.03 / 1,396.77'))
    for source, name, text_done, text_j in test_sets:
        test_maps = data.maps_of(strict_test[0], source)
        rows_raw, rows_ref = raw[source + ' test'], refined[source + ' test']
        assert sorted(rows_raw) == test_maps and sorted(rows_ref) == test_maps
        check('%s: completed maps, Raw / all maps' % name, text_done,
              '%d / %d' % (completed(rows_raw), len(test_maps)))
        check('%s: mean J, Raw / Refined / Strict PPO (s)' % name, text_j, ' / '.join(
            (num(mean(scores(rows_raw, test_maps)['J'])), num(mean(scores(rows_ref, test_maps)['J'])),
             num(mean(mean(r[m].J() for r in strict_test) for m in test_maps)))))

    differ = 0
    for statement, text, value in checks:
        same = text == value.replace('−', '-')
        differ += not same
        print('  %s  %-64s published %-34s recomputed %s' % ('ok  ' if same else 'DIFF', statement, text, value))
    print('values compared: %d, equal: %d, differ: %d' % (len(checks), len(checks) - differ, differ))
    return differ


if __name__ == '__main__':
    sys.exit(main())
