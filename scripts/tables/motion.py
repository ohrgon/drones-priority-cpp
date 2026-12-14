"""Stored routes scored under other move-time models.

Tables S19 and S20 of the Supplementary Materials (Section 5.6 and Note S17).

The routes are those planned under the two-constant model of Equation (2); no policy is
retrained and no route is replanned. A route is replayed from its start cell, start heading and
action string, every move is given the duration of its class under the model (move_time.py),
and T and L_w follow from Equation (4). A route that does not complete is scored as in
Section 4.7 with Z = step limit x longest move time of the model: T = Z, and the unvisited
mandatory cells enter L_w with first-visit time Z.

Inputs
    results/route_export/03_remaining/replication/synthetic/<group>/routes_*.csv.gz
        Refined routes of the candidates on the 900 Confirmation maps.
    results/route_export/00_common/maps_replication_synthetic/maps_*.csv.gz
        the maps (priority weight of every cell, row by row).
    results/selection_experiment/inputs/normalized_inputs.csv.gz
        pattern and density tier of the maps (strata of the bootstrap).
"""
import csv

import numpy

from . import move_time, routes, selection
from .common import Report, SEEDS, interval, mean, num, open_text, paired_bootstrap

SIDE = 50
STEP = numpy.array([-SIDE, 1, SIDE, -1])           # change of the cell index (row x 50 + column) per action
MODELS = ('two-constant', 'M2', 'M2a', 'M2p', 'M4', 'M4a', 'M6', 'ratio1.0', 'ratio1.5', 'ratio3.0', 'ratio4.0')
CONFIRMATION = '03_remaining/replication/synthetic/'


# ---------------------------------------------------------------- replay

def move_durations(model, action, before):
    """Duration of every move of a route (numpy arrays of the actions and of the headings before the moves)."""
    t = move_time.move_times(model)
    turn = action != before
    if 'T' in t and len(t) == 2:
        return numpy.where(turn, t['T'], t['S'])
    reversal = (action ^ before) == 2
    if model == 'M2a':
        return numpy.where(reversal, t['R'], numpy.where(turn, t['T90'], t['S']))
    next_turn = numpy.append(turn[1:], False)
    if model == 'M6':
        prev_turn = numpy.insert(turn[:-1], 0, False)
        straight = numpy.where(next_turn, t['S1'], numpy.where(prev_turn, t['Sa'], t['S0']))
    else:
        straight = numpy.where(next_turn, t['S1'], t['S0'])
    out = numpy.where(turn, numpy.where(next_turn, t['T1'], t['T0']), straight)
    return numpy.where(reversal, t['R'], out) if model == 'M4a' else out


class Replay(object):
    """A stored route prepared for scoring: actions, headings and the first entry of every cell."""

    def __init__(self, start_r, start_c, start_heading, actions, max_steps, completed):
        self.action = numpy.frombuffer(actions.encode('ascii'), dtype=numpy.uint8).astype(numpy.int64) - 48
        self.before = numpy.insert(self.action[:-1], 0, start_heading)
        start = start_r * SIDE + start_c
        cells = start + numpy.cumsum(STEP[self.action])
        entered, index = numpy.unique(cells, return_index=True)
        self.first = numpy.full(SIDE * SIDE, -1)       # position in the route at which a cell is first entered
        self.first[entered] = index + 1
        self.first[start] = 0
        self.max_steps, self.completed = max_steps, completed

    def score(self, model, cells, weights):
        """(T, L_w) under a model for the mandatory cells and their weights (numpy arrays)."""
        elapsed = numpy.insert(numpy.cumsum(move_durations(model, self.action, self.before)), 0, 0.0)
        at = self.first[cells]
        seen = at >= 0
        total = weights.sum()
        if self.completed:
            return float(elapsed[-1]), float((weights * elapsed[at]).sum() / total)
        limit = self.max_steps * move_time.longest_move_time(model)
        return limit, float(((weights[seen] * elapsed[at[seen]]).sum() + weights[~seen].sum() * limit) / total)


def read_maps(group):
    """{map_id: (indices of the mandatory cells, their weights)} from a map table of the route export."""
    out = {}
    for piece in routes.pieces(group, 'maps_*.csv.gz'):
        with open_text(piece) as f:
            for r in csv.DictReader(f):
                grid = numpy.frombuffer(r['priority_values'].encode('ascii'), dtype=numpy.uint8).astype(float) - 48
                cells = numpy.nonzero(grid)[0]
                out[r['map_id']] = (cells, grid[cells])
    return out


# ---------------------------------------------------------------- Confirmation set

def candidate_name(method, train_seed, rule_seed):
    if method == 'Strict-PPO':
        return 'Strict_seed' + train_seed
    if method == 'Relaxed-PPO':
        return 'Relaxed_B6_seed' + train_seed
    if method.startswith('Relaxed-B'):
        return 'Relaxed_B%s_seed%s' % (method[9], train_seed)
    if method == 'Strict-rule:straight':
        return 'straight'
    return method if not method.startswith('Strict-rule') else None


_SCORES = {}


def confirmation_scores():
    """{model: {candidate: {map_id: Run}}} for the Refined routes of the Confirmation set, and the
    largest difference between the two-constant replay and the stored T and L_w."""
    if not _SCORES:
        maps = read_maps('00_common/maps_replication_synthetic')
        scores = {m: {} for m in MODELS}
        worst = 0.0
        for group in ('classical', 'sweep16', 'main_ppo', 'B124_ppo', 'strict_rules'):
            for r in routes.read(CONFIRMATION + group, lambda r: r['stage'] == 'Refined'):
                name = candidate_name(r['method'], r['train_seed'], r['rule_run_seed'])
                if name is None:
                    continue
                done = r['is_success'] == '1'
                replay = Replay(int(r['start_r']), int(r['start_c']), int(r['start_heading']), r['actions'],
                                int(r['max_steps']), done)
                cells, weights = maps[r['map_id']]
                for model in MODELS:
                    T, L = replay.score(model, cells, weights)
                    scores[model].setdefault(name, {})[r['map_id']] = selection.Run(done, T, L)
                    if model == 'two-constant':
                        worst = max(worst, abs(T - float(r['Tdagger_sec'])), abs(L - float(r['Ltilde_sec'])))
        _SCORES['scores'], _SCORES['check'] = scores, worst
    return _SCORES['scores'], _SCORES['check']


def confirmation_strata():
    _, info = selection.load_inputs('replication')
    maps = sorted(info)
    return maps, [info[m] for m in maps]


# ---------------------------------------------------------------- Table S19

def table_s19():
    scores, check = confirmation_scores()
    maps, strata = confirmation_strata()
    rep = Report('Table S19')
    rep.note('largest difference between the replayed and the stored two-constant T and L_w: %.1e s' % check)
    base = scores['two-constant']
    _, chosen = selection.conditions(base, maps, 0.5, selection.fixed_configuration(0.5))
    for row, model in enumerate(MODELS, 1):
        s = scores[model]
        a = [s['BCD'][m].J() for m in maps]
        b = [s[name][m].J() for name, m in zip(chosen['B'], maps)]
        c = [mean(s[name][m].J() for name in names) for names, m in zip(chosen['C'], maps)]
        own = [selection.select(s, selection.NON_LEARNING, m, 0.5)[1].J() for m in maps]
        ba = paired_bootstrap([y - x for x, y in zip(a, b)], strata)
        cb = paired_bootstrap([y - x for x, y in zip(b, c)], strata)
        above = 100.0 * mean(1.0 if y > x + selection.TOLERANCE else 0.0 for x, y in zip(a, b))
        sign = ba[0] > 0
        rep.row(row, [num(mean(a)), num(mean(b)), num(mean(c)),
                      interval(*ba) if not sign else '%s (%s, %s)' % tuple(num(v, 2, sign=True) for v in ba),
                      num(100.0 * ba[0] / mean(a), 2, sign=True), interval(*cb),
                      num(100.0 * cb[0] / mean(b), 2, sign=True), num(above, 1), num(mean(b) - mean(own))])
    return [rep]


# ---------------------------------------------------------------- Table S20

def table_s20():
    scores, _ = confirmation_scores()
    maps, _ = confirmation_strata()
    base = scores['two-constant']
    _, chosen = selection.conditions(base, maps, 0.5, selection.fixed_configuration(0.5))
    zigzag = [selection.select(base, selection.ZIGZAG, m, 0.5)[0] for m in maps]

    def one(name):
        return lambda s, i, m: [s[name][m]]

    def seeds(prefix):
        return lambda s, i, m: [s['%s_seed%d' % (prefix, seed)][m] for seed in SEEDS]
    planners = [one('BCD'), one('WLG'), lambda s, i, m: [s[zigzag[i]][m]], seeds('Strict')]
    planners += [seeds('Relaxed_B%d' % b) for b in selection.BUDGETS]
    planners += [one('straight'), lambda s, i, m: [s[chosen['B'][i]][m]], lambda s, i, m: [s[n][m] for n in chosen['C'][i]]]
    rep = Report('Table S20')
    for row, runs_of in enumerate(planners, 1):
        cells = []
        for model in ('two-constant', 'M4'):
            per_map = [runs_of(scores[model], i, m) for i, m in enumerate(maps)]
            cells.append([mean(mean(r.T for r in rs) for rs in per_map), mean(mean(r.L for r in rs) for rs in per_map),
                          mean(mean(r.J() for r in rs) for rs in per_map)])
        rep.row(row, [num(v) for v in cells[0] + cells[1]] + [num(100.0 * (cells[1][2] - cells[0][2]) / cells[0][2], 1, sign=True)])
    return [rep]


# ---------------------------------------------------------------- Table S24

def segment_counts(group, method, stage, maps):
    """Segments between consecutive first visits of mandatory cells in the completed routes of a
    learned policy (three training seeds). Returns the counts behind a row of Table S24."""
    c = dict(routes=0, segments=0, moves=0, b1=0, b2=0, b5=0, b10=0, more=0, off_axis=0, longer=0, excess=0, longest=0)
    for r in routes.read(group, lambda r: r['method'] == method and r['stage'] == stage and r['is_success'] == '1'):
        replay = Replay(int(r['start_r']), int(r['start_c']), int(r['start_heading']), r['actions'], int(r['max_steps']), True)
        cells, _ = maps[r['map_id']]
        order = numpy.argsort(replay.first[cells], kind='stable')
        at, cell = replay.first[cells][order], cells[order]
        if at[0] != 0:                                   # the start cell is not a mandatory cell
            at = numpy.insert(at, 0, 0)
            cell = numpy.insert(cell, 0, int(r['start_r']) * SIDE + int(r['start_c']))
        length = numpy.diff(at)
        d_row, d_col = numpy.abs(numpy.diff(cell // SIDE)), numpy.abs(numpy.diff(cell % SIDE))
        over = length - (d_row + d_col)
        c['routes'] += 1
        c['segments'] += len(length)
        c['moves'] += len(replay.action)
        c['b1'] += int((length == 1).sum())
        c['b2'] += int((length == 2).sum())
        c['b5'] += int(((length >= 3) & (length <= 5)).sum())
        c['b10'] += int(((length >= 6) & (length <= 10)).sum())
        c['more'] += int((length > 10).sum())
        c['off_axis'] += int(((d_row > 0) & (d_col > 0)).sum())
        c['longer'] += int((over > 0).sum())
        c['excess'] += int(over[over > 0].sum())
        c['longest'] = max(c['longest'], int(length.max()))
    return c


def table_s24():
    rep = Report('Table S24')
    row = 0
    for domain in ('synthetic', 'osm'):
        maps = read_maps('00_common/maps_test_' + domain)
        for method, stage, group in (('Strict-PPO', 'Raw', '02_test_ppo_raw'), ('Relaxed-PPO', 'Raw', '02_test_ppo_raw'),
                                     ('Relaxed-PPO', 'Refined', '01_test_refined')):
            row += 1
            c = segment_counts('%s/test/%s/main_ppo' % (group, domain), method, stage, maps)
            share = [100.0 * c[k] / c['segments'] for k in ('b1', 'b2', 'b5', 'b10', 'more', 'off_axis', 'longer')]
            rep.row(row, [num(c['routes'], 0), num(c['segments'], 0)] + [num(v) for v in share]
                    + [num(100.0 * c['excess'] / c['moves'])], first_column=2)
            rep.note('%s %s %s: longest segment %d moves' % (domain, method, stage, c['longest']))
    return [rep]


# ---------------------------------------------------------------- Table S26

FOOTPRINTS = (1, 3, 5, 9)                    # side of the square footprint in cells
FOOTPRINT_SEED = 20261206                    # generator seed of the intervals in the note of Table S26 (maps resampled without strata)
PLANNERS = ('BCD', 'WLG', 'Zigzag', 'Strict', 'Relaxed')


def footprint_latency(replay, cells, weights, side):
    """L_w under the two-constant model when a mandatory cell counts as observed the first time
    it lies within a square of ``side`` cells centered on the aircraft position."""
    elapsed = numpy.insert(numpy.cumsum(move_durations('two-constant', replay.action, replay.before)), 0, 0.0)
    seen = numpy.where(replay.first >= 0, elapsed[numpy.maximum(replay.first, 0)], numpy.inf).reshape(SIDE, SIDE)
    half = side // 2
    if half:
        padded = numpy.pad(seen, half, constant_values=numpy.inf)
        rows_ = numpy.min([padded[k:k + SIDE] for k in range(side)], axis=0)
        seen = numpy.min([rows_[:, k:k + SIDE] for k in range(side)], axis=0)
    return float((weights * seen.reshape(-1)[cells]).sum() / weights.sum())


def footprint_values(domain):
    """Per-map L_w of the five planners for every footprint on the Test maps completed by all
    compared routes: ({planner: {side: [value per map]}}, number of maps, number of Test maps)."""
    maps = read_maps('00_common/maps_test_' + domain)
    stored = {}
    for group in ('classical', 'sweep16', 'main_ppo'):
        for r in routes.read('01_test_refined/test/%s/%s' % (domain, group), lambda r: r['stage'] == 'Refined'):
            name = candidate_name(r['method'], r['train_seed'], r['rule_run_seed'])
            run = selection.Run(r['is_success'] == '1', float(r['Tdagger_sec']), float(r['Ltilde_sec']))
            stored.setdefault(name, {})[r['map_id']] = (run, r)
    runs = {name: {m: v[0] for m, v in per_map.items()} for name, per_map in stored.items()}
    learned = {'Strict': ['Strict_seed%d' % s for s in SEEDS], 'Relaxed': ['Relaxed_B6_seed%d' % s for s in SEEDS]}
    values = {p: {side: [] for side in FOOTPRINTS} for p in PLANNERS}
    used = 0
    for m in sorted(maps):
        names = {'BCD': ['BCD'], 'WLG': ['WLG'], 'Zigzag': [selection.select(runs, selection.ZIGZAG, m, 0.5)[0]]}
        names.update(learned)
        if not all(runs[n][m].ok for group in names.values() for n in group):
            continue
        used += 1
        cells, weights = maps[m]
        for planner in PLANNERS:
            replays = []
            for n in names[planner]:
                r = stored[n][m][1]
                replays.append(Replay(int(r['start_r']), int(r['start_c']), int(r['start_heading']), r['actions'],
                                      int(r['max_steps']), True))
            for side in FOOTPRINTS:
                values[planner][side].append(mean(footprint_latency(rp, cells, weights, side) for rp in replays))
    return values, used, len(maps)


def table_s26():
    rep = Report('Table S26')
    row = 0
    for domain in ('synthetic', 'osm'):
        values, used, total = footprint_values(domain)
        rep.note('%s: %d of %d Test maps completed by all compared routes' % (domain, used, total))
        lowest, tied = {}, {}
        for side in (1, 9):
            lowest[side] = dict.fromkeys(PLANNERS, 0)
            tied[side] = 0
            for i in range(used):
                per = [values[p][side][i] for p in PLANNERS]
                best = min(per)
                at_best = [p for p, v in zip(PLANNERS, per) if v <= best + 1e-9]
                lowest[side][at_best[0]] += 1          # a tie is counted for the planner listed first
                tied[side] += len(at_best) > 1
        rep.note('%s: maps on which more than one planner had the lowest L_w: %d (1 x 1), %d (9 x 9)' % (domain, tied[1], tied[9]))
        for planner in PLANNERS:
            row += 1
            rep.row(row, [num(mean(values[planner][side])) for side in FOOTPRINTS]
                    + [num(100.0 * lowest[side][planner] / used, 1) for side in (1, 9)], first_column=2)
        for planner in ('Strict', 'WLG'):
            texts = []
            for side in FOOTPRINTS:
                diff = [x - y for x, y in zip(values[planner][side], values['BCD'][side])]
                texts.append('%s (%s, %s)' % tuple(num(v, 2, sign=True) for v in paired_bootstrap(diff, [0] * used, seed=FOOTPRINT_SEED)))
            rep.note('%s, %s − BCD for the four footprints (note of the table): %s' % (domain, planner, '; '.join(texts)))
    return [rep]


TABLES = {'Table S19': table_s19, 'Table S20': table_s20, 'Table S24': table_s24, 'Table S26': table_s26}
