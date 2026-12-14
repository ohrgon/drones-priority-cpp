"""Flight records: evaluation flights and preliminary sorties.

Table 3 of the main article and Tables S16 to S18 of the Supplementary Materials.

Evaluation flights (6 October 2026; Section 4.6, Section 5.4 and Note S13)
    data/flight_logs/route_binding.csv
        execution intervals: flight record, start and end of the interval in the record's flight
        time, route (domain, method, stage) and status. A route is ``complete`` in the
        executions analyzed in Table 3, ``repeat`` in a further complete execution and
        ``incomplete`` otherwise. The OSM routes were flown in two or three intervals.
    data/flight_logs/trajectories_si_local/<record>.csv
        recorded positions at 10 samples per second in a local east-north frame (metres).
    data/flight_logs/planned_routes/<domain>_<method>_<stage>.csv
        waypoints of the flown mission in the same frame.
    results/route_export/...
        the stored routes that were flown (seed 42 for the learned policies), from which the
        simulated values are computed.
    data/.../<map>.npy
        the two flown maps (cell value = priority weight, 0 = not mandatory).

Preliminary sorties (Section 4.4 and Note S11): see move_time.py.
"""
import math
from decimal import ROUND_HALF_UP, Decimal

from . import move_time, routes
from .common import Report, mean, num, path, read_csv

SORTIE_COLUMNS = move_time.SORTIES            # PPO route, zigzag, expanding square, nearest neighbor
LOGS = 'data/flight_logs/'
MAPS = {
    'synthetic': ('data/synthetic/', 'test/perlin_patch/tier1/all_weight_map/syn50_test_perlin_patch_tier1_004_active25x42.npy'),
    'osm': ('data/osm_derived/', 'test/real/map_02165_50x50_active33x39_cell17.00.npy'),
}
# (domain, method, stage) of the binding file -> group of route pieces, method and stage of the stored route
STORED = {
    ('Strict', 'refined'): ('01_test_refined/test/%s/main_ppo', 'Strict-PPO', 'Refined', '42'),
    ('Relaxed', 'refined'): ('01_test_refined/test/%s/main_ppo', 'Relaxed-PPO', 'Refined', '42'),
    ('Relaxed', 'raw'): ('02_test_ppo_raw/test/%s/main_ppo', 'Relaxed-PPO', 'Raw', '42'),
    ('BCD', 'refined'): ('01_test_refined/test/%s/classical', 'BCD', 'Refined', ''),
    ('WLG', 'refined'): ('01_test_refined/test/%s/classical', 'WLG', 'Refined', ''),
}
TABLE_3_ROWS = (('synthetic', 'Strict', 'refined'), ('synthetic', 'Relaxed', 'refined'), ('synthetic', 'BCD', 'refined'),
                ('synthetic', 'WLG', 'refined'), ('synthetic', 'Relaxed', 'raw'), ('osm', 'Strict', 'refined'),
                ('osm', 'Relaxed', 'refined'), ('osm', 'BCD', 'refined'), ('osm', 'WLG', 'refined'))
REPEAT_ROWS = ('S03', 'S06', 'S04', 'S09')    # BCD repeat 1 and 2, WLG repeat, Strict repeat


# ---------------------------------------------------------------- planned routes and the grid

_CACHE = {}


def stored_route(domain, method, stage):
    key = ('route', domain, method, stage)
    if key not in _CACHE:
        group, name, stored_stage, seed = STORED[(method, stage)]
        map_id = MAPS[domain][1]
        found = list(routes.read(group % domain, lambda r: r['map_id'] == map_id and r['method'] == name
                                 and r['stage'] == stored_stage and r['train_seed'] == seed))
        assert len(found) == 1, (domain, method, stage, len(found))
        _CACHE[key] = found[0]
    return _CACHE[key]


def waypoints(domain, method, stage):
    rows = read_csv(LOGS + 'planned_routes/%s_%s_%s.csv' % (domain, method.lower(), stage))
    return [(float(r['east_m']), float(r['north_m'])) for r in rows]


def grid_frame():
    """Position of the cell centers in the local frame: east = e0 + pe x column and
    north = n0 + pn x row, fitted by least squares to the waypoints of the nine planned routes,
    which lie on the corners of the stored routes."""
    if 'frame' not in _CACHE:
        cols, east, rows_, north = [], [], [], []
        for domain, method, stage in TABLE_3_ROWS:
            corner = routes.corners(stored_route(domain, method, stage))
            points = waypoints(domain, method, stage)
            assert len(corner) == len(points), (domain, method, stage)
            for (r, c), (e, n) in zip(corner, points):
                cols.append(c), east.append(e), rows_.append(r), north.append(n)

        def line(x, y):
            mx, my = mean(x), mean(y)
            slope = sum((a - mx) * (b - my) for a, b in zip(x, y)) / sum((a - mx) ** 2 for a in x)
            return my - slope * mx, slope
        e0, pe = line(cols, east)
        n0, pn = line(rows_, north)
        worst = max(math.hypot(e0 + pe * c - e, n0 + pn * r - n) for c, e, r, n in zip(cols, east, rows_, north))
        _CACHE['frame'] = (e0, pe, n0, pn, worst)
    return _CACHE['frame']


def weights(domain):
    if ('map', domain) not in _CACHE:
        import numpy
        grid = numpy.load(path(MAPS[domain][0] + MAPS[domain][1]))
        _CACHE[('map', domain)] = {(int(r), int(c)): float(grid[r, c]) for r, c in zip(*numpy.nonzero(grid))}
    return _CACHE[('map', domain)]


# ---------------------------------------------------------------- executions

def executions():
    """The 13 complete executions: the nine of Table 3 in table order, then the four repeats.
    Each is (label, domain, method, stage, [binding rows])."""
    binding = read_csv(LOGS + 'route_binding.csv')
    out = []
    for domain, method, stage in TABLE_3_ROWS:
        rows = [b for b in binding if (b['domain'], b['method'], b['variant']) == (domain, method, stage) and b['status'] == 'complete']
        out.append(('%s-%s' % (method, stage.capitalize()), domain, method, stage, rows))
    count = {}
    repeats = {b['run_id']: b for b in binding if b['status'] == 'repeat'}
    for run in REPEAT_ROWS:
        b = repeats[run]
        count[b['method']] = count.get(b['method'], 0) + 1
        out.append(('%s-%s, repeat' % (b['method'], b['variant'].capitalize()), b['domain'], b['method'], b['variant'], [b]))
    return out


def execution_time(sections):
    """Equation (S8): sum of the execution intervals."""
    return sum(float(s['fly_time_end_s']) - float(s['fly_time_start_s']) for s in sections)


def trajectory(record):
    if ('trajectory', record) not in _CACHE:
        rows = read_csv(LOGS + 'trajectories_si_local/%s.csv' % record, keep=('fly_time_s', 'east_m', 'north_m'))
        _CACHE[('trajectory', record)] = [(float(r['fly_time_s']), float(r['east_m']), float(r['north_m'])) for r in rows]
    return _CACHE[('trajectory', record)]


def samples(sections):
    """Recorded positions of an execution as (time, east, north); time is accumulated over the
    execution intervals and starts at 0."""
    out, offset = [], 0.0
    for s in sections:
        a, b = float(s['fly_time_start_s']), float(s['fly_time_end_s'])
        out += [(offset + t - a, e, n) for t, e, n in trajectory(s['record']) if a - 1e-9 <= t <= b + 1e-9]
        offset += b - a
    return out


def path_rms(points, plan):
    """Equation (S9): root mean square of the distance from each recorded position to the nearest
    segment of the planned route."""
    segments = list(zip(plan, plan[1:]))

    def distance(p, a, b):
        dx, dy = b[0] - a[0], b[1] - a[1]
        l2 = dx * dx + dy * dy
        u = 0.0 if l2 == 0 else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2))
        return math.hypot(p[0] - (a[0] + u * dx), p[1] - (a[1] + u * dy))
    return math.sqrt(mean([min(distance((e, n), a, b) for a, b in segments) ** 2 for _, e, n in points]))


def logged_first_visits(points):
    """First-visit time of every cell that contains a recorded position: the time at which the
    position was closest to the cell center during the first passage through the cell."""
    e0, pe, n0, pn, _ = grid_frame()
    first, current, best = {}, None, None
    for t, e, n in points:
        cell = (int(round((n - n0) / pn)), int(round((e - e0) / pe)))
        d = math.hypot(e - (e0 + pe * cell[1]), n - (n0 + pn * cell[0]))
        if cell != current:
            current, best = cell, None
            new = cell not in first
        if new and (best is None or d < best):
            best, first[cell] = d, t
    return first


def simulated(domain, method, stage, model='two-constant'):
    """Completion time, weighted first-visit latency and first-visit times of the stored route."""
    row = stored_route(domain, method, stage)
    times = move_time.route_move_times(model, routes.actions(row), int(row['start_heading']))
    first, total = routes.first_visit_times(row, times)
    return total, routes.weighted_latency(first, weights(domain)), first


def turn_share(domain, method, stage):
    row = stored_route(domain, method, stage)
    classes = move_time.route_classes('two-constant', routes.actions(row), int(row['start_heading']))
    return 100.0 * classes.count('T') / len(classes)


def error(measured, predicted):
    """Equation (18): relative error with respect to the prediction, in percent. As in the
    tables, the error is computed from the tabulated prediction (0.01 s)."""
    predicted = round(predicted, 2)
    return 100.0 * (measured - predicted) / predicted


def tabulated(seconds):
    """Prediction of a fitted move-time model as tabulated to 0.01 s. The class times are multiples
    of 0.001 s, so the sum is first rounded to 0.001 s, which removes the floating-point error of
    the summation, and then rounded half up to 0.01 s."""
    return float(Decimal(repr(round(seconds, 3))).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))


def signed(x, digits=2):
    text = num(x, digits, sign=True)
    return text[1:] if float(text[1:].replace(',', '')) == 0 else text


# ---------------------------------------------------------------- Tables 3, S16, S17

def table_3():
    rep = Report('Table 3')
    frame = grid_frame()
    rep.note('grid in the local frame: %.3f m per column eastward, %.3f m per row northward; '
             'largest distance between a waypoint and its cell center %.4f m' % (frame[1], frame[3], frame[4]))
    for i, (label, domain, method, stage, sections) in enumerate(executions()[:9], 1):
        t_sim = simulated(domain, method, stage)[0]
        t_exec = execution_time(sections)
        rep.row(i, [num(t_sim), num(t_exec, 1), signed(error(t_exec, t_sim)),
                    num(path_rms(samples(sections), waypoints(domain, method, stage)), 3)], first_column=2)
    return [rep]


def table_s16():
    rep = Report('Table S16')
    two, four = [], []
    for i, (label, domain, method, stage, sections) in enumerate(executions(), 1):
        t_exec = execution_time(sections)
        t_two = simulated(domain, method, stage)[0]
        t_four = tabulated(simulated(domain, method, stage, 'M4')[0])
        two.append(abs(error(t_exec, t_two))), four.append(abs(error(t_exec, t_four)))
        share = turn_share(domain, method, stage)
        rep.row(i, [num(t_exec, 1), num(t_two), signed(error(t_exec, t_two)), num(t_four),
                    signed(error(t_exec, t_four)), num(share, 1)], first_column=2)
    rep.note('mean absolute error over the 13 executions: two-constant %.2f%%, four-class %.2f%%; largest %.2f%% and %.2f%%'
             % (mean(two), mean(four), max(two), max(four)))
    return [rep]


def table_s17():
    rep = Report('Table S17')
    same_order = 0
    for i, (label, domain, method, stage, sections) in enumerate(executions(), 1):
        w = weights(domain)
        _, lw_sim, planned = simulated(domain, method, stage)
        logged = logged_first_visits(samples(sections))
        visited = [c for c in w if c in logged]
        same_order += sorted(visited, key=logged.get) == sorted(w, key=planned.get)
        lw_log = sum(w[c] * logged[c] for c in visited) / sum(w.values())
        rep.row(i, ['%d of %d' % (len(visited), len(w)), num(lw_sim), num(lw_log, 1),
                    num(100.0 * (lw_log - lw_sim) / lw_sim, 1, sign=True)], first_column=2)
    rep.note('order of the first visits identical to the planned route in %d of 13 executions' % same_order)
    return [rep]


# ---------------------------------------------------------------- Table S18

def _times_text(names, fitted, show):
    """'S0 1.191 (1,419; 0.127); ...': class time, and for the classes in ``show`` the number of
    moves and the standard deviation of their durations."""
    parts = []
    for label, c in names:
        t, n, s = fitted[c]
        parts.append('%s %.3f' % (label, t) + (' (%s; %.3f)' % (num(n, 0), s) if c in show else ''))
    return '; '.join(parts)


def table_s18():
    rep = Report('Table S18')
    moves = move_time.preliminary_moves()
    rep.note('%s moves in the four preliminary sorties' % num(len(moves), 0))

    def error_cells(errors):
        return [num(errors[s], 2, sign=True) for s in SORTIE_COLUMNS] + [num(mean([abs(round(errors[s], 2)) for s in SORTIE_COLUMNS]))]

    # two-constant model of the main article, applied without refitting
    two = move_time.move_times('two-constant')
    rep.row(1, ['straight %.3f; heading-changing %.3f' % (two['S'], two['T'])]
            + error_cells({s: move_time.duration_error('two-constant', two, [m for m in moves if m['sortie'] == s])
                           for s in SORTIE_COLUMNS}))
    totals = move_time.calibration_totals(['ppo'])
    rep.note('calculation of the two constants (Note S11): %s m in %.1f s over %d cells without heading change, '
             '%s m in %.1f s over %d heading-changing cells; %.3f and %.3f m/s'
             % (num(totals[False][0], 0), totals[False][1], totals[False][2], num(totals[True][0], 0), totals[True][1],
                totals[True][2], totals[False][0] / totals[False][1], totals[True][0] / totals[True][1]))

    layout = (
        (2, 'M2', (('straight', 'S'), ('heading-changing', 'T')), 'ST'),
        (3, 'M2a', (('straight', 'S'), ('90° turn', 'T90'), ('180° reversal', 'R')), ('T90', 'R')),
        (5, 'M4', (('S0', 'S0'), ('S1', 'S1'), ('T0', 'T0'), ('T1', 'T1')), ('S0', 'S1', 'T0', 'T1')),
        (6, 'M4a', (('S0', 'S0'), ('S1', 'S1'), ('T0', 'T0'), ('T1', 'T1'), ('R', 'R')), ('T0', 'T1', 'R')),
        (7, 'M6', (('S0', 'S0'), ('Sa', 'Sa'), ('S1', 'S1'), ('T0', 'T0'), ('T1', 'T1')), ('S0', 'Sa')),
    )
    for row, model, names, show in layout:
        rep.row(row, [_times_text(names, move_time.fit(model, moves), show)]
                + error_cells(move_time.leave_one_sortie_out(model)))

    pooled = move_time.move_times('M2p')
    rep.row(4, ['straight %.3f; heading-changing %.3f' % (pooled['S'], pooled['T'])])
    rep.row(8, ['straight %.3f; heading-changing r × %.3f' % (two['S'], two['S'])])
    return [rep]


TABLES = {'Table 3': table_3, 'Table S16': table_s16, 'Table S17': table_s17, 'Table S18': table_s18}
