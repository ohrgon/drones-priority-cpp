"""Move-time models.

The two-constant model of Equation (2) assigns one duration to a straight grid move and one to a
heading-changing grid move. The other variants were defined from the logs of the four preliminary
sorties and are used only to examine the two-constant model and to rescore stored routes; no
policy was trained and no route was planned with them (Section 4.4, Note S11, Table S18).

Classes of a move
    turn        the move direction differs from the heading before the move
    reversal    the move direction is opposite to that heading
    next_turn   the following move is a heading-changing move
    prev_turn   the preceding move was a heading-changing move

Variants
    M2    straight / heading-changing
    M2a   straight / 90 degree turn / 180 degree reversal
    M4    S0, S1, T0, T1: (straight or heading-changing) x (next move straight or heading-changing)
    M4a   M4 with reversals as a separate class R
    M6    M4 with Sa: a straight move that follows a heading-changing move and precedes a straight move
    M2p   the calculation that produced the two constants, applied to all four preliminary sorties
    ratio variants keep the straight-move time and set the heading-changing time to r times it

Inputs
    data/preliminary_flights/moves.csv
        grid moves of the four preliminary sorties: sortie, run (an unbroken sequence of moves
        between adjacent grid points), position in the run, direction and duration.
    data/preliminary_flights/cell_intervals/<sortie>.csv.gz
        the per-sample table of the calculation that produced the two constants: sampling
        interval, speed from the recorded positions, grid cell and whether the cell was
        classified as heading-changing.
"""
from .common import mean, read_csv, sd

GRID_PITCH_M = 16.0
SPEED_STRAIGHT, SPEED_TURN = 11.462, 5.670            # m/s, fixed before the experiments
T_STRAIGHT, T_TURN = GRID_PITCH_M / SPEED_STRAIGHT, GRID_PITCH_M / SPEED_TURN
SORTIES = ('ppo', 'zigzag', 'expanding_square', 'nearest_neighbor')
FITTED = ('M2', 'M2a', 'M4', 'M4a', 'M6')
RATIOS = (1.0, 1.5, 3.0, 4.0)
OPPOSITE = {'N': 'S', 'S': 'N', 'E': 'W', 'W': 'E', 0: 2, 1: 3, 2: 0, 3: 1}   # letters, or action indices of the stored routes


# ---------------------------------------------------------------- classes of a move

def move_class(model, turn, reversal, next_turn, prev_turn, for_fit=False):
    """Class of a move under a variant. ``next_turn`` and ``prev_turn`` may be None (unknown at
    the end or start of a reconstructed run): such a move is left out of the fit (None is
    returned) and is treated as followed, or preceded, by a straight move when predicting."""
    if model in ('M2', 'M2p', 'two-constant') or model.startswith('ratio'):
        return 'T' if turn else 'S'
    if model == 'M2a':
        return 'R' if reversal else ('T90' if turn else 'S')
    if model in ('M4', 'M4a', 'M6'):
        if model == 'M4a' and reversal:
            return 'R'
        if next_turn is None:
            if for_fit:
                return None
            next_turn = False
        if turn:
            return 'T1' if next_turn else 'T0'
        if next_turn:
            return 'S1'
        if model == 'M6':
            if prev_turn is None:
                return None if for_fit else 'S0'
            return 'Sa' if prev_turn else 'S0'
        return 'S0'
    raise ValueError(model)


# ---------------------------------------------------------------- preliminary sorties

_MOVES = None


def preliminary_moves():
    """Classified moves of the four preliminary sorties. The first move of a run has no
    preceding move, so its class is unknown and it is not returned."""
    global _MOVES
    if _MOVES is None:
        runs = {}
        for r in read_csv('data/preliminary_flights/moves.csv'):
            runs.setdefault((r['sortie'], int(r['run'])), []).append((int(r['move']), r['direction'], float(r['duration_s'])))
        out = []
        for (sortie, _), moves in runs.items():
            moves.sort()
            d = [m[1] for m in moves]
            turn = [None] + [d[i] != d[i - 1] for i in range(1, len(d))]
            for i in range(1, len(d)):
                out.append(dict(sortie=sortie, duration=moves[i][2], turn=turn[i],
                                reversal=d[i] == OPPOSITE[d[i - 1]],
                                next_turn=turn[i + 1] if i + 1 < len(d) else None,
                                prev_turn=turn[i - 1] if i - 1 >= 1 else None))
        _MOVES = out
    return _MOVES


def _class(model, m, for_fit):
    return move_class(model, m['turn'], m['reversal'], m['next_turn'], m['prev_turn'], for_fit)


def fit(model, moves):
    """Class means of the move duration: {class: (mean, number of moves, standard deviation)}."""
    groups = {}
    for m in moves:
        c = _class(model, m, True)
        if c is not None:
            groups.setdefault(c, []).append(m['duration'])
    return {c: (mean(v), len(v), sd(v) if len(v) > 1 else float('nan')) for c, v in groups.items()}


def duration_error(model, times, moves):
    """Error of the predicted total duration of a set of moves, 100 x (predicted - measured)/measured."""
    measured = sum(m['duration'] for m in moves)
    predicted = sum(times[_class(model, m, False)] for m in moves)
    return 100.0 * (predicted - measured) / measured


def leave_one_sortie_out(model):
    """Duration error of each sortie with class means fitted to the other three sorties."""
    moves = preliminary_moves()
    out = {}
    for s in SORTIES:
        times = {c: v[0] for c, v in fit(model, [m for m in moves if m['sortie'] != s]).items()}
        out[s] = duration_error(model, times, [m for m in moves if m['sortie'] == s])
    return out


def calibration_totals(sorties):
    """Distance and time summed over the samples of the cells without and with a heading
    change, and the number of such cells: {False: (metres, seconds, cells), True: (...)}."""
    acc = {False: [0.0, 0.0, set()], True: [0.0, 0.0, set()]}
    for s in sorties:
        for r in read_csv('data/preliminary_flights/cell_intervals/%s.csv.gz' % s):
            a = acc[r['heading_changing_cell'] == 'True']
            dt = float(r['interval_s'])
            a[0] += float(r['gps_speed_mps']) * dt
            a[1] += dt
            a[2].add((s, r['grid_row'], r['grid_col']))
    return {k: (v[0], v[1], len(v[2])) for k, v in acc.items()}


_TIMES = {}


def move_times(model):
    """Move time of each class in seconds, as used for scoring.

    The two-constant model uses 16/11.462 and 16/5.670 s. The fitted variants use the class
    means over the four preliminary sorties rounded to 0.001 s, and M2p uses 16 m divided by
    the pooled speeds of the two cell classes, also rounded to 0.001 s."""
    if model not in _TIMES:
        if model == 'two-constant':
            t = {'S': T_STRAIGHT, 'T': T_TURN}
        elif model.startswith('ratio'):
            t = {'S': T_STRAIGHT, 'T': float(model[5:]) * T_STRAIGHT}
        elif model == 'M2p':
            totals = calibration_totals(SORTIES)
            t = {c: round(GRID_PITCH_M / (totals[k][0] / totals[k][1]), 3) for c, k in (('S', False), ('T', True))}
        else:
            t = {c: round(v[0], 3) for c, v in fit(model, preliminary_moves()).items()}
        _TIMES[model] = t
    return _TIMES[model]


# ---------------------------------------------------------------- routes

def route_classes(model, directions, start_heading):
    """Class of every move of a route given as a sequence of directions; the first move is
    compared with the start heading, as in Equation (2)."""
    n = len(directions)
    before = [start_heading] + list(directions[:-1])
    turn = [directions[i] != before[i] for i in range(n)]
    out = []
    for i in range(n):
        out.append(move_class(model, turn[i], directions[i] == OPPOSITE.get(before[i]),
                              turn[i + 1] if i + 1 < n else False, turn[i - 1] if i >= 1 else False))
    return out


def route_move_times(model, directions, start_heading):
    times = move_times(model)
    return [times[c] for c in route_classes(model, directions, start_heading)]


def longest_move_time(model):
    """Time per step used for unvisited cells and incomplete routes: the longest move time of the variant."""
    return max(move_times(model).values())
