"""Stored routes (results/route_export).

Every row of a routes_NNNN.csv.gz piece is one route: the map, the method, the stage (Raw or
Refined), the training seed where there is one, the start cell and heading, and the sequence of
actions as a string of digits.

Actions and headings use the same indices: 0 row - 1, 1 column + 1, 2 row + 1, 3 column - 1.
A move whose action differs from the heading before the move is a heading-changing move
(Equation (2)); the heading after a move is its action.
"""
import csv
import glob
import os

from .common import ROOT, open_text

csv.field_size_limit(1 << 30)
MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))
EXPORT = 'results/route_export'


def pieces(group, pattern='routes_*.csv.gz'):
    """Pieces of a group such as '01_test_refined/test/synthetic/classical', in order."""
    found = sorted(glob.glob(os.path.join(ROOT, EXPORT, group, pattern)))
    return [os.path.relpath(f, ROOT) for f in found]


def read(group, keep=None):
    """Iterate over the route rows of a group."""
    for piece in pieces(group):
        with open_text(piece) as f:
            for row in csv.DictReader(f):
                if keep is None or keep(row):
                    yield row


def actions(row):
    return [int(ch) for ch in row['actions']]


def cells(row):
    """Cells of a route in order, starting with the start cell."""
    pos = (int(row['start_r']), int(row['start_c']))
    out = [pos]
    for a in actions(row):
        pos = (pos[0] + MOVES[a][0], pos[1] + MOVES[a][1])
        out.append(pos)
    return out


def corners(row):
    """Start cell, the cells at which the direction of travel changes, and the last cell."""
    path, acts = cells(row), actions(row)
    return [path[0]] + [path[i] for i in range(1, len(acts)) if acts[i] != acts[i - 1]] + [path[-1]]


def first_visit_times(row, move_times):
    """First-visit time of every cell of a route for a list of per-move durations."""
    path = cells(row)
    t, first = 0.0, {path[0]: 0.0}
    for cell, dt in zip(path[1:], move_times):
        t += dt
        first.setdefault(cell, t)
    return first, t


def weighted_latency(first, weights):
    """Priority-weighted first-visit latency (Equation (4)) for a dictionary of first-visit times
    and a dictionary {mandatory cell: weight}; every mandatory cell must have been visited."""
    total = float(sum(weights.values()))
    return sum(w * first[c] for c, w in weights.items()) / total
