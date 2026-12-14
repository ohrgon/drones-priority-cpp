"""Helpers shared by the table scripts.

Every table script recomputes the cells of one table from the per-map files in this repository and
compares them, as text at the published precision, with the cells stored in
``results/manuscript_values.json``. The standard library is enough except for the bootstrap
intervals, which use NumPy so that the resampling stream is the one used for the manuscript.
"""
import csv
import gzip
import io
import json
import math
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BOOTSTRAP_SEED = 20261201
BOOTSTRAP_REPEATS = 10000
SEEDS = (8, 42, 77)
csv.field_size_limit(1 << 30)


def path(*parts):
    return os.path.join(ROOT, *parts)


def open_text(rel):
    """Open a text file of the repository; a .gz file is read transparently, and so is a file
    that was stored compressed under the same name plus .gz."""
    p = rel if os.path.isabs(rel) else path(rel)
    if not os.path.exists(p) and os.path.exists(p + '.gz'):
        p += '.gz'
    if p.endswith('.gz'):
        return io.TextIOWrapper(gzip.open(p, 'rb'), encoding='utf-8-sig', newline='')
    return open(p, encoding='utf-8-sig', newline='')


def read_csv(rel, keep=None):
    """Rows of a CSV file as dictionaries. ``keep`` limits the columns that are stored."""
    with open_text(rel) as f:
        reader = csv.DictReader(f)
        if keep is None:
            return list(reader)
        return [{k: row[k] for k in keep} for row in reader]


def read_json(rel):
    with open_text(rel) as f:
        return json.load(f)


# ---------------------------------------------------------------- statistics
def mean(xs):
    xs = list(xs)
    return math.fsum(xs) / len(xs)


def sd(xs, ddof=1):
    xs = list(xs)
    m = mean(xs)
    return math.sqrt(math.fsum((x - m) ** 2 for x in xs) / (len(xs) - ddof))


def percentile(xs, q):
    """Linear-interpolation percentile (the default of numpy.percentile); q in [0, 100]."""
    xs = sorted(xs)
    if not xs:
        return float('nan')
    k = (len(xs) - 1) * q / 100.0
    lo = int(math.floor(k))
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def median(xs):
    return percentile(xs, 50)


def paired_bootstrap(values, strata, repeats=BOOTSTRAP_REPEATS, seed=BOOTSTRAP_SEED, sort_strata=True):
    """Mean and percentile 95% interval of a per-map difference.

    Maps are resampled with replacement within each stratum (pattern x tier for Synthetic maps; a
    single stratum otherwise) and one generator seeded with ``seed`` supplies all draws. The
    endpoints depend on the order in which the strata are visited and on the order of the maps
    within a stratum, so every table script passes the maps in the order that was used for the
    manuscript: strata in sorted order by default, or in the order of their first appearance in
    ``strata`` when ``sort_strata`` is false.
    """
    import numpy as np
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    estimates = np.zeros(repeats)
    groups = {}
    for i, s in enumerate(strata):
        groups.setdefault(s, []).append(i)
    for label in (sorted(groups) if sort_strata else list(groups)):
        block = values[groups[label]]
        estimates += block[rng.integers(0, len(block), size=(repeats, len(block)))].sum(axis=1)
    estimates /= len(values)
    lo, hi = np.percentile(estimates, [2.5, 97.5])
    return float(values.mean()), float(lo), float(hi)


# ---------------------------------------------------------------- formatting
MINUS = '−'


def num(x, digits=2, sign=False):
    """Number as printed in the tables: thousands separators, fixed decimals, a true minus sign."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return '–'
    s = format(abs(x), ',.%df' % digits)
    if float(s.replace(',', '')) == 0:
        return s if not sign else '+' + s if x >= 0 else MINUS + s
    if x < 0:
        return MINUS + s
    return ('+' + s) if sign else s


def interval(m, lo, hi, digits=2):
    return '%s (%s, %s)' % (num(m, digits), num(lo, digits), num(hi, digits))


def _norm(text):
    text = str(text)
    for a, b in ((MINUS, '-'), ('–', '-'), ('—', '-'), (' ', ' '), (' ', ' '), (' ', ' ')):
        text = text.replace(a, b)
    return re.sub(r'\s+', '', text)


# ---------------------------------------------------------------- comparison with the manuscript
_VALUES = None


def expected(table, part=0):
    """Rows (lists of cell text) of a table as printed in the manuscript."""
    global _VALUES
    if _VALUES is None:
        _VALUES = read_json('results/manuscript_values.json')['tables']
    return _VALUES[table]['parts'][part]['rows']


class Report:
    """Collects recomputed cells and compares them with the printed table."""

    def __init__(self, table, part=0, title=''):
        self.table, self.part, self.title = table, part, title
        self.rows = expected(table, part)
        self.cells = []            # (row, column, recomputed text)
        self.notes = []
        self.explained = {}        # (row, column) -> reason for a difference that is understood

    def cell(self, row, column, text):
        self.cells.append((row, column, text))

    def row(self, row, texts, first_column=1):
        for k, text in enumerate(texts):
            if text is not None:
                self.cell(row, first_column + k, text)

    def find_row(self, *labels, start=0):
        """Index of the first row at or after ``start`` whose leading cells contain the given labels."""
        for i in range(start, len(self.rows)):
            cells = [_norm(c) for c in self.rows[i]]
            if all(any(_norm(lab) == c or _norm(lab) in c for c in cells[:max(2, len(labels) + 1)]) for lab in labels):
                return i
        raise KeyError('row %r not found in %s' % (labels, self.table))

    def note(self, text):
        self.notes.append(text)

    def explain(self, row, column, reason):
        """Record why a recomputed cell may differ from the printed one. Such a cell is reported
        separately and is not counted as an unexplained difference."""
        self.explained[(row, column)] = reason

    def finish(self, verbose=False):
        same = known = 0
        lines = []
        for row, column, text in self.cells:
            want = self.rows[row][column].replace('\n', ' ')
            ok = _norm(want) == _norm(text)
            same += ok
            reason = '' if ok else self.explained.get((row, column), '')
            known += bool(reason)
            if verbose or not ok:
                lines.append('  %s  row %-2d col %-2d  manuscript %-34s recomputed %-34s %s'
                             % ('ok  ' if ok else ('KNOWN' if reason else 'DIFF '), row, column, want, text,
                                reason or self.rows[row][0].replace('\n', ' ')[:28]))
        name = self.table + ('' if len(_VALUES[self.table]['parts']) == 1 else ' part %d' % (self.part + 1))
        differ = len(self.cells) - same - known
        print('%-22s %3d cells compared, %3d equal, %d differ%s%s'
              % (name, len(self.cells), same, differ,
                 ', %d differ for a known reason' % known if known else '', '  ' + self.title if self.title else ''))
        for line in lines:
            print(line)
        for n in self.notes:
            print('  note:', n)
        return differ
