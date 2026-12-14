#!/usr/bin/env python3
"""Recompute the values plotted in the figures and write them as CSV files.

    python scripts/figure_data.py                     all figures, written to results/figure_data/
    python scripts/figure_data.py --figure "Figure 3" one figure
    python scripts/figure_data.py --output DIR        another output folder

The statements printed for each figure are the counts and switching points quoted in the captions
and in the text. Figures 1, S1 and S5 are drawings or maps without computed values.
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from tables import figures  # noqa: E402
from tables.common import ROOT  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--figure', action='append', help='figure to recompute, e.g. "Figure S3" (repeatable)')
    parser.add_argument('--output', default=os.path.join(ROOT, 'results', 'figure_data'))
    args = parser.parse_args()
    wanted = args.figure or list(figures.FIGURES)
    os.makedirs(args.output, exist_ok=True)
    for name in wanted:
        header, rows, statements = figures.FIGURES[name]()
        target = os.path.join(args.output, name.lower().replace(' ', '_') + '.csv')
        with open(target, 'w', newline='') as f:
            writer = csv.writer(f, lineterminator='\n')
            writer.writerow(header)
            writer.writerows(rows)
        print('%-10s %4d rows -> %s' % (name, len(rows), os.path.relpath(target, ROOT)))
        for s in statements:
            print('  ' + s)
    return 0


if __name__ == '__main__':
    sys.exit(main())
