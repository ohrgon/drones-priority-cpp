#!/usr/bin/env python3
"""Recompute the tables of the article and its Supplementary Materials from the files in this
repository and compare every recomputed cell with the published one.

    python scripts/reproduce.py --list
    python scripts/reproduce.py --table "Table 4" --table "Table S36"
    python scripts/reproduce.py --all
    python scripts/reproduce.py --all --verbose      # print every cell, not only the differing ones

The published cells are stored in results/manuscript_values.json. A table is reproduced when
every compared cell is equal as text at the published precision. The exit status is the number of
tables with at least one differing cell.
"""
import argparse
import importlib
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MODULES = ('selection', 'test_sets', 'three_seed', 'ablations', 'selectors', 'admissibility', 'timing',
           'sensitivity', 'motion', 'flight')


def registry():
    tables = {}
    for name in MODULES:
        try:
            module = importlib.import_module('tables.' + name)
        except ImportError as error:
            if 'tables.' + name not in str(error):
                raise
            continue
        for table, function in module.TABLES.items():
            tables[table] = (name, function)
    return tables


def order(table):
    number = table.split()[-1]
    return (number.startswith('S'), int(number.lstrip('S')))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--table', action='append', default=[], help='table to recompute, e.g. "Table S36"')
    parser.add_argument('--all', action='store_true', help='recompute every table that has a script')
    parser.add_argument('--list', action='store_true', help='list the tables that have a script')
    parser.add_argument('--verbose', action='store_true', help='print every compared cell')
    args = parser.parse_args()
    tables = registry()
    if args.list:
        for table in sorted(tables, key=order):
            print('%-10s scripts/tables/%s.py' % (table, tables[table][0]))
        return 0
    wanted = sorted(tables, key=order) if args.all else args.table
    if not wanted:
        parser.print_help()
        return 0
    failed = 0
    for table in wanted:
        if table not in tables:
            print('%-22s no script (see results/TABLE_SOURCE_MAP.json)' % table)
            failed += 1
            continue
        start = time.time()
        differing = sum(report.finish(args.verbose) for report in tables[table][1]())
        failed += differing > 0
        if args.verbose:
            print('  %.1f s' % (time.time() - start))
    print('tables with differing cells: %d of %d' % (failed, len(wanted)))
    return failed


if __name__ == '__main__':
    sys.exit(main())
