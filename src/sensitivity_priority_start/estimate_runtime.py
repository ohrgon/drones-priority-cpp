#!/usr/bin/env python3
"""Estimate sensitivity evaluation hours from existing v1.2 timing medians. Prints only."""
import argparse
import csv
import heapq
import math
import statistics
import sys
from pathlib import Path

sys.dont_write_bytecode = True
from evaluate_native import catalog

EVALUATIONS = 280 * 6
TIMED_MAPS = 90
TIMING_CSV = Path('exp_SELECTION_PLANNING_TIME_CPU_v1_2/candidate_map_medians.csv')


def worker_hours(seconds, order, workers):
    # The supervisor gives an entire candidate to each worker, learned policies first.
    slots = [0.0] * workers
    for candidate in order:
        heapq.heapreplace(slots, slots[0] + seconds[candidate] * EVALUATIONS / 3600)
    return max(slots)


def read_measurements(path, order):
    samples = {candidate: {} for candidate in order if candidate != 'ratio-Strict'}
    if not path.exists():
        return samples
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:  # The coordinator can create an empty file while waiting.
            return samples
        if not {'candidate','map_id','wall_median_sec'} <= set(reader.fieldnames):
            raise ValueError('Timing CSV schema differs from planning-time v1.2.')
        for row in reader:
            candidate, mid = row['candidate'], row['map_id']
            if candidate not in samples or not mid or mid in samples[candidate]:
                raise ValueError(f'Unknown candidate, empty map ID or duplicate at CSV line {reader.line_num}.')
            sec = float(row['wall_median_sec'])
            if not math.isfinite(sec) or sec <= 0:
                raise ValueError(f'Invalid wall-clock median at CSV line {reader.line_num}.')
            samples[candidate][mid] = sec
    if len(set().union(*(row.keys() for row in samples.values()))) > TIMED_MAPS:
        raise ValueError('Found more than the 90 distinct v1.2 benchmark maps.')
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite-root', type=Path, default=Path.cwd())
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    order = [row['candidate_id'] for row in catalog()]
    order.sort(key=lambda name: 0 if '_seed' in name else 1)  # stable, matching run_queue.py
    timing_path = args.suite_root / TIMING_CSV
    print(f'Full run from scratch: {len(order)} candidates x {EVALUATIONS} evaluations. '
          f'{args.workers} parallel candidate workers. Input: {timing_path}')
    try:
        samples = read_measurements(timing_path, order)
    except (ValueError, OSError, csv.Error, TypeError) as exc:
        parser.exit(1, f'Invalid or unreadable timing data: {exc}\n')
    rates = {}
    missing = []
    for candidate in order:
        if candidate == 'ratio-Strict':
            continue
        values = samples[candidate]
        if len(values) < TIMED_MAPS:
            missing.append(f'{candidate} ({len(values)}/{TIMED_MAPS})')
        else:
            rates[candidate] = statistics.mean(values.values())
            print(f'  {candidate}: mean of 90 three-repeat map medians {rates[candidate]:.2f} s/evaluation')
    print('ratio-Strict has no direct timing. Its estimate uses straight as a proxy when available.')
    if missing:
        print('Full measured-input estimate pending. Missing timing coverage: ' + ', '.join(missing))
    else:
        rates['ratio-Strict'] = rates['straight']
        hours = worker_hours(rates, order, args.workers)
        print(f'Projected evaluation wall time after gate release: {hours:.2f} h (includes ratio-Strict proxy).')
    print('Uniform-rate scenarios from gate release (assumed seconds/evaluation -> evaluation hours):')
    for seconds in (5, 10, 20, 30):
        h = worker_hours(dict.fromkeys(order, seconds), order, args.workers)
        print(f'  {seconds} s -> {h:.2f} h')
    print('Timing maps are unperturbed Synthetic maps. OSM, perturbations and parallel CPU contention can change the rates. '
          'Gate wait, reference checks, map/model loads, result I/O, scheduler polling and final analysis are outside the projection.')


if __name__ == '__main__':
    main()
