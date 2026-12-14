#!/usr/bin/env python3
"""Regenerate the 900 maps of the Synthetic Confirmation set.

The set was produced with the map generator of Section 4.1.1
(src/map_generator/generate_synthetic_50x50_best_patterns.py) and generator seed 20261201:
for each of the 18 patterns and the five density tiers, the generator is called in its usual
order and the ten maps of its second split are kept (10 x 90 = 900 maps).

    python scripts/generate_confirmation_maps.py                compare with data/synthetic/confirmation
    python scripts/generate_confirmation_maps.py --output DIR   also write the maps as .npy files

The comparison uses the stored maps and the generator manifest
(results/confirmation_set/confirmation_maps_generator_manifest.csv). The stream of random numbers
of numpy.random.default_rng can differ between NumPy versions; the script reports the result of
the comparison.
"""
import argparse
import csv
import hashlib
import importlib.util
import os
import sys
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GENERATOR = os.path.join(ROOT, 'src', 'map_generator', 'generate_synthetic_50x50_best_patterns.py')
MANIFEST = os.path.join(ROOT, 'results', 'confirmation_set', 'confirmation_maps_generator_manifest.csv')
STORED = os.path.join(ROOT, 'data', 'synthetic', 'confirmation')
SEED = 20261201


def load_generator():
    try:
        import matplotlib  # noqa: F401  (the generator uses it only for preview images)
    except ImportError:
        stub = types.ModuleType('matplotlib')
        stub.use = lambda *a, **k: None
        stub.pyplot = types.ModuleType('matplotlib.pyplot')
        sys.modules['matplotlib'], sys.modules['matplotlib.pyplot'] = stub, stub.pyplot
    spec = importlib.util.spec_from_file_location('map_generator', GENERATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def array_hash(a):
    a = np.ascontiguousarray(a, dtype=np.uint8)
    return hashlib.sha256(np.asarray(a.shape, dtype='<i8').tobytes() + a.tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', help='folder in which to write the regenerated maps')
    args = parser.parse_args()
    G = load_generator()
    rng = np.random.default_rng(SEED)
    maps = []
    for pattern in G.PATTERNS:
        for tier in G.TIERS:
            for split in G.SPLITS:
                for index in range(10):
                    active, meta = G.generate_one_active_map(pattern, tier, rng, active_min=25, active_max=49, force_span=True)
                    if split != 'test':
                        continue
                    full = np.ascontiguousarray(G.embed_active(active), dtype=np.uint8)
                    h, w = meta['active_hw']
                    maps.append(('syn50_rep%d_%s_%s_%03d_active%dx%d.npy' % (SEED, pattern, tier, index, h, w), pattern, tier, full))
    with open(MANIFEST, encoding='utf-8', newline='') as f:
        manifest = {r['name']: r['sha256'] for r in csv.DictReader(f)}
    in_manifest = sum(1 for name, _, _, a in maps if manifest.get(name) == array_hash(a))
    stored = 0
    for name, pattern, tier, a in maps:
        p = os.path.join(STORED, pattern, tier, 'all_weight_map', name)
        stored += os.path.exists(p) and np.array_equal(np.load(p), a)
    print('NumPy %s: %d maps generated; %d identical to the manifest (name and array hash); %d identical to the stored maps'
          % (np.__version__, len(maps), in_manifest, stored))
    if args.output:
        for name, pattern, tier, a in maps:
            folder = os.path.join(args.output, pattern, tier, 'all_weight_map')
            os.makedirs(folder, exist_ok=True)
            np.save(os.path.join(folder, name), a)
        print('written to', args.output)
    return 0 if in_manifest == len(maps) == stored else 1


if __name__ == '__main__':
    sys.exit(main())
