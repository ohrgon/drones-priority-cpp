"""Generate the replication map set with the authors' original generator and a new seed, and write its manifest.
Same call sequence as the original set (which reproduces all 900 historical hashes with seed 42); only the seed differs.
Usage: python3 -I gen_newmaps_manifest.py <generator.py> <seed> <existing maps900.npz> <out manifest.csv> <out maps.npz>
"""
import sys, csv, hashlib, importlib.util
from pathlib import Path
import numpy as np
gen_path, seed, old_npz, out_csv, out_npz = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
assert hashlib.sha256(gen_path.read_bytes()).hexdigest() == '0ce1c1177a36430362fadbda80e5274c74e133f24162921af0af60f448cac011'
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location('historical_generator', gen_path)
G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
PATTERNS = ("uniform_random", "uniform_lattice", "checkerboard_sparse", "single_cluster", "multi_cluster", "perlin_patch",
            "perlin_ridge", "directional_gradient", "band_gradient", "radial_decay", "ring_loop", "crescent_open_ring",
            "linear_corridor", "branching_corridor", "serpentine_corridor", "barrier_split", "island_chain", "edge_frame")
assert tuple(G.PATTERNS) == PATTERNS and G.SPLITS == ['train', 'test'] and G.TIERS == ['tier1', 'tier2', 'tier3', 'tier4', 'tier5']
def array_sha(a):
    a = np.ascontiguousarray(a, dtype=np.uint8)
    return hashlib.sha256(np.asarray(a.shape, dtype='<i8').tobytes() + a.tobytes()).hexdigest()
old = np.load(old_npz, allow_pickle=True); old_sha = {array_sha(m) for m in old['maps']}
rng = np.random.default_rng(seed); rows = []; maps = []; unused = 0
for pattern in PATTERNS:
    for tier in G.TIERS:
        for split in G.SPLITS:
            for index in range(10):
                active, meta = G.generate_one_active_map(pattern, tier, rng, active_min=25, active_max=49, force_span=True)
                full = np.ascontiguousarray(G.embed_active(active), dtype=np.uint8)
                if split != 'test':
                    unused += 1; continue
                h, w = meta['active_hw']
                ys, xs = np.nonzero(full > 0)
                rows.append(dict(name=f"syn50_rep{seed}_{pattern}_{tier}_{index:03d}_active{h}x{w}.npy", pattern=pattern, tier=tier, index=index,
                                 active_h=h, active_w=w, active_cells=int((full > 0).sum()), bbox_h=int(ys.max() - ys.min() + 1), bbox_w=int(xs.max() - xs.min() + 1),
                                 total_priority=int(full.sum()), shape='x'.join(map(str, full.shape)), sha256=array_sha(full)))
                maps.append(full)
shas = [r['sha256'] for r in rows]
print('numpy', np.__version__, '| seed', seed, '| kept', len(rows), '| generated but unused (train split)', unused)
print('duplicate hashes within new set:', len(shas) - len(set(shas)), '| collisions with the existing 900 evaluation maps:', len(set(shas) & old_sha))
with open(out_csv, 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
np.savez_compressed(out_npz, names=np.array([r['name'] for r in rows]), maps=np.stack(maps))
import collections
n = collections.defaultdict(list)
for r in rows: n[r['tier']].append(r['active_cells'])
for t in sorted(n): print(' ', t, 'maps', len(n[t]), 'N min/median/max', min(n[t]), int(np.median(n[t])), max(n[t]))
print('priority values present:', sorted(set(int(v) for m in maps for v in np.unique(m))))
