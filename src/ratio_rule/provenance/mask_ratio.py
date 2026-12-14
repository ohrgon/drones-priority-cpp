# Rule `ratio` (protocol addendum 2, fixed 2026-12-01 16:44 KST) under the Strict (progress) mask, in the authors' simulator.
#   s(a) = min over unvisited mandatory u of [dt(h, a) + tau(a, u)] / w(u); smallest s wins;
#   ties (<= 1e-9): straight first, then up, right, down, left.
#   tau = turn-aware minimum time inside Omega without a mask (closed form on a rectangle; checked against Dijkstra below).
# Usage: python3 -I mask_ratio.py <vendor dir> <maps.npz> <identity csv> <out csv> [selftest]
import sys, csv, time, heapq, random
from multiprocessing import Pool
import numpy as np
VENDOR, MAPS, IDENT, OUT = sys.argv[1:5]
sys.path.insert(0, VENDOR)
from core_ch4 import ExperimentCore, ExperimentEnvConfig
PHYS = dict(grid_size=50, cell_size_m=16., v_straight=11.462, v_turn=5.670, step_budget_factor=5.,
            history_alpha=.96, initialization='priority_mass', mask_mode='progress')
MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))
TS, TR = 16. / 11.462, 16. / 5.670

def tau_closed(a, dr, dc):
    """Minimum time from a cell entered with heading a to the cells at offsets (dr, dc); arrays in, array out."""
    n = np.abs(dr) + np.abs(dc)
    ar, ac = MOVES[a]
    along = dr * ar + dc * ac            # displacement along the heading
    side = dr * ac - dc * ar             # displacement across the heading (sign irrelevant)
    k = np.where(side == 0, np.where(along > 0, 0, 1),      # collinear: ahead 0 turns, behind 1 turn (reversal move)
                 np.where(along > 0, 1, np.where(along == 0, 1, 2)))  # ahead-diagonal 1, exactly sideways 1, behind-diagonal 2
    k = np.where(n == 0, 0, k)
    return TS * n + (TR - TS) * k

def tau_dijkstra(h, w, r0, c0, a):
    dist = {}; pq = [(0., r0, c0, a)]
    while pq:
        d, r, c, hd = heapq.heappop(pq)
        if (r, c, hd) in dist: continue
        dist[(r, c, hd)] = d
        for b, (mr, mc) in enumerate(MOVES):
            nr, nc = r + mr, c + mc
            if 0 <= nr < h and 0 <= nc < w and (nr, nc, b) not in dist:
                heapq.heappush(pq, (d + (TS if b == hd else TR), nr, nc, b))
    out = np.full((h, w), np.inf)
    for (r, c, hd), d in dist.items(): out[r, c] = min(out[r, c], d)
    return out

def selftest():
    rng = random.Random(7); worst = 0.
    for _ in range(60):
        h, w = rng.randint(1, 9), rng.randint(1, 9); r0, c0, a = rng.randrange(h), rng.randrange(w), rng.randrange(4)
        ref = tau_dijkstra(h, w, r0, c0, a)
        rr, cc = np.mgrid[0:h, 0:w]
        got = tau_closed(a, rr - r0, cc - c0)
        worst = max(worst, float(np.abs(ref - got).max()))
    print('closed-form tau vs Dijkstra on 60 random rectangles: max abs difference', worst)
    assert worst < 1e-9

def choose_ratio(core, allowed, heading):
    r, c = core.drone_pos
    ur, uc = np.nonzero(core.uncovered_mask())
    w = core.weight_map[ur, uc].astype(float)
    best = None
    for a in allowed:
        nr, nc = r + MOVES[a][0], c + MOVES[a][1]
        val = float((((TS if a == heading else TR) + tau_closed(a, ur - nr, uc - nc)) / w).min())
        key = (0 if a == heading else 1, a)
        if best is None or val < best[0] - 1e-9 or (abs(val - best[0]) <= 1e-9 and key < best[1]):
            best = (val, key, a)
    return best[2]

def rollout(a_map, rec, policy):
    core = ExperimentCore(ExperimentEnvConfig(**PHYS))
    core.reset(a_map, start=(int(rec['start_r']), int(rec['start_c'])), heading=int(rec['start_heading']), seed=42, map_name=rec['map_id'])
    heading = int(rec['start_heading']); steps = 0; choices = 0
    while not (core._done or core.complete_at_reset):
        mask, phase = core.mask_details()
        allowed = [a for a in range(4) if mask[a]]
        if len(allowed) == 1: act = allowed[0]
        elif policy == 'straight': act = heading if heading in allowed else allowed[0]
        else: act = choose_ratio(core, allowed, heading); choices += 1
        core.step(int(act)); heading = int(act); steps += 1
    info = core.info(final=True)
    assert int(info['invalid_action_count']) == 0
    return bool(info['is_success']), float(info['mission_time_sec']), float(info['priority_weighted_first_visit_latency_sec']), steps, int(info['turn_count']), int(info['revisit_steps']), choices

def work(job):
    rec, a = job; t0 = time.time()
    out = dict(map_id=rec['map_id'], pattern=rec['pattern'], tier=rec['tier'], N=int(rec['active_cells']), H=int(rec['max_steps']))
    for policy in ('ratio', 'straight'):
        ok, T, L, steps, turns, rev, ch = rollout(a, rec, policy)
        out.update({policy + '_ok': int(ok), policy + '_T': T, policy + '_L': L, policy + '_steps': steps, policy + '_turns': turns, policy + '_revisit': rev})
        if policy == 'ratio': out['ratio_choice_steps'] = ch
    out['wall_sec'] = time.time() - t0
    return out

if __name__ == '__main__':
    selftest()
    z = np.load(MAPS); maps = {str(i): m for i, m in zip(z['ids'], z['maps'])}
    ident = sorted((r for r in csv.DictReader(open(IDENT, encoding='utf-8-sig'))), key=lambda r: r['map_id'])
    jobs = [(r, maps[r['map_id']]) for r in ident if r['map_id'] in maps]
    print('jobs', len(jobs), flush=True); rows = []
    with Pool(2) as pool:
        for i, o in enumerate(pool.imap(work, jobs), 1):
            rows.append(o)
            if i % 60 == 0 or i == len(jobs): print(f'[{i}/{len(jobs)}]', flush=True)
    with open(OUT, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print('saved', OUT, len(rows))
