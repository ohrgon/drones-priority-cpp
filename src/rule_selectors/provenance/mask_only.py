# How much of Strict PPO's result comes from the progress mask itself?
# Non-learned policies that only break ties among the actions the Strict (progress) mask allows,
# run in the authors' simulator (mask_mode='progress') on the historical Test maps and initial conditions.
import sys, csv, json, math, time
from multiprocessing import Pool
import numpy as np
VENDOR, MAPS, IDENT, OUT, PER_GROUP = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
sys.path.insert(0, VENDOR)
from core_ch4 import ExperimentCore, ExperimentEnvConfig
PHYS = dict(grid_size=50, cell_size_m=16., v_straight=11.462, v_turn=5.670, step_budget_factor=5.,
            history_alpha=.96, initialization='priority_mass', mask_mode='progress')
MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))

def choose(core, mask, phase, heading, policy, rng):
    allowed = [a for a in range(4) if mask[a]]
    if len(allowed) == 1: return allowed[0]
    if policy == 'random': return int(rng.choice(allowed))
    if policy == 'first': return allowed[0]                      # fixed order up, right, down, left
    if policy == 'straight':                                     # keep heading when allowed, else fixed order
        return heading if heading in allowed else allowed[0]
    if policy == 'priority':                                     # highest-priority adjacent new cell, then keep heading
        if phase == 'direct':
            r, c = core.drone_pos
            best = max(allowed, key=lambda a: (int(core.weight_map[r+MOVES[a][0], c+MOVES[a][1]]), a == heading, -a))
            return best
        return heading if heading in allowed else allowed[0]
    raise ValueError(policy)

def rollout(a, rec, policy, seed):
    core = ExperimentCore(ExperimentEnvConfig(**PHYS))
    core.reset(a, start=(int(rec['start_r']), int(rec['start_c'])), heading=int(rec['start_heading']), seed=42, map_name=rec['map_id'])
    rng = np.random.default_rng(seed); heading = int(rec['start_heading']); multi = 0; steps = 0
    while not (core._done or core.complete_at_reset):
        mask, phase = core.mask_details()
        multi += int(mask.sum() > 1)
        act = choose(core, mask, phase, heading, policy, rng)
        core.step(int(act)); heading = int(act); steps += 1
    info = core.info(final=True)
    return bool(info['is_success']), float(info['mission_time_sec']), float(info['priority_weighted_first_visit_latency_sec']), steps, multi, int(info['invalid_action_count'])

def work(job):
    rec, a = job; t0 = time.time(); out = dict(map_id=rec['map_id'], pattern=rec['pattern'], tier=rec['tier'], N=int(rec['active_cells']), H=int(rec['max_steps']))
    for policy, seeds in (('straight', (0,)), ('priority', (0,)), ('first', (0,)), ('random', (1, 2, 3))):
        res = [rollout(a, rec, policy, s) for s in seeds]
        assert all(r[5] == 0 for r in res)
        out.update({policy+'_ok': sum(r[0] for r in res)/len(res), policy+'_T': float(np.mean([r[1] for r in res])), policy+'_L': float(np.mean([r[2] for r in res])),
                    policy+'_steps': float(np.mean([r[3] for r in res])), policy+'_choice_share': float(np.mean([r[4]/max(1, r[3]) for r in res]))})
    out['wall_sec'] = time.time()-t0
    return out

if __name__ == '__main__':
    z = np.load(MAPS); maps = {str(i): m for i, m in zip(z['ids'], z['maps'])}
    ident = sorted((r for r in csv.DictReader(open(IDENT, encoding='utf-8-sig')) if r['source'] == 'synthetic'), key=lambda r: r['map_id'])
    seen = {}; jobs = []
    for r in ident:
        k = (r['pattern'], r['tier']); seen[k] = seen.get(k, 0)+1
        if seen[k] <= PER_GROUP: jobs.append((r, maps[r['map_id']]))
    print('jobs', len(jobs), flush=True); rows = []
    with Pool(2) as pool:
        for i, o in enumerate(pool.imap(work, jobs), 1):
            rows.append(o)
            if i % 10 == 0 or i == len(jobs):
                print(f'[{i}/{len(jobs)}] {o["map_id"].split("/")[-1]} straight T {o["straight_T"]:.0f} L {o["straight_L"]:.0f} | random T {o["random_T"]:.0f} L {o["random_L"]:.0f} ok {o["random_ok"]:.2f} ({o["wall_sec"]:.0f}s)', flush=True)
    with open(OUT, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print('saved', OUT, len(rows))
