# Robustness of the keep-heading rule under the Strict (progress) mask:
#  (1) different fallbacks when the current heading is not allowed, (2) the Validation maps (not used when the rule was picked).
# Runs in the authors' simulator with the historical initial conditions; metrics come from the simulator's own info().
import sys, csv, time
from multiprocessing import Pool
import numpy as np
VENDOR, MAPS, IDENT, OUT, MODE = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
sys.path.insert(0, VENDOR)
from core_ch4 import ExperimentCore, ExperimentEnvConfig
PHYS = dict(grid_size=50, cell_size_m=16., v_straight=11.462, v_turn=5.670, step_budget_factor=5.,
            history_alpha=.96, initialization='priority_mass', mask_mode='progress')
MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))

def choose(core, mask, phase, heading, policy, rng):
    allowed = [a for a in range(4) if mask[a]]
    if len(allowed) == 1: return allowed[0]
    if policy == 'random': return int(rng.choice(allowed))
    if policy == 'first': return allowed[0]
    if policy == 'priority':
        if phase == 'direct':
            r, c = core.drone_pos
            return max(allowed, key=lambda a: (int(core.weight_map[r+MOVES[a][0], c+MOVES[a][1]]), a == heading, -a))
        return heading if heading in allowed else allowed[0]
    # keep-heading family: go straight when allowed, otherwise the named fallback
    if heading in allowed: return heading
    if policy == 'straight': return allowed[0]            # fixed order up, right, down, left
    if policy == 'straight_rev': return allowed[-1]       # fixed order left, down, right, up
    if policy == 'straight_right': order = ((heading+1) % 4, (heading-1) % 4, (heading+2) % 4)
    elif policy == 'straight_left': order = ((heading-1) % 4, (heading+1) % 4, (heading+2) % 4)
    elif policy == 'straight_rand': return int(rng.choice(allowed))
    else: raise ValueError(policy)
    return next(a for a in order if a in allowed)

def rollout(a, rec, policy, seed):
    core = ExperimentCore(ExperimentEnvConfig(**PHYS))
    core.reset(a, start=(int(rec['start_r']), int(rec['start_c'])), heading=int(rec['start_heading']), seed=42, map_name=rec['map_id'])
    rng = np.random.default_rng(seed); heading = int(rec['start_heading']); steps = 0
    while not (core._done or core.complete_at_reset):
        mask, phase = core.mask_details()
        act = choose(core, mask, phase, heading, policy, rng)
        core.step(int(act)); heading = int(act); steps += 1
    info = core.info(final=True)
    assert int(info['invalid_action_count']) == 0
    return bool(info['is_success']), float(info['mission_time_sec']), float(info['priority_weighted_first_visit_latency_sec']), steps, int(info['turn_count']), int(info['revisit_steps'])

PLAN = {'test_variants': (('straight', (0,)), ('straight_rev', (0,)), ('straight_right', (0,)), ('straight_left', (0,)), ('straight_rand', (11, 12, 13))),
        'validation': (('straight', (0,)), ('straight_rev', (0,)), ('straight_right', (0,)), ('straight_left', (0,)), ('straight_rand', (11, 12, 13)),
                       ('priority', (0,)), ('first', (0,)), ('random', (1, 2, 3)))}[MODE]

def work(job):
    rec, a = job; t0 = time.time()
    out = dict(map_id=rec['map_id'], pattern=rec['pattern'], tier=rec['tier'], N=int(rec['active_cells']), H=int(rec['max_steps']))
    for policy, seeds in PLAN:
        res = [rollout(a, rec, policy, s) for s in seeds]
        out.update({policy+'_ok': sum(r[0] for r in res)/len(res), policy+'_T': float(np.mean([r[1] for r in res])), policy+'_L': float(np.mean([r[2] for r in res])),
                    policy+'_steps': float(np.mean([r[3] for r in res])), policy+'_turns': float(np.mean([r[4] for r in res])), policy+'_revisit': float(np.mean([r[5] for r in res]))})
    out['wall_sec'] = time.time()-t0
    return out

if __name__ == '__main__':
    z = np.load(MAPS); maps = {str(i): m for i, m in zip(z['ids'], z['maps'])}
    ident = sorted((r for r in csv.DictReader(open(IDENT, encoding='utf-8-sig')) if r['source'] == 'synthetic'), key=lambda r: r['map_id'])
    jobs = [(r, maps[r['map_id']]) for r in ident]
    print(MODE, 'jobs', len(jobs), flush=True); rows = []
    with Pool(2) as pool:
        for i, o in enumerate(pool.imap(work, jobs), 1):
            rows.append(o)
            if i % 60 == 0 or i == len(jobs): print(f'[{i}/{len(jobs)}]', flush=True)
    with open(OUT, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print('saved', OUT, len(rows))
