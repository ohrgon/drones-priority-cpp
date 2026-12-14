"""The published policy of ref. [13] (ppo_grid_model.zip, final model of the 20M run) applied as it is to the present benchmark.
Environment: the authors' current simulator (core_ch4.ExperimentCore, Strict mask, common start, time model, H = ceil(5N)).
Observation: rebuilt exactly as grid_env_wrapped_50_new5.GridEnv._get_state() does (position, visited cells * tanh(R / 20),
weight / max weight), with R = number of moves into an already visited cell and the start cell visited at reset.
Action: arg max of the policy logits over the moves the Strict mask allows (the mask equals the mask_fn of [13] in non-terminal
states; checked separately). Action codes: model 0 up, 1 down, 2 left, 3 right; simulator 0 up, 1 right, 2 down, 3 left.
Maps: either an .npz with arrays "ids" and "maps", or "-" to load each map from the "path" column of the identity csv
(np.load without pickle; relative paths are taken from the working directory).
Identity csv columns used: map_id, split, pattern, tier, active_cells, max_steps, start_r, start_c, start_heading [, path].
The model must be an SB3 zip with the network of train_ppo50_new5.py (MyNatureCNN + 64-64 policy head); it is read without unpickling.
Usage: python3 -I kjrs13_zero_shot.py <tools dir> <vendor dir> <maps.npz or -> <identity csv> <model.zip> <out csv>"""
import sys, csv, time, hashlib
from multiprocessing import Pool
import numpy as np
TOOLS, VENDOR, MAPS, IDENT, MODEL, OUT = sys.argv[1:7]
sys.path.insert(0, TOOLS); import sb3_safe as S
sys.path.insert(0, VENDOR)
from core_ch4 import ExperimentCore, ExperimentEnvConfig
PHYS = dict(grid_size=50, cell_size_m=16., v_straight=11.462, v_turn=5.670, step_budget_factor=5.,
            history_alpha=.96, initialization='priority_mass', mask_mode='progress')
MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))
TO_MODEL = (0, 3, 1, 2)                    # simulator action -> model action

class Fast:
    """Same network as sb3_safe.Policy, with the convolutions written as matrix products (float64)."""
    def __init__(self, sd):
        g = lambda k: np.asarray(sd[k], dtype=np.float64); p = 'features_extractor.'
        self.cw = [g(p + f'cnn.{i}.weight') for i in (0, 2, 4)]; self.cb = [g(p + f'cnn.{i}.bias') for i in (0, 2, 4)]
        self.cm = [w.reshape(w.shape[0], -1).T.copy() for w in self.cw]; self.st = (4, 2, 1)
        self.lw, self.lb = g(p + 'linear.0.weight'), g(p + 'linear.0.bias')
        self.pw = [g(f'mlp_extractor.policy_net.{i}.weight') for i in (0, 2)]; self.pb = [g(f'mlp_extractor.policy_net.{i}.bias') for i in (0, 2)]
        self.aw, self.ab = g('action_net.weight'), g('action_net.bias')
    def logits(self, obs):
        x = np.asarray(obs, dtype=np.float64)
        for w, m, b, s in zip(self.cw, self.cm, self.cb, self.st):
            k = w.shape[2]
            win = np.lib.stride_tricks.sliding_window_view(x, (k, k), axis=(1, 2))[:, ::s, ::s]        # (C, H', W', k, k)
            hh, ww = win.shape[1], win.shape[2]
            cols = win.transpose(1, 2, 0, 3, 4).reshape(hh * ww, -1)                                     # (H'W', C k k)
            x = np.maximum(cols @ m + b, 0).T.reshape(w.shape[0], hh, ww)
        f = np.maximum(self.lw @ x.reshape(-1) + self.lb, 0)
        for w, b in zip(self.pw, self.pb): f = np.tanh(w @ f + b)
        return self.aw @ f + self.ab

_POL = None
def pol():
    global _POL
    if _POL is None: _POL = Fast(S.load_state_dict(MODEL))
    return _POL

def state13(wmap32, max_w, pos, visited, repeats):
    weight_layer = np.where(wmap32 > 0, wmap32 / max_w, 0.0)
    drone = np.zeros(wmap32.shape, dtype=np.float32); drone[pos] = 1.0
    rep = np.zeros(wmap32.shape, dtype=np.float32); rep[visited] = np.tanh(repeats / 20.0).astype(np.float32)
    return np.stack([drone, rep, weight_layer], axis=0).astype(np.float32)

def rollout(a_map, rec, start=None):
    core = ExperimentCore(ExperimentEnvConfig(**PHYS))
    s = (int(rec['start_r']), int(rec['start_c'])) if start is None else start
    core.reset(a_map, start=s, heading=int(rec['start_heading']), seed=42, map_name=rec['map_id'])
    w32 = a_map.astype(np.float32).copy(); w32[w32 == 0] = -1
    max_w = np.clip(w32[w32 > 0].max() if np.any(w32 > 0) else 1.0, 1.0, None)
    visited = np.zeros(a_map.shape, dtype=bool); visited[s] = True; repeats = 0
    steps = choices = 0; gap = np.inf; p = pol(); acts = []
    while not (core._done or core.complete_at_reset):
        mask, phase = core.mask_details()
        allowed = [a for a in range(4) if mask[a]]
        if len(allowed) == 1: act = allowed[0]
        else:
            lg = p.logits(state13(w32, max_w, tuple(int(v) for v in core.drone_pos), visited, repeats))
            order = sorted(allowed, key=lambda a: (-lg[TO_MODEL[a]], TO_MODEL[a]))
            act = order[0]; gap = min(gap, float(lg[TO_MODEL[order[0]]] - lg[TO_MODEL[order[1]]])); choices += 1
        core.step(int(act)); steps += 1; acts.append(int(act))
        r, c = (int(v) for v in core.drone_pos)
        if visited[r, c]: repeats += 1
        else: visited[r, c] = True
    info = core.info(final=True)
    assert int(info['invalid_action_count']) == 0
    return dict(ok=int(bool(info['is_success'])), T=float(info['mission_time_sec']), L=float(info['priority_weighted_first_visit_latency_sec']),
                steps=steps, turns=int(info['turn_count']), revisit=int(info['revisit_steps']), choice_steps=choices, min_gap=gap, repeats13=repeats), acts

def work(job):
    rec, a = job; t0 = time.time()
    res, acts = rollout(a, rec)
    out = dict(map_id=rec['map_id'], split=rec.get('split', ''), pattern=rec.get('pattern', ''), tier=rec.get('tier', ''), N=int(rec['active_cells']), H=int(rec['max_steps']),
               weights_sha256=hashlib.sha256(np.ascontiguousarray(a, dtype=np.uint8).tobytes()).hexdigest())
    assert int((a > 0).sum()) == out['N'], 'number of mandatory cells differs from the identity table'
    assert res['steps'] <= out['H'] or not res['ok'], 'route longer than the action limit H'  # a longer route would count as a failure in the benchmark

    out.update({'kjrs13_' + k: v for k, v in res.items()}); out['actions'] = ''.join(map(str, acts)); out['wall_sec'] = time.time() - t0
    return out

def selftest():
    # the fast network equals the reference implementation on stored observations
    sd = S.load_state_dict(MODEL); ref = S.Policy(sd); fast = Fast(sd); rng = np.random.default_rng(5); worst = 0.0
    obs0 = S.decode_array(S.read_data(MODEL)['_last_obs'])[0]
    for i in range(40):
        o = obs0 if i == 0 else rng.random((3, 50, 50)).astype(np.float32) * (rng.random((3, 50, 50)) > 0.5)
        worst = max(worst, float(np.abs(ref.logits_value(o)[0] - fast.logits(o)).max()))
    print('fast network vs reference network, max abs logit difference on 40 observations:', worst); assert worst < 1e-9

if __name__ == '__main__':
    selftest()
    ident = sorted((r for r in csv.DictReader(open(IDENT, encoding='utf-8-sig'))), key=lambda r: r['map_id'])
    if MAPS == '-':
        jobs = [(r, np.load(r['path'], allow_pickle=False)) for r in ident]
    else:
        z = np.load(MAPS, allow_pickle=False); maps = {str(i): m for i, m in zip(z['ids'], z['maps'])}
        jobs = [(r, maps[r['map_id']]) for r in ident if r['map_id'] in maps]
    for r, m in jobs: assert m.shape == (50, 50) and m.min() >= 0, 'unexpected map array'
    print('model', MODEL.split('/')[-1], 'sha256', hashlib.sha256(open(MODEL, 'rb').read()).hexdigest(), flush=True)
    print('jobs', len(jobs), flush=True); rows = []; t0 = time.time()
    with Pool(2) as pool:
        for i, o in enumerate(pool.imap(work, jobs), 1):
            rows.append(o)
            if i % 60 == 0 or i == len(jobs): print(f'[{i}/{len(jobs)}] {time.time() - t0:.0f}s', flush=True)
    with open(OUT, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print('saved', OUT, len(rows))
