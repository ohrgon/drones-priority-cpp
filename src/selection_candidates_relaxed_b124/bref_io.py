"""Read-only authentication and atomic result storage for the fixed B124 40M run."""
from __future__ import annotations
import csv, gzip, hashlib, io, json, math, os, sys
from collections import Counter
from copy import deepcopy
from pathlib import Path
import b124_native_support as U
import ch5_common as C

sys.dont_write_bytecode = True
PACKAGE = Path(__file__).resolve().parent
VERSION = 'B124_COST11_beta05_40M_common_refinement_v1_20261004'
STEP = 40_001_536
BUDGETS = (1, 2, 4)
TRAIN_DEFAULT = 'chapter4_COST11_B124_beta05_40M_CP5M_VAL1M_nativefix_seed42'
OUT_DEFAULT = 'chapter5_B124_40M_COMMON_REFINEMENT_VAL180_TEST1220_v1'
FEATURE = 'nrg1_c3nt_cost5_features.py'
need, read, sha, safe, digest = U.require, U.read, U.sha, U.safe, U.digest
write, freeze, csvwrite, rows, lock = U.write, U.freeze, U.csv_write, U.rows, U.lock
flag, number = U.truth, U.number
near = C.near


def at(root, p):
    p = Path(p).expanduser()
    return (p if p.is_absolute() else Path(root)/p).resolve()


def relpaths(p, root, oldroot):
    p, root, oldroot = Path(p), Path(root), Path(oldroot)
    result = []
    try: result.append(root/p.relative_to(oldroot))
    except ValueError: pass
    token = '/uav_chapter4_suite_v2/'
    if token in str(p): result.append(root/str(p).split(token, 1)[1])
    if not p.is_absolute(): result.append(root/p)
    result.append(p)
    return list(dict.fromkeys(x.resolve() for x in result))


def protected_add(protected, p):
    p = Path(p).resolve()
    need(p.is_file(), 'Required input missing: '+str(p))
    h = sha(p)
    need(str(p) not in protected or protected[str(p)] == h, 'Input changed during inspection: '+str(p))
    protected[str(p)] = h
    return h


def code_hashes():
    paths = list(PACKAGE.glob('*.py')) + list((PACKAGE/'ch5_vendor').glob('*.py'))
    paths += [p for p in (PACKAGE/'reference').iterdir() if p.is_file()]
    return {str(p.relative_to(PACKAGE)):sha(p) for p in sorted(paths)}


def gzrows(path):
    with gzip.open(path, 'rt', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def domain(r):
    if r['source'] == 'synthetic' and r['split'] == 'validation': return 'Validation180'
    if r['source'] == 'synthetic' and r['split'] == 'test': return 'Synthetic720'
    if r['source'] == 'osm' and r['split'] == 'test': return 'OSM500'
    raise RuntimeError('Unsupported evaluation partition: '+str((r.get('source'),r.get('split'))))


def validation_identity(r):
    # The original native initializer's pair ID; map SHA, not file name, controls the seed.
    data = [r['map_sha256'], 'priority_mass', 0, 20260907,
            [int(r['start_r']), int(r['start_c'])], int(r['start_heading'])]
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def validate_expected(r, B, target):
    need(int(r['effective_B']) == B and number(r['beta']) == .5, 'Wrong B/beta in Raw source')
    need(int(r['checkpoint_step']) == STEP and int(r['nominal_m']) == 40, 'Not the requested 40M Raw source')
    need(r['checkpoint_sha256'] == target['sha256'], 'Raw source checkpoint hash mismatch')
    need(r['model'] == f'B{B}' and r['mask_mode'] == 'relaxed', 'Not the B124 experiment')
    need(r['nrg_version'] == 'nrg1_cnn3_noclock_externalcap_cost11_sweep_v1_20260926', 'Wrong native Raw version')
    need(number(r['c3nt_cost_multiplier']) == 11 and number(r['c3nt_normalization_step_factor']) == 5, 'Wrong COST11 normalization')
    need(int(r['detour_budget_max']) == B, 'Wrong Raw budget capacity')
    need(int(r['max_steps']) == math.ceil(5*int(r['active_cells'])), 'Wrong Raw horizon')
    need(flag(r['raw_only']) and not flag(r['connection_refinement']), 'Reference must be original Stage 1 Raw')
    need(flag(r['deterministic']) and r['initial_pair_id'] == validation_identity(r), 'Initial-condition identity mismatch')
    need(int(r['invalid_action_count']) == 0, 'Invalid original movement')
    near(r['time_straight_sec'], 16/11.462, 'Straight time')
    near(r['time_turn_sec'], 16/5.67, 'Turn time')
    near(r[C.T], int(r['move_straight_count'])*float(r['time_straight_sec'])+
         int(r['turn_count'])*float(r['time_turn_sec']), 'Raw time accounting')
    need(int(r['steps']) == int(r['move_straight_count'])+int(r['turn_count']), 'Move count')
    if flag(r['is_success']):
        need(number(r[C.LW]) is not None and 0 <= float(r[C.LW]) <= float(r[C.T])+2e-6, 'Missing successful Lw')
        near(r['coverage_pct'], 100, 'Successful coverage')
    else:
        need(number(r[C.LW]) is None and r['termination_reason'] == 'external_step_cap' and
             int(r['steps']) == int(r['max_steps']), 'Failed Raw must retain cap and undefined Lw')
    domain(r)


def reference_data():
    targets = read(PACKAGE/'reference/checkpoint_targets.json')
    rr = gzrows(PACKAGE/'reference/uploaded_final40M_raw.csv.gz')
    grouped = {}
    for B in BUDGETS:
        rs = [r for r in rr if r['model'] == f'B{B}']
        need(len(rs) == 1400 and len({r['map_id'] for r in rs}) == 1400, 'Reference must contain 1400 unique maps per B')
        need(Counter(domain(r) for r in rs) == {'Validation180':180, 'Synthetic720':720, 'OSM500':500}, 'Reference partitions changed')
        for r in rs: validate_expected(r, B, targets[f'B{B}'])
        grouped[f'B{B}'] = {r['map_id']:r for r in rs}
    return targets, grouped


def compare_metrics(r, old):
    for k in ('map_id','map_sha256','initial_pair_id','checkpoint_sha256','source','split','pattern','tier'):
        need(str(r[k]) == str(old[k]), 'Raw identity differs: '+k)
    for k in ('effective_B','beta','checkpoint_step','nominal_m','start_r','start_c','start_heading',
              C.T,C.LW,'steps','max_steps','active_cells','coverage_pct','turn_count','move_straight_count',
              'revisit_steps','zero_transit_steps','path_length_m','time_straight_sec','time_turn_sec',
              'c3nt_cost_multiplier','nrg_detour_steps','nrg_detour_ratio','total_priority_mass',
              'covered_priority_ratio','priority_arrival_25_sec','priority_arrival_50_sec','priority_arrival_75_sec','priority_arrival_90_sec'):
        near(r.get(k), old.get(k), 'Same-checkpoint Raw reproduction '+k)
    for k in ('is_success','c3nt_terminated','c3nt_truncated'):
        need(flag(r[k]) == flag(old[k]), 'Raw termination/success changed: '+k)
    for k in ('termination_reason','c3nt_stop_kind'):
        need(r[k] == old[k], 'Raw stop kind changed: '+k)
    return dict(status='same_40M_Raw_matches_uploaded_original', compared=True,
                absolute_T_difference_sec=abs(float(r[C.T])-float(old[C.T])),
                absolute_Lw_difference_sec=abs(float(r[C.LW])-float(old[C.LW])) if flag(r['is_success']) else None)


def validate_spec(sp, st, B, original):
    need(sp['algorithm'] == 'ppo' and number(sp['beta']) == .5 and sp['seed'] == 42, 'Not B124 PPO beta=.5 seed42')
    env = deepcopy(original['template_spec']['environment']);env.update(mask_mode='relaxed', detour_budget_max=B)
    need(sp['environment'] == env, 'Original B124 environment differs for B='+str(B))
    need(sp.get('remaining_step_observation') is False and sp.get('mission_time_observation') is False, 'Clock input changed')
    need(sp['encoder_ablation']['merged_feature_dim'] == 261 and sp['encoder_ablation']['name'] == 'CNN3', 'Wrong CNN')
    rd = sp['reward_definition'];need(number(rd['cost_multiplier']) == 11 and number(rd['success_terminal']) == 2 and number(rd['failure_terminal']) == 0, 'Wrong FULL COST11 reward')
    need(rd['first_visit'] == 'delta_new_active_count / active_cell_count', 'Wrong coverage reward')
    need(sp['b124_protocol']['B'] == B and sp['b124_protocol']['stage_index'] == 2 and sp['b124_protocol']['target'] == 40_000_000, 'Not B124 final stage')
    need(st['total_timesteps'] == 40_000_000 and st['num_envs'] == 8, 'Wrong training amount/parallel envs')
    expected = deepcopy(original['template_settings']['ppo']);expected.update(learning_rate_initial=5e-5,learning_rate_floor=5e-5)
    need(st['ppo'] == expected, 'PPO settings differ from the uploaded B124 final stage')


def check_old_eval(training, B, scope, target, expected, protected):
    d = training/scope/f'B{B}'/f'step_{STEP}'
    if not (d/'complete.json').is_file():
        return {'path':str(d),'status':'using_uploaded_final40M_metric_reference','native_complete_found':False}
    co = read(d/'complete.json');protected_add(protected,d/'complete.json')
    need(co['checkpoint_sha256'] == target['sha256'] and int(co['checkpoint_step']) == STEP and co['scope'] == scope, 'Native eval completion mismatch')
    for name in ('per_map.csv','identity.json','summary.json'):
        need(name in co['files'] and sha(d/name) == co['files'][name], 'Corrupt original evaluation file: '+str(d/name))
        protected_add(protected,d/name)
    ident = read(d/'identity.json')
    need(digest(ident['parameters']) == ident['sha256'] == co['identity'], 'Native eval identity changed')
    need(ident['parameters']['B'] == B and ident['parameters']['checkpoint_sha256'] == target['sha256'], 'Native identity B/checkpoint mismatch')
    rr = rows(d/'per_map.csv'); wanted = {k:v for k,v in expected.items() if (v['split']=='validation') == (scope=='validation')}
    need(len(rr) == len(wanted) and {r['map_id'] for r in rr} == set(wanted), 'Original evaluation membership incomplete')
    for r in rr: compare_metrics(r,wanted[r['map_id']])
    return {'path':str(d),'status':'native_receipt_and_uploaded_Raw_match','native_complete_found':True,'n_maps':len(rr)}


def source_context(root, training_root=None, scope='all'):
    root = Path(root).resolve(); original = read(PACKAGE/'reference/uploaded_B124_plan.json')
    targets, expected = reference_data()
    candidates = [at(root,training_root)] if training_root else [root/TRAIN_DEFAULT]
    if not training_root:
        candidates += [p.parent for p in root.glob('*B124*/plan.json') if p.parent not in candidates]
    found=[]
    for p in candidates:
        if not (p/'plan.json').is_file(): continue
        pl=read(p/'plan.json')
        if pl.get('version') == original['version'] and pl.get('Bs') == [1,2,4]: found.append((p,pl))
    need(len(found)==1, 'Need the original B124 nativefix output containing plan.json. Use --training-root PATH. Searched: '+str(candidates))
    training, plan=found[0];protected={};protected_add(protected,training/'plan.json')
    for k in ('version','Bs','beta','seed','stage_targets','target','optimizer_block','initial_seed','evaluation_seed',
              'manifest_sha256','template_spec','template_settings','template_training_identity','software','checkpoint_interval','validation_interval'):
        need(plan.get(k)==original.get(k),'B124 plan differs: '+k)
    for k in ('hashes','version'):
        need(plan['runtime']['relaxed'][k]==original['runtime']['relaxed'][k], 'Native relaxed runtime differs: '+k)
    oldroot=plan['root']; mfopts=[training/'manifest.csv']+relpaths(plan['manifest'],root,oldroot)
    mf=next((p for p in mfopts if p.is_file() and sha(p)==plan['manifest_sha256']),None)
    need(mf is not None,'Original B124 manifest missing/changed: '+str(mfopts));protected_add(protected,mf)
    mm=rows(mf);need(Counter((r['source'],r['split']) for r in mm)==C.V.EXPECTED_COUNTS,'Wrong manifest split counts')
    for k in ('map_id','sha256'): need(len({r[k] for r in mm})==len(mm),'Duplicate/cross-split '+k)
    chosen=[dict(r) for r in mm if (r['split']=='validation' and scope in ('all','validation')) or (r['split']=='test' and scope in ('all','test'))]
    chosen.sort(key=lambda r:(0 if r['split']=='validation' else 1, 0 if r['source']=='synthetic' else 1,str(r['tier']),r['pattern'],r['map_id']))
    need(len(chosen)=={'all':1400,'validation':180,'test':1220}[scope], 'Wrong chosen evaluation size')
    for r in chosen:
        old=expected['B1'].get(r['map_id']);need(old is not None,'Manifest map not in uploaded 40M data')
        for k,v in [('sha256','map_sha256'),('source','source'),('split','split'),('pattern','pattern'),('tier','tier')]:
            need(str(r[k])==str(old[v]),'Manifest/reference mismatch: '+k+' '+r['map_id'])
        opts=relpaths(r['path'],root,oldroot)+[root.parent/r['map_id']]
        fp=next((p for p in opts if p.is_file()),None)
        need(fp is not None,'Original map missing: '+str(opts));r['path']=str(fp)
    snapopts=[training/'_runtime/relaxed']+relpaths(plan['runtime']['relaxed']['path'],root,oldroot)
    rh=plan['runtime']['relaxed']['hashes'];needed=tuple(C.NATIVE_FILES)+(FEATURE,)
    snap=next((p for p in snapopts if all((p/n).is_file() and sha(p/n)==rh[n] for n in needed)),None)
    need(snap is not None,'Original relaxed runtime/CNN missing or changed: '+str(snapopts))
    for n in needed:protected_add(protected,snap/n)
    jobs={};histories=[]
    for B in BUDGETS:
        key=f'B{B}';base=training/key/'continue_20_40M';run=base/'runs'/f'ppo_COST11_FULL_B{B}_beta05_seed42_to40M'
        sp=read(run/'run_spec.json');st=read(run/'training_settings.json');status=read(run/'status.json');proto=read(base/'protocol.json')
        for p in (run/'run_spec.json',run/'training_settings.json',run/'status.json',base/'protocol.json'):protected_add(protected,p)
        validate_spec(sp,st,B,original)
        need(status.get('state')=='completed' and int(status['actual_timesteps'])==STEP,'B124 final training not complete: '+key)
        need(proto['spec']==sp and proto['settings']==st and proto['manifest_sha256']==plan['manifest_sha256'],'Stage protocol differs')
        need(proto['runtime']['hashes']==rh,'Stage runtime differs')
        reg=read(run/'checkpoints.json');protected_add(protected,run/'checkpoints.json')
        target=targets[key]
        cpentries=[p for p in reg if int(p.get('num_timesteps',-1))==STEP and not p.get('source_baseline') and p.get('sha256')==target['sha256']]
        need(cpentries,'Registered exact 40M weight absent: '+key+'; no best/20M substitution')
        opts=[run/'checkpoints'/f'step_{STEP}.zip',run/'last_model.zip']
        for p in cpentries:opts += relpaths(p['path'],root,oldroot)
        cpf=next((p for p in dict.fromkeys(opts) if p.is_file() and sha(p)==target['sha256']),None)
        need(cpf is not None,'Original exact 40M weight missing/changed: '+str(opts));protected_add(protected,cpf)
        his={r['map_id']:expected[key][r['map_id']] for r in chosen}
        for sc in (['validation','test'] if scope=='all' else [scope]):
            histories.append(dict(B=B,scope=sc,**check_old_eval(training,B,sc,target,expected[key],protected)))
        jobs[key]=dict(key=key,B=B,beta=.5,checkpoint=dict(target,path=str(cpf)),spec=sp,settings=st,software=plan['software'],
            snapshot=str(snap),sources={n:dict(path=str(snap/n),sha256=rh[n]) for n in C.NATIVE_FILES},
            native_version=plan['runtime']['relaxed']['version'],feature_sha256=rh[FEATURE],records=chosen,historical_rows=his)
    return dict(version=VERSION,root=str(root),training_root=str(training),scope=scope,jobs=jobs,protected=protected,
         code_sha256=code_hashes(),source_eval_audit=histories,checkpoint_step=STEP,
         sample_partitions=dict(Counter(domain(r) for r in chosen)),
         refinement=dict(solver_sha256=sha(PACKAGE/'ch5_vendor/segment_graph_original.py'),objective='T_only',
             fixed_first_visit_order=True,fixed_first_arrival_heading=True,step_constraint='each_connector_steps_le_raw_connector_steps',
             native_budget_per_method=True,failed_paths_preserved=True),
         no_training=True,no_previous_milestone_evaluation=True,evaluation_device='cpu')


def checked_member(directory,name):
    directory=Path(directory).resolve();p=(directory/name).resolve()
    need(not Path(name).is_absolute() and '..' not in Path(name).parts and directory in p.parents,'Unsafe relative member')
    return p


def save_npz(path,arrays):
    import numpy as np
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    need(not path.is_symlink(),'Symlink output refused')
    tmp=path.with_name(path.name+'.writing.'+str(os.getpid()))
    try:
        with tmp.open('wb') as f:np.savez_compressed(f,**arrays);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if tmp.exists():tmp.unlink()


def load_npz(path):
    import numpy as np
    with np.load(path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}


def map_key(rec):return hashlib.sha256(rec['map_id'].encode()).hexdigest()[:24]


def receipt_read(directory,name,identity):
    directory=Path(directory);p=directory/name
    if not p.exists():return None
    d=read(p);need(d.get('identity')==identity,'Cache belongs to another protocol: '+str(p))
    for n,h in d.get('files',{}).items():
        f=checked_member(directory,n);need(f.is_file() and sha(f)==h,'Corrupt committed output (not a cache miss): '+str(f))
    return d
