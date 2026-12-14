"""Policy-isolated adapter of byte-original bref_io.source_context.

The shared plan/runtime/reference authentication is unchanged. Only the
requested policy's server training folder/model/evaluation is inspected, so a
missing B2 model does not hold the unrelated B1/B4 policies. No source file of an
existing experiment or the original bundled helper is modified.
"""
from bref_io import *

def source_context_one(root, budget, training_root=None, scope='all'):
    need(type(budget) is int and budget in BUDGETS, 'Expected one fixed B1/B2/B4 policy.')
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
    for B in (budget,):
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
