"""Frozen identities only: no scores or new-map result files are inspected."""
from __future__ import annotations
import math, sys
from collections import Counter
from pathlib import Path
from common import *

ORIGINAL_MANIFEST_SHA='6c3853577b5a8b96178e89caa81311091b6aa17c37f6cb11dfdeb4f24a77e68a'
NEW_MANIFEST_SHA='54ba0231a4418b4ffba7c903a4780d98f5e9360b256467b024400ebe6027cd2a'

def _resolve_map(root,old,map_id):
    options=[Path(old),Path(root).parent/map_id]
    if '/uav_chapter4_suite_v2/' in old:options.insert(0,Path(root)/old.split('/uav_chapter4_suite_v2/',1)[1])
    good=[x.resolve() for x in options if x.is_file()]
    require(good,'Original map file missing: '+map_id)
    return str(good[0])

def original_records(root):
    ids={r['map_id']:r for r in csv_read(PACKAGE/'provenance/original_identity1400.csv')}
    manifest=csv_read(PACKAGE/'provenance/evaluation_manifest1400.csv')
    require(len(ids)==len(manifest)==1400,'Expected historical Val180+Test1220 identities.')
    result=[]
    for x in manifest:
        r=dict(ids[x['map_id']]);require(r['map_sha256']==x['sha256'] and r['split']==x['split'],'Old map identity sources differ.')
        r.update(sha256=r['map_sha256'],path=_resolve_map(root,x['path'],x['map_id']))
        result.append(r)
    return result

def new_records(root):
    expected_path=PACKAGE/'provenance/newmaps_seed20261201_manifest.csv'
    require(sha(expected_path)==NEW_MANIFEST_SHA,'Frozen New900 manifest changed.')
    expected={r['name']:r for r in csv_read(expected_path)}
    path=Path(root)/NEW_OUT/'evaluation_manifest900.csv'
    require(path.is_file(),'New900 CHECK has not prepared evaluation_manifest900.csv. Run the already reviewed newmaps CHECK first; this package never generates different maps.')
    records=csv_read(path);require(len(records)==len(expected)==900,'Expected exactly900 existing New900 maps.')
    require(len({r['map_id'] for r in records})==len({r['map_sha256'] for r in records})==900,'Duplicate New900 map identity.')
    for r in records:
        name=r['map_id'].removeprefix('replication/')
        require(name in expected,'Unregistered New900 map '+r['map_id']);x=expected[name]
        require(r['map_id']=='replication/'+x['name'] and r['map_sha256']==r['sha256']==x['sha256'],'New900 name/hash differs.')
        require(r['source']=='synthetic' and r['split']=='replication' and r['pattern']==x['pattern'] and r['tier']=='tier_'+x['tier'][-1],'New900 type identity differs.')
        for key in ('index','active_cells','active_h','active_w','bbox_h','bbox_w','total_priority'):
            require(str(r[key])==str(x[key]),'New900 manifest field differs: '+key)
        require(int(r['max_steps'])==5*int(r['active_cells']),'New900 horizon differs.')
        r['path']=str(beneath(r['path'],Path(root)/NEW_OUT/'maps'))
        require(Path(r['path']).is_file(),'New900 array missing.')
    return records

def all_original_hashes(root):
    pp=Path(root)/B_OUT/'plan.json';p=read(pp)
    manifest=Path(p['jobs'][0]['manifest'])
    require(sha(manifest)==ORIGINAL_MANIFEST_SHA,'Original2300 manifest changed.')
    rows=csv_read(manifest)
    require(len(rows)==len({r['sha256'] for r in rows})==2300,'Original2300 manifest identity differs.')
    require(Counter((r['source'],r['split']) for r in rows)=={('synthetic','train'):900,('synthetic','validation'):180,('synthetic','test'):720,('osm','test'):500},'Original dataset split counts differ.')
    return {r['sha256'] for r in rows},manifest

def verify_record(rt,rec):
    import numpy as np
    from ch5_vendor import test8_original as V
    a=np.load(rec['path'],allow_pickle=False)
    require(a.shape==(50,50) and a.dtype==np.uint8,'Map dtype/shape differs.')
    require(rt.utils.array_hash(a)==rec['sha256'],'Input map hash mismatch: '+rec['map_id'])
    ic=V.initial_condition(rt,rec,a)
    require(ic['start']==[int(rec['start_r']),int(rec['start_c'])] and ic['heading']==int(rec['start_heading']) and ic['pair_id']==rec['initial_pair_id'],'Input initial condition differs: '+rec['map_id'])
    require(int(np.count_nonzero(a))==int(rec['active_cells']) and int(rec['max_steps'])==5*int(np.count_nonzero(a)),'Input active cells/horizon differs.')
    return a

def frozen_records(out,plan,kind):
    """Authenticate generated manifest metadata against the frozen CHECK plan."""
    require(plan['identity']==digest(plan['parameters']),'Frozen plan digest differs.')
    names={'validation':'validation180_manifest.csv','replication':'new900_manifest.csv','reference':'reference4_manifest.csv'}
    expected=plan['parameters']['membership'][kind]
    records=csv_read(Path(out)/names[kind])
    require(bool(expected) and len(records)==len(expected),'Frozen manifest membership count differs: '+kind)
    fields=tuple(expected[0])
    projected=[{k:r.get(k) for k in fields} for r in records]
    require(projected==expected,'Manifest identity/ordering differs from frozen CHECK plan: '+kind)
    return records

def preflight(root,out):
    import copy
    import ch5_common as C
    package_id=verify_package();root=Path(root).resolve();out=Path(out).resolve()
    require(out==root/OUT,'Unexpected output path.')
    require(not out.is_symlink(),'Output symlink refused.');out.mkdir(exist_ok=True)
    original=original_records(root);new=new_records(root)
    validation=[r for r in original if r['split']=='validation'];require(len(validation)==180,'Expected Validation180.')
    historical_hashes,mf=all_original_hashes(root)
    require(not ({r['sha256'] for r in new}&historical_hashes),'New900 overlaps historical2300 maps.')
    template=read(PACKAGE/'templates/strict.json')
    native=dict(snapshot=str(PACKAGE/'runtime/strict'),sources={n:{'sha256':h} for n,h in template['runtime_hashes'].items()},native_version=template['native_version'],spec=template['spec'])
    rt=C.load_native(native)
    for rec in validation+new:verify_record(rt,rec)
    from native_bridge import _reference_ids
    references=[r for r in original if r['map_id'] in _reference_ids()]
    require(len(references)==4,'Need exactly four fixed existing Test identity maps.')
    # Reference arrays are hashed and initialized, never rolled out by CHECK.
    for rec in references:verify_record(rt,rec)
    parameters=dict(version=VERSION,suite_root=str(root),out=str(out),package_id=package_id,
        new900_manifest_sha256=NEW_MANIFEST_SHA,old2300_manifest_sha256=sha(mf),policies=list(POLICIES),
        membership={k:[{q:r[q] for q in ('map_id','sha256','initial_pair_id','start_r','start_c','start_heading','source','split','pattern','tier','max_steps')} for r in rs] for k,rs in [('validation',validation),('replication',new),('reference',references)]},
        cpu_threads=1,gpu_use='none',reference_tolerance_sec=ATOL,
        reference_requirement='per-policy completed original Test; Raw and Refined native replay before target evaluation',
        policy_failure_scope='one policy held, remaining policies continue',shared_lock='exp_DEC01_CPU_COORDINATION_v1/.cpu.lock',
        run_order='Strict42 first when ready; then ready B1/2/4 seed8/42/77; per policy: fixed Test identity gate -> Validation180 -> New900; Strict42 Validation only',
        protocol_sha256={f.name:sha(f) for f in sorted((PACKAGE/'protocol').glob('*.md'))})
    identity=digest(parameters)
    freeze(out/'plan.json',dict(identity=identity,parameters=parameters))
    for name,rs in [('validation180',validation),('new900',new),('reference4',references)]:
        # No metrics are stored in these manifests.
        csv_write(out/(name+'_manifest.csv'),rs)
    require('torch' not in sys.modules,'CHECK must not import Torch or load a model.')
    report=dict(state='passed',at=now(),identity=identity,verified_validation_maps=180,verified_new_maps=900,
        verified_existing_test_identity_maps=4,old_overlap=0,route_evaluations=0,model_inferences=0,optimizer_updates=0,gpu_use='none',torch_imported=False)
    write(out/'preflight.json',report)
    return report
