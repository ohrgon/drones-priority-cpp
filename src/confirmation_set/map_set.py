"""Exact historical RNG call sequence; no route evaluation in generation."""
from __future__ import annotations
import importlib.util, importlib.metadata, math, sys
from pathlib import Path
import numpy as np
from common import *

PATTERNS=('uniform_random','uniform_lattice','checkerboard_sparse','single_cluster','multi_cluster','perlin_patch','perlin_ridge','directional_gradient','band_gradient','radial_decay','ring_loop','crescent_open_ring','linear_corridor','branching_corridor','serpentine_corridor','barrier_split','island_chain','edge_frame')

def generator():
    path=PACKAGE/'provenance/generate_synthetic_50x50_best_patterns.py'
    require(sha(path)==GENERATOR_SHA,'Generator source hash differs.')
    spec=importlib.util.spec_from_file_location('frozen_map_generator',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    require(tuple(module.PATTERNS)==PATTERNS and module.SPLITS==['train','test'] and module.TIERS==['tier1','tier2','tier3','tier4','tier5'],'Generator enumeration differs.')
    return module

def generated(seed):
    g=generator(); rng=np.random.default_rng(seed)
    for pattern in g.PATTERNS:
        for tier in g.TIERS:
            for split in g.SPLITS:
                for index in range(10):
                    active,meta=g.generate_one_active_map(pattern,tier,rng,active_min=25,active_max=49,force_span=True)
                    a=np.ascontiguousarray(g.embed_active(active),dtype=np.uint8)
                    h,w=meta['active_hw']; ys,xs=np.nonzero(a>0)
                    row=dict(name=f'syn50_rep{seed}_{pattern}_{tier}_{index:03d}_active{h}x{w}.npy',pattern=pattern,tier=tier,index=index,active_h=h,active_w=w,active_cells=int(np.count_nonzero(a)),bbox_h=int(ys.max()-ys.min()+1),bbox_w=int(xs.max()-xs.min()+1),total_priority=int(a.sum()),shape='x'.join(map(str,a.shape)),sha256=array_hash(a))
                    yield split,row,a

def baseline():
    sys.path.insert(0,str(PACKAGE/'frozen_baseline'))
    import validation_base as b
    return b

def validate_historical_seed42():
    old=csv_read(PACKAGE/'frozen_selectors/provenance/evaluation_manifest1400.csv')
    expected={r['sha256'] for r in old if r['source']=='synthetic'}
    actual={row['sha256'] for split,row,a in generated(42) if split=='test'}
    require(len(actual)==len(expected)==900 and actual==expected,'Historical seed42 map regeneration differs from frozen Validation180+Test720.')
    return dict(state='passed',numpy_version=np.__version__,matched_maps=900,seed=42)

def make_set(out):
    out=Path(out); expected=csv_read(PACKAGE/'provenance/newmaps_seed20261201_manifest.csv')
    require(len(expected)==900,'Expected exactly900 frozen map rows.')
    b=baseline(); rows=[]; unused=0
    for split,row,a in generated(SEED):
        if split=='train': unused+=1; continue
        exp=expected[len(rows)]
        require(all(str(row[k])==exp[k] for k in exp),'New map manifest mismatch at '+row['name'])
        ic=b.initial_condition(a,row['sha256'])
        rec=dict(row,map_id='replication/'+row['name'],map_sha256=row['sha256'],source='synthetic',split='replication',tier='tier_'+row['tier'][-1],initial_pair_id=ic['pair_id'],start_r=ic['start'][0],start_c=ic['start'][1],start_heading=ic['heading'],max_steps=math.ceil(5*row['active_cells']),time_straight_sec=16/11.462,time_turn_sec=16/5.670)
        path=out/'maps'/row['name']; path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists(): require(array_hash(np.load(path,allow_pickle=False))==row['sha256'],'Saved new map changed: '+str(path))
        else:
            tmp=path.with_suffix('.writing.npy');np.save(tmp,a,allow_pickle=False);tmp.replace(path)
        rec['path']=str(path.resolve()); rows.append(rec)
    require(len(rows)==unused==900 and len({r['sha256'] for r in rows})==900,'New map count/uniqueness differs.')
    csv_write(out/'evaluation_manifest900.csv',rows)
    return rows

def old_manifest(root):
    b=baseline(); manifest,_=b.locate_manifest(Path(root))
    rows=csv_read(manifest)
    require(len(rows)==2300,'Historical manifest must include Train900+Validation180+Test1220.')
    return manifest,rows

def preflight(root,out,package_id):
    expected_software=read(PACKAGE/'frozen_main/templates/strict.json')['software']
    actual_software={name:importlib.metadata.version(name) for name in ('numpy','torch','gymnasium','stable-baselines3','sb3-contrib')}
    require(all(actual_software[name]==expected_software[name] for name in actual_software),'Use the original dqn_env; software versions differ. Expected '+str({n:expected_software[n] for n in actual_software})+' actual '+str(actual_software)+'. No packages are installed or changed.')
    historical=validate_historical_seed42(); rows=make_set(out)
    manifest,old=old_manifest(root)
    collisions={r['sha256'] for r in rows}&{r['sha256'] for r in old}
    require(not collisions,'New map overlaps historical Train/Validation/Test hash.')
    models=read(PACKAGE/'provenance/models.json');bindings=[]
    for model in models:
        path=Path(root)/model['relative_path']
        require(path.is_file(),'Required existing40M checkpoint missing: '+str(path))
        require(sha(path)==model['sha256'],'Existing40M checkpoint hash differs: '+str(path))
        bindings.append(dict(model,path=str(path.resolve())))
    report=dict(state='passed',at=now(),package_id=package_id,new_maps=900,discarded_train_maps=900,manifest_sha256=MANIFEST_SHA,old_manifest_sha256=sha(manifest),old_maps=2300,overlap_count=0,historical_seed42=historical,models=bindings,numpy_version=np.__version__,software=actual_software,route_evaluations=0,gpu_use='none')
    write(Path(out)/'preflight.json',report)
    print('[CHECK PASS] New900 hashes and initialconditions; old2300 overlap0; six40M checkpoint hashes. No route evaluated.',flush=True)
    return rows,report
