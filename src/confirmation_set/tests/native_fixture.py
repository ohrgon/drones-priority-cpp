"""Tiny native simulator integration; does not evaluate any new900 route."""
from __future__ import annotations
import argparse,sys,time,tempfile,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
import numpy as np
from route_worker import rules,load_rules,classical,normalize,ic

def run(mode,out):
    a=np.zeros((50,50),dtype=np.uint8);a[:4,:5]=np.array([[1,0,3,0,2],[0,5,1,0,4],[2,0,0,3,1],[1,2,0,5,1]],dtype=np.uint8)
    h=array_hash(a);initial_seed=int(hashlib.sha256(json.dumps(('initial',h,'priority_mass',0,20260907),sort_keys=True,default=str).encode()).hexdigest()[:8],16)
    tick=time.perf_counter()
    if mode in ('classical','jls'):
        sys.path.insert(0,str(PACKAGE/'frozen_baseline'));import validation_base as b
        initial=b.initial_condition(a,h)
    elif mode=='rules':
        m=load_rules();c=m.ExperimentCore(m.ExperimentEnvConfig(**m.PHYSICS));c.reset(a,seed=initial_seed)
        pair=hashlib.sha256(json.dumps([h,'priority_mass',0,20260907,c.start_pos,c.start_heading],sort_keys=True).encode()).hexdigest()
        initial=dict(start=list(c.start_pos),heading=c.start_heading,pair_id=pair)
    else:
        family=mode.split('_')[1]
        sys.path.insert(0,str(PACKAGE/'frozen_main'));import ch5_common as c
        from ch5_vendor import test8_original as v
        template=read(PACKAGE/'frozen_main/templates'/(family+'.json'))
        job=dict(key=family+'_fixture',label='fixture',kind='ppo',family=family,beta=.5,B=0 if family=='strict' else 6,nominal_m=40,native_version=template['native_version'],snapshot=str(PACKAGE/'frozen_main/runtime'/family),sources={n:dict(sha256=hh) for n,hh in template['runtime_hashes'].items()},spec=template['spec'],checkpoint=dict(num_timesteps=40001536,sha256='fixture_no_checkpoint'))
        rt=c.load_native(job);initial=v.initial_condition(rt,dict(sha256=h),a)
    rec=dict(map_id='fixture/tiny',map_sha256=h,sha256=h,source='synthetic',split='fixture',pattern='fixture',tier='tier_1',initial_pair_id=initial['pair_id'],start_r=initial['start'][0],start_c=initial['start'][1],start_heading=initial['heading'],active_cells=int(np.count_nonzero(a)),max_steps=int(5*np.count_nonzero(a)),time_straight_sec=16/11.462,time_turn_sec=16/5.670)
    if mode=='jls':
        sys.path.insert(0,str(PACKAGE/'frozen_jls'));import run_local_search as j
        from secondary_worker import source_adapter
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            tmp=Path(tmp);classical(rec,a,tmp/'classical','fixture-class')
            j.source_routes=source_adapter(j,tmp,'fixture-class')
            old=j.source_routes(tmp,rec,a,initial)
            require(len(old['names'])==18,'New warm-start adapter missed a candidate.')
            native,_=j.evaluate_map(tmp,rec,a,initial,tmp/'jls','fixture-jls',(.001,.01))
            rows=[normalize(r,rec,r['method'],'JLS',r['stage'].title()) for r in native]
            require(len(rows)==6 and all(r['success'] for r in rows),'JLS integration fixture failed.')
    elif mode=='classical':
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            rows,audit=classical(rec,a,Path(tmp),'fixture')
        require(len(rows)==38 and len(audit['candidate_names'])==18,'Classical fixture candidate count differs.')
    elif mode=='rules':
        rows,traces,audit=rules(m,rec,a)
        require(len(rows)==14 and all(r['success'] for r in rows),'Strict rule fixture failed.')
    else:
        # Stub only action selection. This verifies the original native PPO path,
        # reward checks, masks, failure handling andrefinement, not saved weights.
        def action(model,obs,mask):
            choice=int(np.flatnonzero(mask)[0]);return choice,np.eye(4)[choice]
        v.policy_action=action
        raw,tr=v.evaluate_map(rt,job,None,rec,a,initial)
        ref,rf,audit,segments=c.common_refine(rt,raw,tr)
        rows=[normalize(r,rec,'fixture',family,stage,trace) for r,stage,trace in ((raw,'Raw',tr),(ref,'Refined',rf))]
        require(all(np.isfinite(r['J']) for r in rows),'PPO adapter normalization nonfinite.')
    report=dict(mode=mode,n_rows=len(rows),elapsed_wall_sec=time.perf_counter()-tick,map_sha256=h,initial_pair_id=initial['pair_id'],rows=rows,scope='tiny synthetic fixture only; no saved PPO checkpoint was loaded')
    write(out/(mode+'.json'),report);print(json.dumps({k:v for k,v in report.items() if k!='rows'}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',required=True);p.add_argument('--out',required=True);a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);run(a.mode,out)
