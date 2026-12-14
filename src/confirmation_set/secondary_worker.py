"""Secondary 10/60 CPU-second JLS; unchanged fixed v2.1 scoring/search engine."""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path
from common import *
from cpu_coordination import cpu_turn
from route_worker import key,ic,map_array,normalize
import numpy as np

def source_adapter(j,out,class_id):
    def own_source_routes(unused_root,rec,a,initial):
        source=out/'classical/classical'; folder=j.V.map_folder(source,rec)
        rows=j.V.cached_map(rec,initial,source,class_id)
        require(rows is not None,'Missing committed new-map classical warm starts.')
        raw={r['method']:r for r in rows if r['stage']=='raw'}
        names=raw['Portfolio-J']['candidate_names'];require(len(names)==18,'Expected exactly18 classical warm starts.')
        actions={};checked={};tick=time.perf_counter()
        with np.load(folder/'traces.npz',allow_pickle=False) as traces:
            require(array_hash(traces['priority_map'])==rec['map_sha256'],'Warm-start map changed.')
            for name in names:
                seq=tuple(map(int,traces[name+'__raw_actions']))
                row,first,_=j.V.native_result(a,initial,seq,rec['map_id'],raw[name].get('planner_error'))
                require(bool(row['is_success'])==bool(raw[name]['is_success']),'Warm-start completion changed.')
                for metric in ('fixed_cap_completion_score_sec','fixed_cap_weighted_first_visit_latency_sec','fixed_cap_objective_sec'):
                    require(abs(row[metric]-raw[name][metric])<=2e-6,'Warm-start score changed: '+name+' '+metric)
                require(np.allclose(first,traces[name+'__raw_first_visit_time_sec'],equal_nan=True,atol=2e-6,rtol=1e-10),'Warm-start first visits changed.')
                actions[name]=seq;checked[name]=row
        complete=[n for n in names if checked[n]['is_success']]
        chosen=min(complete or names,key=lambda n:(checked[n]['fixed_cap_objective_sec'],names.index(n)))
        return dict(names=names,rows=checked,actions=actions,complete=complete,chosen=chosen,source_receipt_sha256=sha(folder/'complete.json'),source_plan_id=class_id,native_verification_wall_sec=time.perf_counter()-tick,source_construction_wall_sec=sum(float(raw[n]['construction_wall_sec']) for n in names),source_native_replay_wall_sec=sum(float(raw[n]['native_raw_replay_wall_sec']) for n in names))
    return own_source_routes

def secondary(root,out):
    out=Path(out); plan=read(out/'plan.json');require(verify_package()==plan['package_id'],'Changed secondary source.')
    require(read(out/'PRIMARY_COMPLETE.json')['state']=='completed','Secondary requires full primary analysis.')
    sys.path.insert(0,str(PACKAGE/'frozen_jls'))
    import run_local_search as j
    # Frozen engine, scoring, replay and refinement remain byte-identical. Only
    # warm-start location changes from old Test to this new replication output.
    class_id=digest(dict(plan=plan['identity'],phase='classical'))
    j.source_routes=source_adapter(j,out,class_id)
    records=csv_read(out/'evaluation_manifest900.csv');results=[]
    ident=digest(dict(plan=plan['identity'],phase='secondary_JLS_cpu10_60'))
    for i,rec in enumerate(records,1):
        rec['sha256']=rec['map_sha256'];a=map_array(rec)
        with cpu_turn(root,out,'secondary_JLS_cpu10_60'):
            status(out,state='running',phase='secondary_JLS_cpu10_60',map_index=i,n_maps=900,map_id=rec['map_id'])
            rows,_=j.evaluate_map(root,rec,a,ic(rec),out/'secondary',ident,(10.,60.))
        results += [normalize(r,rec,r['method'],'JLS',r['stage'].title()) for r in rows]
        csv_write(out/'secondary_raw_refined.csv',results)
        if i==1 or i%10==0 or i==900:
            print('[PROGRESS] secondary_JLS_cpu10_60',str(i)+'/900',flush=True);safe_upload(out)
    summary=[]
    for method in sorted({r['method'] for r in results}):
        for stage in ('Raw','Refined'):
            group=[r for r in results if r['method']==method and r['stage']==stage]
            summary.append(dict(method=method,stage=stage,n_maps=len(group),**{metric:float(np.mean([r[metric] for r in group])) for metric in ('T','L','J','success')}))
    csv_write(out/'SECONDARY_method_means.csv',summary)
    write(out/'SECONDARY_COMPLETE.json',dict(state='completed',maps=900,budgets_cpu_seconds=[10,60],search_clock='time.process_time',completed_at=now(),initial_candidates=18,trace_source_sha256=sha(PACKAGE/'frozen_jls/run_local_search.py')))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--suite-root',required=True);p.add_argument('--out',required=True);a=p.parse_args();secondary(Path(a.suite_root),Path(a.out))
