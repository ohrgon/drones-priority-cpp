#!/usr/bin/env python3
from __future__ import annotations
import argparse, fcntl, os, sys, time, traceback
from pathlib import Path
from common import *
from cpu_coordination import cpu_turn
from data_inputs import verify_record,frozen_records
from native_bridge import resolve_policy,load_runtime_model,evaluate_memory,compare_reference
from ch5_vendor import test8_original as V
import b124_evaluation as E


def cache(folder,identity):
    f=folder/'complete.json'
    if not f.exists():return None
    receipt=read(f)
    require(receipt['identity']==identity,'Cached map identity changed.')
    required={'raw_metrics.json','refined_metrics.json','raw_trace.npz','refined_trace.npz','refinement_audit.json','segments.csv'}
    require(required<=set(receipt['files']),'Map receipt incomplete.')
    for name,h in receipt['files'].items():
        p=beneath(folder/name,folder);require(p.is_file() and sha(p)==h,'Committed map artifact changed: '+str(p))
    return dict(raw=read(folder/'raw_metrics.json'),refined=read(folder/'refined_metrics.json'),audit=read(folder/'refinement_audit.json'))


def commit(folder,identity,rec,result):
    folder.mkdir(parents=True,exist_ok=True)
    for stage in ('raw','refined'):
        E._save_npz(folder/(stage+'_trace.npz'),result[stage+'_trace'])
        V.write(folder/(stage+'_metrics.json'),result[stage])
    V.write(folder/'refinement_audit.json',result['audit']);V.csv_write(folder/'segments.csv',result['segments'])
    names=('raw_metrics.json','refined_metrics.json','raw_trace.npz','refined_trace.npz','refinement_audit.json','segments.csv')
    # Compact native provenance remains compatible with the route exporter.
    write(folder/'raw_provenance.json',dict(origin='authenticated_final40001536_native_cpu_argmax',optimizer_updates=0,map_sha256=rec['sha256']))
    write(folder/'raw_complete.json',dict(identity=identity,map_id=rec['map_id'],map_sha256=rec['sha256'],files={n:sha(folder/n) for n in ('raw_metrics.json','raw_trace.npz','raw_provenance.json')}))
    names+=('raw_provenance.json','raw_complete.json')
    write(folder/'complete.json',dict(identity=identity,map_id=rec['map_id'],map_sha256=rec['sha256'],files={n:sha(folder/n) for n in names}))


def summarized(rows):
    okay=[r for r in rows if V.truth(r['is_success'])]
    return dict(n_maps=len(rows),n_success=len(okay),success_rate=len(okay)/len(rows),
        successful_only_mean_T=V.mean(r[V.T] for r in okay),successful_only_mean_Lw=V.mean(r[V.LW] for r in okay),
        all_map_mean_Tdagger=V.mean(r[E.FIXED_T] for r in rows),all_map_mean_Ltilde=V.mean(r[E.FIXED_LW] for r in rows))


def work(root,key):
    root=Path(root).resolve();out=root/OUT;verify_package();plan=read(out/'plan.json')
    require(plan['identity']==digest(plan['parameters']),'Frozen plan digest differs.')
    require(plan['parameters']['package_id']==verify_package(),'Package/plan changed.')
    base=out/'policies'/key;base.mkdir(parents=True,exist_ok=True)
    with (base/'.worker.lock').open('a+b') as lf:
        try:fcntl.flock(lf,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return 75
        write(base/'worker.json',dict(pid=os.getpid(),key=key,started_at=now(),script=str(Path(__file__).resolve())))
        binding=resolve_policy(root,key)
        freeze(base/'binding.json',binding)
        # Native identity gate must precede every target dataset rollout.
        runtime=load_runtime_model(binding)
        references=frozen_records(out,plan,'reference');checks=[]
        gate_identity=digest(dict(plan=plan['identity'],binding=binding,phase='reference_gate'))
        for rec in references:
            identity=digest(dict(gate=gate_identity,map_id=rec['map_id'],sha256=rec['sha256'],initial_pair_id=rec['initial_pair_id']))
            folder=base/'reference_gate/maps'/V.map_key(rec)
            array=verify_record(runtime[0],rec)
            result=cache(folder,identity)
            if result is None:
                with cpu_turn(root,out,key+':reference_gate'):
                    result=evaluate_memory(runtime,rec,array)
                    compare_reference(result,binding['reference_rows'][rec['map_id']],rec)
                    commit(folder,identity,rec,result)
            checks.extend(compare_reference(result,binding['reference_rows'][rec['map_id']],rec))
        write(base/'REFERENCE_GATE_PASS.json',dict(state='passed',at=now(),identity=gate_identity,checkpoint=binding['native']['checkpoint'],maps=4,Raw_and_Refined=True,tolerance_sec=ATOL,checks=checks))
        datasets=('validation',) if key=='strict_seed42' else ('validation','replication')
        dataset_receipts=[];route_index=[];completed_total=0;started=time.monotonic()
        for split in datasets:
            manifest='validation180_manifest.csv' if split=='validation' else 'new900_manifest.csv'
            records=frozen_records(out,plan,split);expected=180 if split=='validation' else 900
            require(len(records)==expected,'Dataset map count changed.')
            target=base/split;target.mkdir(exist_ok=True)
            identity=digest(dict(plan=plan['identity'],binding=binding,dataset=split,manifest_sha256=sha(out/manifest)))
            freeze(target/'identity.json',dict(sha256=identity,plan=plan['identity'],binding_sha256=digest(binding),manifest_sha256=sha(out/manifest),checkpoint=binding['native']['checkpoint']))
            raws=[];refs=[];audits=[]
            for i,rec in enumerate(records,1):
                # Input bytes are rechecked even for a completed map cache.
                array=verify_record(runtime[0],rec)
                folder=target/'maps'/V.map_key(rec)
                map_identity=digest(dict(dataset=identity,map_id=rec['map_id'],sha256=rec['sha256'],initial_pair_id=rec['initial_pair_id']))
                result=cache(folder,map_identity)
                if result is None:
                    with cpu_turn(root,out,key+':'+split):
                        status(out,state='running',phase=split,policy=key,completed_maps=i-1,n_maps=expected,worker_pid=os.getpid(),map_id=rec['map_id'])
                        tick=time.process_time();wall=time.monotonic()
                        result=evaluate_memory(runtime,rec,array)
                        # These are throughput diagnostics, not registered planning time.
                        result['audit'].update(evaluation_cpu_sec=time.process_time()-tick,evaluation_wall_sec=time.monotonic()-wall,formal_planning_time=False)
                        commit(folder,map_identity,rec,result)
                for stage in ('raw','refined'):
                    row=result[stage]
                    require(row['map_id']==rec['map_id'] and row['map_sha256']==rec['sha256'] and row['initial_pair_id']==rec['initial_pair_id'],'Cached target metadata differs.')
                    require(row['checkpoint_sha256']==binding['native']['checkpoint']['sha256'],'Cached target checkpoint differs.')
                    trace=folder/(stage+'_trace.npz')
                    route_index.append(dict(policy=key,train_seed=binding['native']['seed'],B=binding['native']['B'],split=split,stage=stage,map_id=rec['map_id'],map_sha256=rec['sha256'],initial_pair_id=rec['initial_pair_id'],checkpoint_sha256=row['checkpoint_sha256'],trace_path=str(trace.resolve()),trace_sha256=sha(trace),complete_path=str((folder/'complete.json').resolve()),complete_sha256=sha(folder/'complete.json')))
                raws.append(result['raw']);refs.append(result['refined']);audits.append(dict(result['audit'],map_id=rec['map_id'],policy=key));completed_total+=1
                progress=dict(state='running',policy=key,split=split,completed=i,expected=expected,total_completed=completed_total,total_expected=180 if key=='strict_seed42' else 1080,elapsed_wall_sec=time.monotonic()-started,at=now(),worker_pid=os.getpid())
                write(base/'progress.json',progress)
                if i==1 or i%10==0 or i==expected:
                    csv_write(target/'raw_per_map.csv',raws);csv_write(target/'refined_per_map.csv',refs);csv_write(target/'refinement_audit_per_map.csv',audits);csv_write(base/'route_index.csv',route_index)
                    print('[EVAL]',key,split,str(i)+'/'+str(expected),flush=True);safe_upload(out)
            write(target/'summary.json',dict(raw=summarized(raws),refined=summarized(refs),failure_inclusive=True,optimizer_updates=0))
            names=('raw_per_map.csv','refined_per_map.csv','refinement_audit_per_map.csv','identity.json','summary.json')
            receipt=dict(state='completed',at=now(),policy=key,split=split,maps=expected,identity=identity,checkpoint=binding['native']['checkpoint'],files={n:sha(target/n) for n in names})
            write(target/'complete.json',receipt);dataset_receipts.append(dict(split=split,receipt=str((target/'complete.json').resolve()),sha256=sha(target/'complete.json')))
        csv_write(base/'route_index.csv',route_index)
        write(base/'complete.json',dict(state='completed',at=now(),policy=key,plan=plan['identity'],binding_sha256=digest(binding),checkpoint=binding['native']['checkpoint'],datasets=dataset_receipts,maps=completed_total,device='cpu',torch_threads=1,optimizer_updates=0,route_index_sha256=sha(base/'route_index.csv'),reference_gate_sha256=sha(base/'REFERENCE_GATE_PASS.json'),identity_gate='passed',validation_complete=180,new900_complete=0 if key=='strict_seed42' else 900,checkpoint_sha256=binding['native']['checkpoint']['sha256']))
        write(base/'progress.json',dict(state='completed',policy=key,completed=completed_total,at=now()))
        safe_upload(out);return 0


def main():
    a=argparse.ArgumentParser();a.add_argument('--suite-root',required=True);a.add_argument('--policy',required=True,choices=POLICIES);ns=a.parse_args()
    try:return work(ns.suite_root,ns.policy)
    except BaseException as exc:
        if isinstance(exc,KeyboardInterrupt):raise
        out=Path(ns.suite_root)/OUT
        write(out/'held'/ (ns.policy+'.json'),dict(state='held',policy=ns.policy,at=now(),error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc(),scope='this_policy_only'))
        safe_upload(out);print('[POLICY HELD]',ns.policy,type(exc).__name__,str(exc),flush=True);return 2
if __name__=='__main__':raise SystemExit(main())
