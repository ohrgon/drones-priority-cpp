"""Fresh process per candidate; no import-time planning or performance reads."""
from __future__ import annotations
import argparse, hashlib, math, os, statistics, sys, time
from pathlib import Path
from timing_common import *

def hash_array(a):
    import numpy as np
    a=np.ascontiguousarray(a,dtype=np.uint8)
    return hashlib.sha256(np.asarray(a.shape,dtype='<i8').tobytes()+a.tobytes()).hexdigest()

def native_scores(row, rec, trace=None):
    success=bool(row['is_success'])
    if 'fixed_cap_completion_score_sec' in row:
        T=float(row['fixed_cap_completion_score_sec']); L=float(row['fixed_cap_weighted_first_visit_latency_sec'])
    elif 'Tdagger_sec' in row:
        T=float(row['Tdagger_sec']);L=float(row['Ltilde_sec'])
    else:
        import numpy as np
        require(trace is not None,'Native trace is required for fixed-cap scores.')
        w=np.asarray(trace['priority_map'],float);fv=np.asarray(trace['first_visit_time_sec'],float)
        target=w>0;seen=target & np.isfinite(fv);Z=int(rec['max_steps'])*float(rec['time_turn_sec'])
        require(success==bool(np.isfinite(fv[target]).all()),'Completion mismatch in benchmark.')
        T=float(row['mission_time_sec']) if success else Z
        L=float((w[seen]*fv[seen]).sum()+w[target & ~seen].sum()*Z)/float(w.sum())
    require(math.isfinite(T) and math.isfinite(L),'Nonfinite benchmark scores.')
    return dict(success=int(success),T=T,L=L)

def verified_map_rows(folder):
    receipt=read(folder/'complete.json')
    for name,h in receipt['files'].items():
        require(Path(name).name==name and sha(folder/name)==h,'Changed source route cache.')
    return read(folder/'rows.json')

def expected(root, candidate, rec):
    key=hashlib.sha256(rec['map_id'].encode()).hexdigest()[:24]
    if candidate.startswith(('B1_','B2_','B4_')):
        # The addendum-4 evaluator stores fully authenticated native receipts.
        from native_bridge import expected_evaluated_map
        return expected_evaluated_map(root,candidate,'new900',rec)
    if candidate in ('BCD','WLG') or candidate.startswith('Sweep-'):
        phase='classical';method=candidate;seed=None
    elif candidate=='straight':phase='rules';method='straight';seed=0
    elif candidate.startswith('strict_seed'):
        phase=candidate;method='Strict-PPO';seed=int(candidate.split('seed')[1])
    else:
        require(candidate.startswith('B6_seed'),'Unknown candidate')
        seed=int(candidate.split('seed')[1]);phase='relaxed_seed'+str(seed);method='Relaxed-PPO'
    folder=Path(root)/NEW_OUT/'routes'/phase/key
    value=verified_map_rows(folder);out={}
    for row in value:
        if row['method']!=method or (seed is not None and int(row['seed'])!=seed):continue
        require(row['map_sha256']==rec['map_sha256'] and row['initial_pair_id']==rec['initial_pair_id'],
                'Benchmark reference has different map/start conditions.')
        out[row['stage']]=dict(success=int(row['success']),T=float(row['T']),L=float(row['L']))
    require(set(out)=={'Raw','Refined'},'Reference has missing/duplicate stages.')
    return out

def load_executor(root, candidate):
    """Model, Python imports and static tables are outside measured intervals."""
    if candidate.startswith(('B1_','B2_','B4_')):
        sys.path.insert(0,str(Path(root)/B_PACKAGE))
        from native_bridge import resolve_policy,load_runtime_model,evaluate_memory
        binding=resolve_policy(root,candidate);runtime=load_runtime_model(binding)
        def run(rec,a):
            result=evaluate_memory(runtime,rec,a)
            return {s:native_scores(result[s.lower()],rec,result[s.lower()+'_trace']) for s in ('Raw','Refined')}
        return run
    sys.path.insert(0,str(Path(root)/NEW_PACKAGE))
    import route_worker as R
    if candidate.startswith(('strict_seed','B6_seed')):
        family='strict' if candidate.startswith('strict') else 'relaxed'
        seed=int(candidate.split('seed')[1]);runtime=R.load_ppo(root,family,seed)
        def run(rec,a):
            rows,_,_=R.ppo(runtime,rec,a)
            return {r['stage']:dict(success=int(r['success']),T=float(r['T']),L=float(r['L'])) for r in rows}
        return run
    if candidate=='straight':
        M=R.load_rules()
        # The selector refiner imports its native runtime lazily. Do that
        # preparation before all measured repetitions, as for learned models.
        import eval_refinement as E
        E.native_runtime('strict');E.original_refiner()
        def run(rec,a):
            raw,tr=M.native_rollout(a,rec,'straight',0,'strict')
            ref,rf,audit,segments=M.refine_route(a,raw,tr,'strict')
            return {'Raw':native_scores(raw,rec,tr),'Refined':native_scores(ref,rec,rf)}
        return run
    V=R.load_classical()
    from bbox_sweep import _score_prefix,_raw_actions
    def run(rec,a):
        ic=R.ic(rec)
        problem=V.problem_from_native(V.B.reset_core(a,ic,rec['map_id']))
        if candidate in ('BCD','WLG'):
            method='bcd' if candidate=='BCD' else 'weighted_latency_greedy'
            route=V.B.classical_route(a,ic,method,map_id=rec['map_id'],seed_budget_sec=900.)
            actions=route['actions'];error=route['row']['planner_error']
        else:
            _,variant,corner,axis=candidate.split('-')
            # Same functions used inside frozen sweep_candidates, one fixed
            # configuration only. Enumerating the other15 would overcharge it.
            actions=_score_prefix(problem,_raw_actions(problem,corner,axis,variant),.5)[0];error=None
        raw,_,_=V.native_result(a,ic,actions,rec['map_id'],error)
        refined=V.refine_boundary(problem,actions,complete=bool(raw['is_success']))
        ref,_,_=V.native_result(a,ic,refined.actions,rec['map_id'],error)
        require(bool(raw['is_success'])==bool(ref['is_success']),'Refinement changed completion.')
        for field in ('fixed_cap_completion_score_sec','fixed_cap_weighted_first_visit_latency_sec'):
            require(float(ref[field])<=float(raw[field])+2e-6,'Refinement increased modeled score.')
        return {'Raw':native_scores(raw,rec),'Refined':native_scores(ref,rec)}
    return run

def compare(actual,reference):
    require(set(actual)==set(reference)=={'Raw','Refined'},'Stage set changed')
    for s in actual:
        require(actual[s]['success']==reference[s]['success'],'Timing run completion differs from evaluated route.')
        for metric in ('T','L'):
            require(abs(actual[s][metric]-reference[s][metric])<=2e-6,
                    'Timing run differs from evaluated route: '+s+'/'+metric)

def task_id(candidate,rec): return hashlib.sha256((candidate+'|'+rec['map_id']).encode()).hexdigest()[:24]

def run(root,candidate,lock_fd):
    import numpy as np
    root=Path(root);out=root/OUT
    package_id=verify_package(root);require(candidate in CANDIDATES,'Candidate not frozen.')
    plan=read(out/'plan.json')
    require(plan['package_id']==package_id,'Timing plan package identity changed.')
    records=frozen_records(root,plan)
    executor=load_executor(root,candidate)
    for rec in records:
        folder=out/'measurements'/task_id(candidate,rec);done=folder/'complete.json'
        identity=dict(package_id=package_id,candidate=candidate,map_id=rec['map_id'],
                      map_sha256=rec['map_sha256'],initial_pair_id=rec['initial_pair_id'])
        if done.exists():
            saved=read(done);require(saved['identity']==identity,'Timing identity changed.')
            require(sha(folder/'runs.json')==saved['runs_sha256'],'Saved timing changed.');continue
        # Resolve paths and open maps outside timing; never replace source maps.
        a=np.load(rec['path'],allow_pickle=False)
        require(hash_array(a)==rec['map_sha256'],'Benchmark map hash mismatch.')
        ref=expected(root,candidate,rec)
        while True:
            gate=completion_gate(root)
            if gate['state']!='ready':
                status(out,state='waiting_cpu',candidate=candidate,cpu_gate=gate,worker_pid=os.getpid());time.sleep(30);continue
            try:
                with shared_lock(root):
                    if completion_gate(root)['state']!='ready':continue
                    measures=[]
                    for repetition in range(1,4):
                        load_before=list(os.getloadavg()) if hasattr(os,'getloadavg') else None
                        wall0=time.perf_counter();cpu0=time.process_time()
                        value=executor(rec,a)
                        cpu=time.process_time()-cpu0;wall=time.perf_counter()-wall0
                        # Reference-file comparison and output are outside timer.
                        compare(value,ref)
                        measures.append(dict(repetition=repetition,wall_sec=wall,cpu_sec=cpu,
                            loadavg_before=load_before,scores=value))
                    if completion_gate(root)['state']!='ready':
                        status(out,state='waiting_cpu',candidate=candidate,
                            reason='Dependency restarted during timing; these three timings were discarded.')
                        continue
                    write(folder/'runs.json',dict(identity=identity,runs=measures,hardware=hardware(),
                        measured='route construction + refinement + native replay verification',
                        excluded='model/map load, source-file/hash comparison, output',cpu_threads=1))
                    write(done,dict(state='completed',identity=identity,repetitions=3,
                        wall_median_sec=statistics.median(r['wall_sec'] for r in measures),
                        cpu_median_sec=statistics.median(r['cpu_sec'] for r in measures),
                        runs_sha256=sha(folder/'runs.json'),completed_at=now()))
                break
            except BlockingIOError:
                status(out,state='waiting_cpu',candidate=candidate,reason='Shared CPU lock held.');time.sleep(5)
        print('[TIMED]',candidate,rec['map_id'],flush=True)
        status(out,state='running',candidate=candidate,map_id=rec['map_id'],worker_pid=os.getpid())

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--suite-root',required=True)
    p.add_argument('--candidate',required=True);p.add_argument('--lock-fd',type=int,required=True)
    args=p.parse_args();run(args.suite_root,args.candidate,args.lock_fd)
