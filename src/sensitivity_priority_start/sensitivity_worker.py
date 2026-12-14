"""One candidate per process, with native imports isolated from other candidates."""
import argparse
import os
import time
from pathlib import Path
from queue_io import ALL, OUT, PKG, load_route, now, read, route_path, rows, save, store_route, verify_sources

def validated_cache(path,run_id,candidate,condition,map_id,priority_sha):
    if not path.exists(): return None
    try:
        cached=load_route(path,run_id,candidate,condition,map_id)
        if cached['priority_sha256']!=priority_sha: raise ValueError('Changed input priority hash')
        return cached
    except (ValueError,KeyError,TypeError):
        # Preserve the damaged checkpoint and rebuild this route only.
        path.rename(path.with_name(path.name+'.damaged-'+str(time.time_ns())))
        return None

def run(suite,candidate,run_id):
    from evaluate_native import NativeEvaluator
    from map_conditions import load_variant
    out=suite/OUT
    work=out/'candidates'/candidate
    manifest=rows(out/'check'/'variant_manifest.csv')
    selected=[r['map_id'] for r in manifest if r['condition']=='original']
    if len(selected)!=280 or len(set(selected))!=280:
        raise ValueError('Expected 280 unique selected maps')
    verify_sources(suite,candidate)
    native=NativeEvaluator(suite,candidate)
    failures=[]
    count=0
    began=time.monotonic()
    last=began
    def progress(state,phase,**kw):
        save(work/'status.json',dict(state=state,phase=phase,candidate_id=candidate,pid=os.getpid(),saved=count,
                                     elapsed_sec=round(time.monotonic()-began,2),updated_at=now(),**kw))
    for condition in ALL:
        progress('running',condition)
        for map_id in selected:
            path=route_path(out,candidate,condition,map_id)
            try:
                arr,identity=load_variant(map_id,condition,suite_root=suite,check_dir=out/'check')
                cached=validated_cache(path,run_id,candidate,condition,map_id,identity['priority_sha256'])
                if cached is not None:
                    if condition=='original': native.check_original(cached,identity)
                else:
                    row=native.evaluate(arr,identity)
                    row.update(run_id=run_id,candidate_id=candidate,condition=condition,map_id=map_id,
                               source=identity['source'],tier=identity['tier'],pattern=identity['pattern'],
                               relocate_m=int(identity.get('relocate5_m',0) or 0),
                               priority_sha256=identity['priority_sha256'])
                    if condition=='original': native.check_original(row,identity)
                    store_route(path,row)
                count+=1
            except Exception as exc:
                err=dict(candidate_id=candidate,condition=condition,map_id=map_id,error_type=type(exc).__name__,error=str(exc))
                failures.append(err)
                save(work/'failures.json',failures)
                if condition=='original':
                    progress('held_reference',condition,reason=err)
                    return 2
            if time.monotonic()-last>=20:
                progress('running',condition,map_id=map_id,failures=len(failures))
                last=time.monotonic()
        if condition=='original':
            save(work/'REFERENCE_PASS.json',dict(candidate_id=candidate,run_id=run_id,n_maps=len(selected),at=now()))
    if not failures: (work/'failures.json').unlink(missing_ok=True)
    progress('completed_with_holds' if failures else 'completed','finished',failures=len(failures))
    return 2 if failures else 0

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('suite',type=Path);p.add_argument('candidate');p.add_argument('run_id')
    a=p.parse_args()
    try: code=run(a.suite.resolve(),a.candidate,a.run_id)
    except Exception as e:
        import traceback
        traceback.print_exc()
        save(a.suite/OUT/'candidates'/a.candidate/'status.json',
             dict(state='held_error',candidate_id=a.candidate,updated_at=now(),reason=type(e).__name__+': '+str(e)))
        code=2
    raise SystemExit(code)
