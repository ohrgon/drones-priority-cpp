"""Independent frozen-runner parity on artificial maps, never new900 results.

Usage: python tests/check_native_fixture.py --source-root SUITE
where SUITE contains the reviewed newmaps_replication_cpu_v1_1_final folder.
"""
import argparse, os, subprocess, sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--source-root',required=True)
args=p.parse_args();package=Path(__file__).resolve().parents[1]
program=r'''
import json,sys,tempfile
from pathlib import Path
import numpy as np
sys.dont_write_bytecode=True
root=Path(sys.argv[1]);sys.path.insert(0,sys.argv[2])
from timing_worker import load_executor,compare,hash_array,native_scores
from timing_common import CANDIDATES
sys.path.insert(0,str(root/'newmaps_replication_cpu_v1_1_final'))
import route_worker as R
V=R.load_classical()
n=0
for sparse in (False,True):
    a=np.zeros((50,50),np.uint8)
    if sparse:a[0,0]=1;a[-1,-1]=5
    else:a[:2,:2]=[[1,5],[1,1]]
    rec=dict(map_id='artificial_sparse' if sparse else 'artificial_complete',
        sha256=hash_array(a),map_sha256=hash_array(a),source='synthetic',
        split='diagnostic',pattern='uniform_random',tier='tier_5',
        start_r=0,start_c=0,start_heading=1,initial_pair_id='artificial_pair',
        active_cells=int((a>0).sum()),max_steps=int(5*(a>0).sum()),
        time_straight_sec=16/11.462,time_turn_sec=16/5.670)
    with tempfile.TemporaryDirectory() as tmp:
        rows,_=V.evaluate_map(rec,a,R.ic(rec),Path(tmp),'timing-parity',search=False,seed_budget_sec=900.)
    for candidate in CANDIDATES[:18]:
        reference={r['stage'].title():native_scores(r,rec)
                   for r in rows if r['method']==candidate}
        actual=load_executor(root,candidate)(rec,a)
        compare(actual,reference);n+=1
print(json.dumps(dict(state='passed',artificial_maps=2,candidate_map_pairs=n,
    stages_checked=n*2,new900_arrays_or_results_opened=False)))
'''
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',
         OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
r=subprocess.run([sys.executable,'-c',program,str(Path(args.source_root).resolve()),str(package)],env=env)
raise SystemExit(r.returncode)
