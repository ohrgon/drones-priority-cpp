"""Runtime smoke on invented 50x50 fixtures; call once in each isolated candidate process."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from evaluate_native import NativeEvaluator
from map_conditions import array_hash
e=NativeEvaluator(Path(sys.argv[1]), sys.argv[2])
checks=[]
for fixture,locs in [('asymmetric',[(21,20,2),(21,22,5),(22,21,4),(23,20,1)]),
                     ('horizon',[(10,10,2),(10,45,5)])]:
    a=np.zeros((50,50),np.uint8)
    for r,c,val in locs:a[r,c]=val
    h=array_hash(a.tobytes())
    for name in ['original','flat','binary','random']:
        arr=a.copy()
        if name=='flat': arr[arr>0]=3
        if name=='binary': arr[(arr>0)&(arr<5)]=1
        start=locs[-1 if name=='random' else 0][:2]
        ident=dict(map_id='unit_only',split='test',source='synthetic',pattern='fixture',tier='tier_1',map_sha256=h,
                   priority_sha256=array_hash(arr.tobytes()),start_r=start[0],start_c=start[1],
                   start_heading=3 if name=='random' else 1,active_cells=len(locs),max_steps=5*len(locs),
                   original_initial_pair_id='a'*64,condition=name)
        value=e.evaluate(arr,ident)
        require_complete=fixture=='asymmetric'
        assert value['success']==require_complete and (value['T'] is not None)==require_complete
        json.dumps(value,allow_nan=False)
        checks.append(dict(fixture=fixture,condition=name,passed=True))
print(json.dumps(dict(candidate_id=sys.argv[2],checks=checks)))
