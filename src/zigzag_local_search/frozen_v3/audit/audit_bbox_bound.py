from pathlib import Path
import csv, hashlib, json, math, re, statistics
ROOT=Path(__file__).resolve().parents[1]
HERE=Path(__file__).resolve().parent
RAW=ROOT/'provenance/original_test1220_identity.csv'
PAIRED=ROOT/'provenance/main_comparison_per_map.csv'
PROVENANCE=HERE/'input_provenance.json'
PERSEED={seed:HERE/f'relaxed_seed{seed}_refined_T.csv' for seed in (8,42,77)}
def rows(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
provenance=json.loads(PROVENANCE.read_text())
for item in provenance['sources']:
 assert hashlib.sha256((HERE/item['subset_file']).read_bytes()).hexdigest()==item['subset_sha256']
for item in provenance['copied_references']:
 assert hashlib.sha256((HERE/item['path']).read_bytes()).hexdigest()==item['sha256']
raw={r['map_id']:r for r in rows(RAW) if r['source']=='synthetic'}
paired={(r['map_id'],r['method']):r for r in rows(PAIRED) if r['stage']=='refined' and r['source']=='synthetic'}
relaxed_seeds={seed:{r['map_id']:r for r in rows(path)} for seed,path in PERSEED.items()}
for seed, rr in relaxed_seeds.items():
 assert set(rr)==set(raw)
 for mid,r in rr.items():
  assert r['map_sha256']==raw[mid]['map_sha256'] and r['initial_pair_id']==raw[mid]['initial_pair_id']
MOVES={(-1,0):0,(0,1):1,(1,0):2,(0,-1):3}
def approach(start,target,axis_first):
 p=list(start);out=[tuple(p)]
 for axis in (axis_first,1-axis_first):
  while p[axis]!=target[axis]:
   p[axis]+=1 if target[axis]>p[axis] else -1;out.append(tuple(p))
 return out
def sweep(a,b,corner,rows_first):
 rr=list(range(a));cc=list(range(b))
 if corner[0]:rr.reverse()
 if corner[1]:cc.reverse()
 out=[]
 if rows_first:
  for i,r in enumerate(rr):out.extend((r,c) for c in (cc if i%2==0 else cc[::-1]))
 else:
  for i,c in enumerate(cc):out.extend((r,c) for r in (rr if i%2==0 else rr[::-1]))
 return out
def score(path,head,ts,tt):
 turns=0
 for p,q in zip(path,path[1:]):
  act=MOVES[(q[0]-p[0],q[1]-p[1])];turns+=act!=head;head=act
 return (len(path)-1)*ts+turns*(tt-ts),turns
result=[]
for mid,r in raw.items():
 a,b=map(int,re.search(r'active(\d+)x(\d+)',mid).groups());area=a*b
 assert area==int(r['bbox_area'])
 start=(int(r['start_r']),int(r['start_c']));head=int(r['start_heading'])
 assert 0<=start[0]<a and 0<=start[1]<b
 ts=float(r['time_straight_sec']);tt=float(r['time_turn_sec']);assert tt>=ts>0
 corners=[(0,0),(0,b-1),(a-1,0),(a-1,b-1)]
 dist=min(abs(start[0]-q[0])+abs(start[1]-q[1]) for q in corners)
 length=dist+area-1; horizon=int(r['max_steps'])
 bound=length*ts+(2*(min(a,b)-1)+3)*(tt-ts)
 candidates=[]
 for corner in corners:
  for orient in (False,True):
   suffix=sweep(a,b,corner,orient)
   for axis in (0,1):
    path=approach(start,corner,axis)+suffix[1:]
    t,turns=score(path,head,ts,tt)
    candidates.append((t,len(path)-1,turns,corner,orient,axis))
 feasible=[z for z in candidates if z[1]<=horizon]
 if length<=horizon:
  assert feasible and min(z[0] for z in feasible)<=bound+1e-9
 bc=paired[(mid,'BCD')];rl=paired[(mid,'relaxed')]
 witness_corner=min(corners,key=lambda q:(abs(start[0]-q[0])+abs(start[1]-q[1]),q))
 witness_path=approach(start,witness_corner,0)+sweep(a,b,witness_corner,a<=b)[1:]
 witness_t,witness_turns=score(witness_path,head,ts,tt)
 assert len(witness_path)-1==length and witness_t<=bound+1e-9
 result.append(dict(map_id=mid,pattern=r['pattern'],tier=r['tier'],height=a,width=b,
  active_cells=int(r['active_cells']),bbox_area=area,start_r=start[0],start_c=start[1],start_heading=head,
  H=horizon,witness_full_T_sec=witness_t,witness_turns=witness_turns,witness_corner_r=witness_corner[0],witness_corner_c=witness_corner[1],nearest_corner_distance=dist,full_sweep_min_actions=length,T_bound_sec=bound,
  full_sweep_H_feasible=int(length<=horizon),
  best_full_sweep_time_if_H_feasible_sec=min((z[0] for z in feasible),default=None),
  BCD_refined_T_sec=float(bc['T_dagger_sec']),Relaxed_refined_3seed_T_sec=float(rl['T_dagger_sec']),
  Relaxed_refined_success_percent=float(rl['success_pp']),
  Relaxed_seed8_T_sec=float(relaxed_seeds[8][mid]['mission_time_sec']),
  Relaxed_seed42_T_sec=float(relaxed_seeds[42][mid]['mission_time_sec']),
  Relaxed_seed77_T_sec=float(relaxed_seeds[77][mid]['mission_time_sec']),
  bound_lt_BCD=int(bound<float(bc['T_dagger_sec'])),bound_lt_Relaxed=int(bound<float(rl['T_dagger_sec']))))
patterns={'checkerboard_sparse','uniform_lattice','uniform_random'}
groups={
 'uniform_alternating_tier5':[x for x in result if x['pattern'] in patterns and x['tier']=='tier_5'],
 'uniform_alternating_tier4':[x for x in result if x['pattern'] in patterns and x['tier']=='tier_4'],
 'all_tier5':[x for x in result if x['tier']=='tier_5'],
}
summary=[]
for name,group in groups.items():
 summary.append(dict(group=name,n=len(group),
  T_bound_sec=statistics.mean(x['T_bound_sec'] for x in group),
  BCD_refined_T_sec=statistics.mean(x['BCD_refined_T_sec'] for x in group),
  Relaxed_refined_3seed_T_sec=statistics.mean(x['Relaxed_refined_3seed_T_sec'] for x in group),
  full_sweep_H_feasible=sum(x['full_sweep_H_feasible'] for x in group),
  witness_full_T_sec=statistics.mean(x['witness_full_T_sec'] for x in group),
  **{f'Relaxed_seed{seed}_T_sec':statistics.mean(x[f'Relaxed_seed{seed}_T_sec'] for x in group if math.isfinite(x[f'Relaxed_seed{seed}_T_sec'])) for seed in (8,42,77)},
  **{f'bound_lt_Relaxed_seed{seed}':sum(x['T_bound_sec']<x[f'Relaxed_seed{seed}_T_sec'] for x in group) for seed in (8,42,77)},
  bound_lt_each_of_3seeds=sum(all(x['T_bound_sec']<x[f'Relaxed_seed{seed}_T_sec'] for seed in (8,42,77)) for x in group),
  bound_lt_BCD=sum(x['bound_lt_BCD'] for x in group),
  bound_lt_Relaxed=sum(x['bound_lt_Relaxed'] for x in group),
  all_Relaxed_three_seeds_complete=all(x['Relaxed_refined_success_percent']==100 for x in group),
  mean_constructive_full_sweep_T_on_feasible=statistics.mean(x['best_full_sweep_time_if_H_feasible_sec'] for x in group if x['full_sweep_H_feasible'])))
for filename,data in [('bbox_bound_per_map.csv',result),('bbox_bound_summary.csv',summary)]:
 with (HERE/filename).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
(HERE/'verification.json').write_text(json.dumps(dict(
 source_files=[dict(path=str(p.relative_to(ROOT)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in (RAW,PAIRED,PROVENANCE,*PERSEED.values())],
 n_synthetic_maps=len(result),
 full_sweep_action_bound_within_H=sum(x['full_sweep_H_feasible'] for x in result),
 full_sweep_action_bound_exceeds_H=sum(not x['full_sweep_H_feasible'] for x in result),
 H_feasibility_by_tier={tier:dict(n=sum(x['tier']==tier for x in result),feasible=sum(x['tier']==tier and x['full_sweep_H_feasible'] for x in result)) for tier in sorted({x['tier'] for x in result})},
 bbox_area_equals_filename_A_times_B=sum(x['bbox_area']==x['height']*x['width'] for x in result),
 map_arrays_loaded=False,native_full_map_replay=False,GPU_used=False,server_executed=False,
 result_scope='Constructive bound from audited metadata and full-grid routes; no claim of J-selected sweep or weighted latency.',summary=summary),indent=2)+'\n')
print(json.dumps(summary,indent=2))
