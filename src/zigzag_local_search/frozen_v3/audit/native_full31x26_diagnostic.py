"""Replay one fully active toy rectangle using unchanged native BCD/physics."""
from pathlib import Path
import json
import sys
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'vendor'))
import numpy as np
from core_ch4 import ExperimentCore,ExperimentEnvConfig
from planners_ch4 import ClassicalPlanner
arr=np.zeros((50,50),dtype=np.uint8);arr[:31,:26]=1
core=ExperimentCore(ExperimentEnvConfig(mask_mode='boundary'))
core.reset(arr,start=(0,0),heading=2)
planner=ClassicalPlanner('bcd')
while not core._done:
 _,_,done,trunc,_=core.step(planner.act(core))
 if done or trunc:break
info=core.info(final=True)
subset={k:info[k] for k in ('mission_time_sec','steps','move_turn_count','is_success','time_straight_sec','time_turn_sec','max_steps')}
subset['formula_sec']=805*core.time_straight_sec+50*(core.time_turn_sec-core.time_straight_sec)
subset['diagnostic_only']='Fully active 31x26 map, start=(0,0), initial heading down. Local native BCD/physics replay; not a new Test result.'
assert subset['is_success']==1 and subset['steps']==805 and subset['move_turn_count']==50
assert abs(subset['mission_time_sec']-subset['formula_sec'])<1e-8
Path(__file__).with_suffix('.json').write_text(json.dumps(subset,indent=2)+'\n')
print(json.dumps(subset,indent=2))
