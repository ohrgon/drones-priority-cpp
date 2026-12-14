"""Frozen Table 18 selector reproduction gate; standard library only.

This compares historical per-map metrics, not unavailable historical per-cell
first-visit arrays. The native Raw/Refined replay separately audits the arrays.
"""
from __future__ import annotations
import math
import re

ATOL=2e-6
RTOL=1e-9
FAMILIES=('strict','relaxed')
POLICIES=('original_random','original_priority_greedy')
METHODS={('strict','original_random'):'b0_random',
         ('strict','original_priority_greedy'):'b0_priority_greedy',
         ('relaxed','original_random'):'b6_random',
         ('relaxed','original_priority_greedy'):'b6_priority_greedy'}
REVERSE={value:key for key,value in METHODS.items()}
STAGES={'Raw':'Raw','Refined':'Refined',
        'raw_stage1_no_connection_refinement':'Raw',
        'refined_stage2_common_fixed_heading_T':'Refined'}
IDENTITY=('map_id','map_sha256','initial_pair_id','source','split','pattern','tier')


class GateMismatch(RuntimeError):
    def __init__(self,checks):
        self.checks=checks
        failed=[c['metric'] for c in checks if not c['matched']]
        identity=checks[0] if checks else {}
        super().__init__('Historical selector gate mismatch: '+str(identity.get('map_id','?'))+
                         ' / '+str(identity.get('policy','?'))+' / '+
                         str(identity.get('stage','?'))+'; '+', '.join(failed))


def _require(ok,message):
    if not ok:raise RuntimeError('Reference gate definition: '+message)


def normalize_tier(value):
    text=str(value).strip().lower()
    match=re.fullmatch(r'tier[_\s-]?(\d+)',text)
    return 'tier_'+str(int(match.group(1))) if match else text


def _present(row,key):
    return key in row


def _pick(row,*names):
    present=False
    for name in names:
        if name in row:
            present=True
            if row[name] is not None and row[name]!='':return True,row[name]
    return present,None


def _number(value):
    if value is None or value=='':return None
    try:number=float(value)
    except (TypeError,ValueError):return None
    return number if math.isfinite(number) else None


def _undefined(value):
    if value is None or value=='':return True
    try:return math.isnan(float(value))
    except (TypeError,ValueError):return False


def _success(value):
    if value is True or str(value).lower() in ('1','1.0','true'):return 1
    if value is False or str(value).lower() in ('0','0.0','false'):return 0
    return None


def _selector(row):
    method=row.get('method') or row.get('source_method')
    inferred=REVERSE.get(method)
    family=row.get('mask_family') or row.get('family') or (inferred[0] if inferred else None)
    family=str(family).strip().lower() if family is not None else None
    policy=row.get('policy') or (inferred[1] if inferred else None)
    _require((family,policy) in METHODS,'unregistered selector '+str((family,policy)))
    if inferred is not None:_require(inferred==(family,policy),'method/family/policy disagree')
    stage=STAGES.get(row.get('stage'))
    _require(stage is not None,'unregistered stage '+str(row.get('stage')))
    return family,policy,stage


def frozen_gate_records(records,historical_rows):
    """Return 16 tasks on first 2 Synthetic Test + first 2 OSM Test IDs.

    Every task contains ``record``, ``mask_family``, ``policy``,
    ``rule_run_seed=42``, ``historical_method`` and ``reference_rows`` indexed by
    Raw/Refined. All 32 references must exist uniquely before any gate runs.
    """
    chosen=[]
    for source in ('synthetic','osm'):
        candidates=sorted((r for r in records if r.get('source')==source and r.get('split')=='test'),
                          key=lambda r:r['map_id'])
        _require(len(candidates)>=2,'fewer than 2 '+source+' Test records')
        _require(len({r['map_id'] for r in candidates})==len(candidates),'duplicate Test map IDs')
        chosen.extend(candidates[:2])
    wanted={r['map_id'] for r in chosen}
    _require(len(wanted)==4,'gate maps are not distinct')
    index={}
    for row in historical_rows:
        if row.get('map_id') not in wanted:continue
        if row.get('method') not in REVERSE and row.get('policy') not in POLICIES:continue
        family,policy,stage=_selector(row)
        key=(row['map_id'],family,policy,stage)
        _require(key not in index,'duplicate historical reference '+str(key))
        index[key]=dict(row)
    tasks=[]
    for rec in chosen:
        for family in FAMILIES:
            for policy in POLICIES:
                references={}
                for stage in ('Raw','Refined'):
                    key=(rec['map_id'],family,policy,stage)
                    _require(key in index,'missing historical reference '+str(key))
                    ref=index[key]
                    for name in IDENTITY:
                        _require(name in rec and name in ref,'missing identity '+name)
                        actual=normalize_tier(rec[name]) if name=='tier' else str(rec[name])
                        expected=normalize_tier(ref[name]) if name=='tier' else str(ref[name])
                        _require(actual==expected,'record/reference '+name+' differs for '+rec['map_id'])
                    for name in ('start_r','start_c','start_heading','active_cells','max_steps'):
                        _require(_number(rec.get(name)) is not None and
                                 _number(rec.get(name))==_number(ref.get(name)),
                                 'record/reference '+name+' differs for '+rec['map_id'])
                    references[stage]=ref
                tasks.append(dict(record=dict(rec),mask_family=family,policy=policy,
                    rule_run_seed=42,historical_method=METHODS[family,policy],reference_rows=references))
    return tasks


def compare_historical(row,historical):
    """Return per-field checks; raise GateMismatch(checks) on any mismatch."""
    checks=[]
    common=dict(map_id=row.get('map_id'),policy=row.get('policy',row.get('method')),
                mask_family=row.get('mask_family',row.get('family')),stage=row.get('stage'))
    def text(name,actual,expected,present=True):
        checks.append(dict(common,metric=name,actual=actual,expected=expected,delta=None,
                           atol=0.,rtol=0.,matched=bool(present and actual==expected)))
    def numeric(name,actual,expected,present=True,nullable=False,exact=False):
        a,b=_number(actual),_number(expected)
        both_null=_undefined(actual) and _undefined(expected)
        matched=bool(present and ((nullable and both_null) or
            (a is not None and b is not None and
             (a==b if exact else math.isclose(a,b,rel_tol=RTOL,abs_tol=ATOL)))))
        checks.append(dict(common,metric=name,actual=a,expected=b,
                           delta=a-b if a is not None and b is not None else None,
                           atol=0. if exact else ATOL,rtol=0. if exact else RTOL,matched=matched))
    try:actual_selector=_selector(row)
    except RuntimeError:actual_selector=None
    try:expected_selector=_selector(historical)
    except RuntimeError:expected_selector=None
    text('selector_and_stage',str(actual_selector),str(expected_selector),
         actual_selector is not None and expected_selector is not None)
    for name in IDENTITY:
        a,b=row.get(name),historical.get(name)
        if name=='tier':a,b=normalize_tier(a),normalize_tier(b)
        text(name,str(a),str(b),name in row and name in historical and a not in (None,''))
    for name in ('start_r','start_c','start_heading','active_cells','max_steps','steps'):
        numeric(name,row.get(name),historical.get(name),name in row and name in historical,exact=True)
    pa,a=_pick(row,'turns','turn_count');pb,b=_pick(historical,'turns','turn_count')
    numeric('turns',a,b,pa and pb,exact=True)
    a,b=_success(row.get('is_success')),_success(historical.get('is_success'))
    numeric('is_success',a,b,a is not None and b is not None,exact=True)
    success=b
    family=expected_selector[0] if expected_selector else None
    numeric('effective_B',row.get('effective_B'),0 if family=='strict' else 6,
            family is not None and 'effective_B' in row,exact=True)
    numeric('rule_run_seed',row.get('rule_run_seed'),42,'rule_run_seed' in row,exact=True)
    for name,fallback in (('evaluation_seed',42),('initial_seed',20260907)):
        numeric(name,row.get(name),historical.get(name,fallback),name in row,exact=True)
    pa,elapsed=_pick(row,'elapsed_prefix_sec','prefix_elapsed_sec','mission_time_sec')
    pb,old_elapsed=_pick(historical,'elapsed_prefix_sec','prefix_elapsed_sec','mission_time_sec')
    numeric('elapsed_prefix_sec',elapsed,old_elapsed,pa and pb)
    pa,latency=_pick(row,'Lw_sec','priority_weighted_first_visit_latency_sec')
    pb,old_latency=_pick(historical,'Lw_sec','priority_weighted_first_visit_latency_sec')
    numeric('Lw_sec',latency,old_latency,pa and pb,nullable=success==0)
    # Complete-route T is deliberately undefined on a failed H-limited prefix.
    pa,t=_pick(row,'T_sec','success_conditioned_mission_time_sec')
    numeric('T_sec',t,old_elapsed if success==1 else None,pa and success is not None,nullable=success==0)
    pa,a=_pick(row,'coverage_pct','coverage_percent');pb,b=_pick(historical,'coverage_pct','coverage_percent')
    numeric('coverage_pct',a,b,pa and pb)
    for name in ('time_straight_sec','time_turn_sec'):
        numeric(name,row.get(name),historical.get(name),name in row and name in historical)
    for name in ('covered_priority_ratio','censored_weighted_waiting_time_sec','first_visit_count'):
        if name in historical and _number(historical[name]) is not None:
            numeric(name,row.get(name),historical[name],name in row,exact=name=='first_visit_count')
    h=_number(historical.get('max_steps'));turn=_number(historical.get('time_turn_sec'))
    z=None if h is None or turn is None else h*turn
    old_elapsed=_number(old_elapsed)
    if z is not None and old_elapsed is not None and success is not None:
        td=old_elapsed if success else z
        pa,a=_pick(row,'Tdagger_sec','failure_penalized_mission_time_sec')
        numeric('Tdagger_sec',a,td,pa)
        if 'Z_sec' in row:numeric('Z_sec',row['Z_sec'],z)
        if _number(historical.get('failure_penalized_mission_time_sec')) is not None:
            numeric('historical_Tdagger_identity',historical['failure_penalized_mission_time_sec'],td)
        covered=_number(historical.get('covered_priority_ratio'))
        censored=_number(historical.get('censored_weighted_waiting_time_sec'))
        ltilde=_number(historical.get('Ltilde_sec'))
        if ltilde is None and censored is not None and covered is not None:
            ltilde=censored+(z-old_elapsed)*(1-covered)
        if ltilde is not None:
            numeric('Ltilde_sec',row.get('Ltilde_sec'),ltilde,'Ltilde_sec' in row)
            numeric('Jdagger_sec',row.get('Jdagger_sec'),.5*(td+ltilde),'Jdagger_sec' in row)
    if not all(c['matched'] for c in checks):raise GateMismatch(checks)
    return checks
