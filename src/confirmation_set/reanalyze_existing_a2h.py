"""Replay Addendum2 statistics on existing Test CSVs, never on new maps."""
from __future__ import annotations
import argparse
from pathlib import Path
from collections import defaultdict
from common import csv_read, csv_write, write, sha, require
from a2h import analyze_table15, ADDENDUM2_SHA


def read_existing(classical_csv, ppo_csv):
    data=defaultdict(dict); identities={}
    for row in csv_read(classical_csv):
        if row['split']!='test' or row['source']!='synthetic' or row['stage'].lower()!='refined' or row['method'] not in ('BCD','WLG'):
            continue
        mapid=row['map_id']; identity=(row['map_sha256'],row['initial_pair_id'])
        require(identities.setdefault(mapid,identity)==identity, 'Classical identity mismatch: '+mapid)
        require(row['method'] not in data[mapid], 'Duplicate classical row')
        data[mapid][row['method']]=dict(T=float(row['fixed_cap_completion_score_sec']),L=float(row['fixed_cap_weighted_first_visit_latency_sec']),
            success=int(float(row['is_success'])),pattern=row['pattern'],tier=row['tier'])
    for row in csv_read(ppo_csv):
        if row['split']!='test' or row['source']!='synthetic' or row['stage'].lower()!='refined' or row['policy']!='ppo':
            continue
        mapid=row['map_id'];identity=(row['map_sha256'],row['initial_pair_id'])
        require(identities.get(mapid)==identity, 'PPO/classical map and initial-condition identity mismatch: '+mapid)
        name=row['mask_family'].title()+'-PPO-seed'+str(int(row['train_seed']))
        require(name not in data[mapid], 'Duplicate PPO row: '+name+' '+mapid)
        data[mapid][name]=dict(T=float(row['Tdagger_sec']),L=float(row['Ltilde_sec']),success=int(float(row['is_success'])),pattern=row['pattern'],tier=row['tier'])
    require(len(data)==720, 'Existing Test must contain exactly720 maps')
    return data


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--classical-csv',required=True)
    parser.add_argument('--ppo-csv',required=True)
    parser.add_argument('--out',required=True)
    args=parser.parse_args()
    result=analyze_table15(read_existing(args.classical_csv,args.ppo_csv),expected_per_tier=24,dataset='existing_synthetic_test720')
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    for name,rows in result.items(): csv_write(out/(name+'.csv'),rows)
    write(out/'analysis.json',dict(addendum2_sha256=ADDENDUM2_SHA,dataset='existing_test_not_confirmatory',
        inputs={str(Path(path)):sha(path) for path in (args.classical_csv,args.ppo_csv)},result=result))
    print('Existing Test A2h complete:',out)


if __name__=='__main__':
    main()
