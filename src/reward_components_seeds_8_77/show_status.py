#!/usr/bin/env python3
"""Read-only status, live PID identity and approximate remaining training steps."""
from __future__ import annotations
import argparse
from pathlib import Path
from table19_common import OUT, read, same_process, rows

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--suite-root',default=str(Path(__file__).resolve().parent.parent))
    args=parser.parse_args()
    out=Path(args.suite_root)/OUT
    if not (out/'status.json').is_file():
        print('Table19 status is not available; the queue has not written status yet.')
        return
    state=read(out/'status.json')
    print('Last update:',state.get('updated_at'))
    print('State:',state.get('state'))
    print('Train:',len(state.get('trained',[])),'/4',state.get('trained'))
    print('Raw Test:',len(state.get('evaluated',[])),'/4',state.get('evaluated'))
    print('Training paused:',state.get('training_paused'))
    print('Evaluation paused:',state.get('evaluation_paused'))
    for item in state.get('active',[]):
        process_file=out/item['job_id']/(item['phase']+'_process.json')
        live=same_process(read(process_file)) if process_file.is_file() else False
        print('Active:',item,'verified_live=',live)
        if item['phase']=='test':
            p=out/item['job_id']/'evaluation/test/status.json'
            if p.is_file():
                progress=read(p)
                print(' Test maps:',progress.get('completed_maps'),'/1220',progress.get('phase_state'),progress.get('cpu_gate'))
        if item['phase']=='train':
            for nominal in (40,20,5):
                directory=out/item['job_id']/'stages'/f'stage{nominal:02d}M'/'runs'
                if not directory.is_dir():
                    continue
                found=False
                for run in directory.iterdir():
                    p=run/'status.json'
                    if p.is_file():
                        progress=read(p)
                        print(' Stage:',nominal,'M',progress)
                        found=True
                if found:
                    break
    print('Gates:',state.get('gates',{}))
    print('Failures:',state.get('failures',[]))
    print('Result ZIP:',out/'NEXT_UPLOAD.zip')
    if (out/'launch.json').is_file():
        print('Console:',read(out/'launch.json').get('console'))

if __name__=='__main__':
    main()
