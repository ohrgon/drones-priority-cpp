"""Complete A1-A3/H1 export on artificial scores, never experimental results."""
from __future__ import annotations
import sys,tempfile,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from analyze import analyze,PRIMARY

def run():
    originals=csv_read(PACKAGE/'provenance/newmaps_seed20261201_manifest.csv')
    fixture=read(PACKAGE/'tests/fixtures/native_classical_v1.json')['rows']
    names=list(dict.fromkeys(r['method'] for r in fixture if r['method']!='Sweep-BoundWitness'))
    require(len(names)==18,'Fixture needs native18-candidate names.')
    started=time.perf_counter()
    with tempfile.TemporaryDirectory(dir=PACKAGE/'verification') as tmp:
        out=Path(tmp)
        for phase in PRIMARY:
            rows=[]
            if phase=='classical':methods=names+['Sweep-BoundWitness'];seed=None
            elif phase=='rules':methods=['straight','priority','random_1','random_2','random_3','original_priority_greedy','original_random'];seed=0
            else:
                family,seed=phase.split('_seed');seed=int(seed);methods=[family.title()+'-PPO']
            for i,m in enumerate(originals):
                for k,method in enumerate(methods):
                    family=method if method in ('BCD','WLG') else 'Sweep' if phase=='classical' else 'Strict-rule' if phase=='rules' else phase.split('_seed')[0].title()
                    for stage in ('Raw','Refined'):
                        T=1000.+i+k+(0. if stage=='Refined' else 1.);L=400.+i/2.+k/3.
                        rows.append(dict(map_id=m['name'],method=method,family=family,stage=stage,seed=seed,T=T,L=L,J=.5*(T+L),success=1,tier='tier_'+m['tier'][-1],pattern=m['pattern'],coverage_pct=100.))
            file=out/'per_phase'/(phase+'.csv');csv_write(file,rows)
            write(out/'completed_phases'/(phase+'.json'),dict(state='completed',maps=900,csv_sha256=sha(file)))
        first=originals[0]['name'];write(out/'routes/classical'/hashlib.sha256(first.encode()).hexdigest()[:24]/'audit.json',dict(candidate_names=names))
        analyze(out)
        sizes={p.name:len(csv_read(p)) for p in out.glob('A*.csv')}
        require(sizes['A1_method_means.csv']==108,'A1 original/variant/portfolio means missing.')
        require(sizes['A3_selection_per_map.csv']==900*3*5,'A3 map/seed/beta rows differ.')
        require(sizes['A3_selection_score_summary.csv']==6*5*5,'A3 score summary dimensions differ.')
        require(sizes['A2h_summaries.csv']==16,'A2h needs 8 primary and 8 common-success comparisons.')
        require(sizes['A2h_verdicts.csv']==4,'A2h requires two tiers in primary and supplemental analyses.')
        require(read(out/'PRIMARY_COMPLETE.json')['maps']==900,'Missing primary receipt.')
        report=dict(state='passed',elapsed_sec=time.perf_counter()-started,scope='artificial scores only, no route/planner/model evaluation',exported_rows=sizes)
        write(PACKAGE/'verification/analysis_fixture.json',report);print(report)

if __name__=='__main__':run()
