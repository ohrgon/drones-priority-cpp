"""Two existing real Synthetic arrays, four submitted-rule Raw/Refined paths each.
No new900 map is evaluated; frozen historical rows are independent references.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from route_worker import *

def run():
    source=PACKAGE/'frozen_selectors/tests/fixtures'
    # The reduced frozen selector bundle omits test arrays. Source fixture bytes
    # are copied into tests/fixtures when the release is assembled.
    source=PACKAGE/'tests/fixtures'
    identities=csv_read(PACKAGE/'frozen_selectors/provenance/original_identity1400.csv')
    native=load_rules(); reports=[]
    for path in sorted(source.glob('syn50_test_uniform_random_tier*_000_*.npy')):
        matches=[r for r in identities if r['map_id'].endswith('/'+path.name)]
        require(len(matches)==1,'Historical fixture identity missing.')
        rec=matches[0];require(rec['split']=='test','Historical table requires Test split, regardless of basename.');rec['sha256']=rec['map_sha256']
        a=np.load(path,allow_pickle=False);require(array_hash(a)==rec['map_sha256'],'Historical fixture hash mismatch.')
        rows,traces,audits=rules(native,rec,a)
        originals=[r for r in rows if r['method'].startswith('original_')]
        checks=reference_compare(Path('/unused'),rec,originals,'rules',audits)
        require(len(originals)==4,'Two rules by Raw/Refined needed.')
        require(all(c.get('matched',True) for c in checks),'Historical identity check mismatch.')
        reports.append(dict(map_id=rec['map_id'],rows=len(originals),checks=len(checks),max_metric_delta=max(abs(c['delta']) for c in checks if c['delta'] is not None)))
    require(len(reports)==2,'Expected exactly two existing fixtures.')
    report=dict(state='passed',scope='two existing Synthetic Test maps; native submitted selectors, no saved model/no new900 evaluation',reports=reports)
    write(PACKAGE/'verification/historical_rules_fixture.json',report);print(report)

if __name__=='__main__':run()
