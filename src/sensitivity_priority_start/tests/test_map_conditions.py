"""Protocol regression checks using explicit tie, empty-quadrant and histogram cases."""
from pathlib import Path
import hashlib
import io
import json
import struct
import tempfile
import unittest
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import map_conditions as maps


def fixture(cells, start, heading):
    data=bytearray(2500)
    for (r,c),priority in cells.items():
        data[r*50+c]=priority
    data=bytes(data)
    h=maps.array_hash(data)
    rows,cols=zip(*cells)
    ref=dict(map_id='test/fixture.npy',map_sha256=h,source='synthetic',split='test',pattern='fixture',tier='tier_1',
             start_r=start[0],start_c=start[1],start_heading=heading,active_cells=len(cells),max_steps=5*len(cells),
             bbox_area=(max(rows)-min(rows)+1)*(max(cols)-min(cols)+1),
             initial_pair_id=hashlib.sha256(json.dumps([h,'priority_mass',0,20260907,list(start),heading]).encode()).hexdigest())
    return {r['condition']:(r,a) for r,a in maps.build_variants(data,ref)}


class Conditions(unittest.TestCase):
    def test_empty_opposite_nearest_tie_and_no_high(self):
        # Equal mass in TL/TR/BL. The opposite BR is empty. BL and TR are
        # equidistant from BR, and original row-major ordering picks TR.
        f=fixture({(1,1):1,(1,5):1,(5,1):1},(1,1),1)
        self.assertEqual((f['opposite'][0]['start_r'],f['opposite'][0]['start_c']),(1,5))
        self.assertEqual(f['opposite'][0]['opposite_fallback'],1)
        self.assertEqual(f['opposite'][0]['start_heading'],2)
        self.assertEqual(f['original'][1],f['relocate5'][1])
        self.assertEqual(f['relocate5'][0]['relocate5_m'],0)
        self.assertEqual(f['original'][1],f['binary'][1])

    def test_bounded_relocate_with_more_fives_and_fixed_heading(self):
        f=fixture({(0,0):5,(0,1):5,(1,0):5,(0,2):1},(0,0),1)
        self.assertEqual(f['relocate5'][0]['relocate5_m'],1)
        self.assertEqual(sum(p!=q for p,q in zip(f['relocate5'][1],f['original'][1])),2)
        for name,(r,arr) in f.items():
            self.assertEqual([i for i,v in enumerate(arr) if v],[i for i,v in enumerate(f['original'][1]) if v])
            if name not in ('opposite','random'):
                self.assertEqual((r['start_r'],r['start_c'],r['start_heading']),(0,0,1))
        self.assertEqual(sorted(f['relocate5'][1]),sorted(f['original'][1]))

    def test_native_npy_layout_and_big_endian_fortran(self):
        rows=bytes((i//11)%6 for i in range(2500))
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'map.npy';desc={'descr':'>i2','fortran_order':True,'shape':(50,50)}
            header=repr(desc).encode()+b'\n'; memory=bytes(rows[r*50+c] for c in range(50) for r in range(50))
            p.write_bytes(b'\x93NUMPY\x01\x00'+struct.pack('<H',len(header))+header+struct.pack('>2500h',*memory))
            self.assertEqual(maps.read_priority_npy(p),rows)

if __name__=='__main__': unittest.main()
