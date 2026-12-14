from pathlib import Path
import csv
import gzip
import random
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import sharded_output as S


class TestShards(unittest.TestCase):
    def test_capped_parts_roundtrip_deterministic(self):
        rng=random.Random(19)
        rows=[dict(i=i,payload=''.join(rng.choice('abcdef0123456789,\"') for _ in range(150))) for i in range(60)]
        with tempfile.TemporaryDirectory() as td:
            all_parts=[]
            for name in ('first','second'):
                w=S.CsvParts(Path(td)/name,'routes',['i','payload'],max_bytes=1200)
                for row in rows:w.write(row)
                parts=w.close();all_parts.append(parts)
                self.assertGreater(len(parts),1)
                self.assertTrue(all(x['bytes']<=1200 for x in parts))
                restored=[]
                for part in parts:
                    with gzip.open(part['path'],'rt',newline='') as f:restored.extend(csv.DictReader(f))
                self.assertEqual(restored,[dict(i=str(x['i']),payload=x['payload']) for x in rows])
            self.assertEqual([x['sha256'] for x in all_parts[0]],[x['sha256'] for x in all_parts[1]])

    def test_zip_cap_and_upload_order(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);files=[]
            for i in range(10):
                p=root/('x%d.bin'%i);p.write_bytes(bytes([i])*300);files.append((p,'data/x%d.bin'%i))
            groups=[('03_remaining',files[6:]),('01_test_refined',files[:6])]
            parts=S.archive_groups(root/'uploads',groups,max_bytes=1200)
            self.assertGreater(len(parts),2)
            self.assertEqual(parts[0]['group'],'01_test_refined')
            self.assertTrue(all(x['bytes']<=1200 for x in parts))
            reconstructed={}
            for part in parts:
                with zipfile.ZipFile(part['path']) as z:
                    self.assertIsNone(z.testzip())
                    for name in z.namelist():reconstructed[name]=z.read(name)
            self.assertEqual(reconstructed,{n:p.read_bytes() for p,n in files})
            self.assertEqual(len(reconstructed),10)

    def test_oversized_row_refused_without_final_oversized_file(self):
        with tempfile.TemporaryDirectory() as td:
            w=S.CsvParts(td,'routes',['i','payload'],max_bytes=1200)
            with self.assertRaises(ValueError):w.write(dict(i=0,payload='x'*1000))
            self.assertEqual(list(Path(td).glob('*.gz')),[])

    def test_oversized_member_refused(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);p=root/'large';p.write_bytes(b'x'*1200)
            with self.assertRaises(RuntimeError):S.archive_groups(root/'uploads',[('group',[(p,'large')])],max_bytes=1200)
            self.assertEqual(list((root/'uploads').glob('*.zip')),[])

    def test_route_group_priorities(self):
        row=dict(split='test',source='osm',method='Strict-PPO',stage='Refined')
        self.assertEqual(S.route_group(row),('01_test_refined','test','osm','main_ppo'))
        row['stage']='Raw';self.assertEqual(S.route_group(row)[0],'02_test_ppo_raw')
        row['method']='BCD';self.assertEqual(S.route_group(row)[0],'03_remaining')
        row['stage']='Refined';self.assertEqual(S.route_group(row)[0],'01_test_refined')


if __name__=='__main__':unittest.main()
