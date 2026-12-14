import csv
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from queue_io import (ALL, OUT, candidate_depends_on, digest, read, route_path, save,
                      store_route, verify_sources)
from run_queue import assemble, ensure_archive, publish
from sensitivity_worker import validated_cache

class QueueRecovery(unittest.TestCase):
    def test_dependencies_are_scoped(self):
        from evaluate_native import ABC, NEW, RATIO
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            pkg=root/'pkg'; suite=root/'suite'
            (pkg/'provenance').mkdir(parents=True)
            good='common.py'; upstream=suite/NEW/good
            upstream.parent.mkdir(parents=True);upstream.write_bytes(b'ok')
            pins={NEW+'/'+good:digest(b'ok'), RATIO+'/ratio_runtime.py':digest(b'ratio')}
            save(pkg/'provenance'/'dependency_pins.json',pins)
            save(pkg/'PACKAGE_SHA256.json',{})
            with patch('queue_io.PKG',pkg):
                self.assertEqual(verify_sources(suite),{RATIO+'/ratio_runtime.py':'missing'})
                self.assertEqual(verify_sources(suite,'WLG'),{})
                with self.assertRaisesRegex(ValueError,'ratio_runtime'): verify_sources(suite,'ratio-Strict')
                save(pkg/'PACKAGE_SHA256.json',{'missing.py':digest(b'own')})
                with self.assertRaisesRegex(ValueError,'Sensitivity release'):verify_sources(suite,'WLG')
        learned=NEW+'/frozen_selectors/provenance/ppo_reference_all.csv'
        self.assertTrue(candidate_depends_on('B6_seed77',learned))
        self.assertFalse(candidate_depends_on('WLG',learned))
        self.assertTrue(candidate_depends_on('B2_seed8',ABC+'/native_bridge.py'))
        self.assertFalse(candidate_depends_on('B2_seed8',NEW+'/route_worker.py'))

    def test_assembly_isolates_damaged_original_and_missing_variant(self):
        with tempfile.TemporaryDirectory() as tmp:
            suite=Path(tmp);out=suite/OUT
            (out/'check').mkdir(parents=True)
            (out/'check'/'selected_280.csv').write_text('map_id\nm\n')
            candidates=['BCD','WLG','straight']
            for candidate in candidates:
                w=out/'candidates'/candidate
                save(w/'status.json',{'state':'completed'})
                save(w/'REFERENCE_PASS.json',{'run_id':'abc'})
                for condition in ALL:
                    p=route_path(out,candidate,condition,'m')
                    row=dict(run_id='abc',candidate_id=candidate,condition=condition,map_id='m',
                             source='Synthetic',success=True,T_dagger=1,L_tilde=2)
                    store_route(p,row)
            route_path(out,'BCD','original','m').write_text('{broken')
            route_path(out,'WLG','flat','m').unlink()
            count,excluded=assemble(suite,{'run_id':'abc','candidates':candidates})
            self.assertEqual(count,len(ALL)*2-1)
            self.assertEqual(set(excluded),{'BCD','WLG'})
            self.assertEqual(read(out/'candidates/BCD/status.json')['state'],'held_reference')
            self.assertEqual(read(out/'candidates/WLG/status.json')['state'],'completed_with_holds')
            with (out/'per_route.csv').open() as f:
                rs=list(csv.DictReader(f))
            self.assertFalse(any(r['candidate_id']=='BCD' or
                                 (r['candidate_id']=='WLG' and r['condition']=='flat') for r in rs))

    def test_worker_retries_one_damaged_cached_route(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'route.json'
            p.write_text('{broken')
            self.assertIsNone(validated_cache(p,'abc','BCD','flat','m','hash'))
            self.assertFalse(p.exists())
            self.assertEqual(next(p.parent.glob('route.json.damaged-*')).read_text(),'{broken')
            row=dict(run_id='abc',candidate_id='BCD',condition='flat',map_id='m',priority_sha256='hash')
            store_route(p,row)
            self.assertEqual(validated_cache(p,'abc','BCD','flat','m','hash'),row)

    def test_archive_failure_and_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            save(out/'plan.json',{'candidates':[]})
            receipt={'state':'completed','run_id':'r'}
            with self.assertRaises(FileNotFoundError): publish(out,receipt)
            self.assertFalse((out/'COMPLETE.json').exists())
            (out/'check').mkdir()
            for s in ['per_route.csv','check/variant_manifest.csv','check/selected_280.csv','check/CHECK_COMPLETE.json']:
                (out/s).write_text('data')
            publish(out,receipt)
            self.assertEqual(read(out/'COMPLETE.json'),receipt)
            target=out/'NEXT_UPLOAD.zip'
            for bad in ['missing','truncated','stale']:
                target.unlink(missing_ok=True)
                if bad=='truncated': target.write_bytes(b'PKno')
                if bad=='stale':
                    with zipfile.ZipFile(target,'w') as z:z.writestr('COMPLETE.json','{}')
                ensure_archive(out,receipt)
                with zipfile.ZipFile(target) as z:
                    self.assertGreater(len(z.namelist()),1)
                    self.assertEqual(z.read('COMPLETE.json'),b'{"run_id":"r","state":"completed"}')

if __name__=='__main__': unittest.main()
