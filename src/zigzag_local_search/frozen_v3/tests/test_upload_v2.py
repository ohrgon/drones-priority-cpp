from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'vendor'))
import run_validation as R


class UploadV2Tests(unittest.TestCase):
    def fixture(self,root):
        out=root/'results';out.mkdir()
        package=root/'package';package.mkdir()
        for name in ('README_KO.md','PACKAGE_SHA256.json','PROTOCOL.json'):
            (package/name).write_text('{}\n',encoding='utf-8')
        phase=out/'sweep-validation';phase.mkdir()
        (phase/'per_map.csv').write_text('method,T\nSweep,12\n',encoding='utf-8')
        (phase/'group_summary.csv').write_text('method,meanT\nSweep,12\n',encoding='utf-8')
        (phase/'status.json').write_text('{"state":"running"}',encoding='utf-8')
        folder=phase/'maps'/'diagnostic';folder.mkdir(parents=True)
        for name in ('complete.json','geometric_bound.json','structured_search.json',
                     'rows.json','refinement_audit.json','other_details.json'):
            (folder/name).write_text(json.dumps({'source':name}),encoding='utf-8')
        (folder/'traces.npz').write_bytes(b'large trajectory payload retained on server')
        return out,package,folder

    def test_upload_includes_receipts_and_consolidated_tables_but_not_full_map_payloads(self):
        with tempfile.TemporaryDirectory() as td:
            out,package,folder=self.fixture(Path(td))
            before={p.name:p.read_bytes() for p in folder.iterdir()}
            with patch.object(R,'PACKAGE',package):R.make_upload(out)
            with zipfile.ZipFile(out/'NEXT_UPLOAD.zip') as archive:
                self.assertIsNone(archive.testzip())
                names=set(archive.namelist())
                for name in ('complete.json','geometric_bound.json','structured_search.json'):
                    self.assertIn('sweep-validation/maps/diagnostic/'+name,names)
                for name in ('rows.json','refinement_audit.json','other_details.json','traces.npz'):
                    self.assertNotIn('sweep-validation/maps/diagnostic/'+name,names)
                self.assertIn('sweep-validation/per_map.csv',names)
                self.assertIn('sweep-validation/group_summary.csv',names)
                self.assertIn('sweep-validation/status.json',names)
                self.assertEqual(archive.read('sweep-validation/per_map.csv'),
                                 (out/'sweep-validation/per_map.csv').read_bytes())
                for name in ('README_KO.md','PACKAGE_SHA256.json','PROTOCOL.json'):
                    self.assertIn('package_reference/'+name,names)
                scope=json.loads(archive.read('UPLOAD_SCOPE.json'))
                self.assertIn('traces.npz',scope['full_action_and_first_visit_arrays'])
                self.assertIn('refinement_audit.json',scope['full_per_segment_refinement_audit'])
            self.assertEqual(before,{p.name:p.read_bytes() for p in folder.iterdir()})

    def test_archive_creation_writing_or_replacement_failure_preserves_previous_upload(self):
        for phase in ('create','write_scope','replace'):
            with self.subTest(failure=phase),tempfile.TemporaryDirectory() as td:
                out,package,_=self.fixture(Path(td))
                target=out/'NEXT_UPLOAD.zip'
                with zipfile.ZipFile(target,'w') as archive:archive.writestr('previous.json','{"verified":true}')
                previous=target.read_bytes();output=io.StringIO()
                if phase=='create':
                    injected=patch.object(R.zipfile,'ZipFile',side_effect=OSError('injected creation failure'))
                elif phase=='write_scope':
                    injected=patch.object(R.zipfile.ZipFile,'writestr',side_effect=OSError('injected archive write failure'))
                else:
                    injected=patch.object(R.os,'replace',side_effect=OSError('injected replacement failure'))
                with patch.object(R,'PACKAGE',package),injected,redirect_stdout(output):
                    result=R.make_upload(out)
                self.assertIsNone(result)
                self.assertIn('[UPLOAD SKIPPED]',output.getvalue())
                self.assertEqual(previous,target.read_bytes())
                with zipfile.ZipFile(target) as archive:
                    self.assertEqual(archive.read('previous.json'),b'{"verified":true}')


if __name__=='__main__':unittest.main()
