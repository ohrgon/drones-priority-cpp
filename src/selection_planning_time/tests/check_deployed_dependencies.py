"""Verify dependencies against fresh extraction of the exact delivered ZIPs.

No existing source/work folder is used as evidence for dependency availability.
No map arrays, model files, rollout functions or performance results are opened.
The archives contain source/metadata/artificial fixtures and are only extracted
and byte-hashed. The actual timing_common.verify_package function is exercised
inside the isolated suite after regenerating that test copy's self manifest.
"""
from __future__ import annotations
import argparse,hashlib,importlib.util,json,shutil,stat,tempfile,zipfile
from pathlib import Path

PACKAGE=Path(__file__).resolve().parents[1]
ARCHIVE_SHA256={
    'abc_relaxed_b124_cpu_v1':'f8c63940a396d8e629ca1d2cb1e89276a9b429e08d07e9a179bf4492fee74ab9',
    'newmaps_replication_cpu_v1_1_final':'c66c11649785c19ca2c2b75defa7946728237047d761c8db2883fce64ff0f418',
}
REMOVED_PACKAGE='abc_relaxed_b124_cpu_v1'
REMOVED_PATH='verification/independent_review.json'
REMOVED_SHA256='78f54957e8dc8e074be723ab6c5d96c88d9f6fafb2a6d0ed7604301efeb1c91c'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def verify(archives):
    current=json.loads((PACKAGE/'DEPENDENCIES.json').read_text())
    prior=json.loads((PACKAGE/'provenance/v1_1_DEPENDENCIES.json').read_text())
    expected=json.loads(json.dumps(prior))
    assert expected[REMOVED_PACKAGE].pop(REMOVED_PATH)==REMOVED_SHA256
    assert current==expected,'Dependency changes exceed the one absent review file.'
    assert {k:len(v) for k,v in current.items()}=={'abc_relaxed_b124_cpu_v1':70,'newmaps_replication_cpu_v1_1_final':307}
    report=dict(state='passed',source='exact delivered archives freshly extracted to a temporary suite',
        archives={},verified_files={},remaining_hashes_unchanged=377,
        removed_only=dict(package=REMOVED_PACKAGE,path=REMOVED_PATH,prior_sha256=REMOVED_SHA256),
        no_map_arrays_decoded=True,no_model_loaded=True,no_new900_performance_read=True)
    with tempfile.TemporaryDirectory(prefix='abc_timing_deployed_zip_check_') as temp:
        root=Path(temp)
        for name,archive in archives.items():
            archive=Path(archive);actual=sha(archive)
            assert actual==ARCHIVE_SHA256[name],('Not the delivered archive',name,actual)
            with zipfile.ZipFile(archive) as z:
                names=z.namelist()
                for info in z.infolist():
                    p=Path(info.filename)
                    assert p.parts and p.parts[0]==name and not p.is_absolute() and '..' not in p.parts
                    assert not stat.S_ISLNK(info.external_attr>>16),'Archive symlink refused.'
                z.extractall(root)
            report['archives'][name]=dict(sha256=actual,members=len(names))
        absent=[];wrong=[]
        for name,files in prior.items():
            for rel,expected_hash in files.items():
                p=root/name/rel
                if not p.is_file():absent.append(name+'/'+rel)
                elif sha(p)!=expected_hash:wrong.append(name+'/'+rel)
        assert absent==[REMOVED_PACKAGE+'/'+REMOVED_PATH] and not wrong,(absent,wrong)
        report['prior_v1_1_missing_files']=absent
        report['prior_v1_1_changed_files']=wrong
        for name,files in current.items():
            for rel,expected_hash in files.items():
                p=root/name/rel
                assert p.is_file() and not p.is_symlink() and sha(p)==expected_hash,(name,rel)
            report['verified_files'][name]=len(files)
        # This is an isolated copy, not the package being released. Its manifest
        # covers exactly the current copied files so the real verifier can run
        # before the release verification report/manifest have been finalized.
        own=root/'abc_planning_time_cpu_v1_2'
        shutil.copytree(PACKAGE,own,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        entries={p.relative_to(own).as_posix():sha(p) for p in sorted(own.rglob('*'))
                 if p.is_file() and p.name!='PACKAGE_SHA256.json'}
        (own/'PACKAGE_SHA256.json').write_text(json.dumps({'version':'abc_planning_time_cpu_v1_2_20261202','files':entries},sort_keys=True,indent=2)+'\n')
        spec=importlib.util.spec_from_file_location('timing_common_delivered_zip_test',own/'timing_common.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        result=module.verify_package(root)
        assert isinstance(result,str) and len(result)==64
        report['actual_verify_package_call']='passed'
        report['timer_source_sha256']=sha(own/'timing_common.py')
        report['timer_source_matches_release_work']=sha(own/'timing_common.py')==sha(PACKAGE/'timing_common.py')
        report['temporary_self_manifest_scope']='isolated copy only; release manifest is finalized separately'
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--abc-zip',required=True,type=Path)
    p.add_argument('--newmaps-zip',required=True,type=Path)
    p.add_argument('--report',type=Path)
    args=p.parse_args()
    report=verify({'abc_relaxed_b124_cpu_v1':args.abc_zip,'newmaps_replication_cpu_v1_1_final':args.newmaps_zip})
    text=json.dumps(report,indent=2,sort_keys=True)+'\n'
    if args.report:
        args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(text)
    print(text,end='')
