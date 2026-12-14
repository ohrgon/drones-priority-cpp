"""Prepare and verify the fixed Test subset and six conditions, without any routing."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import map_conditions as maps


def json_bytes(value):
    return (json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode('utf-8')


def write_csv(path, rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)


def selection_bytes(rows):
    return ''.join(r['map_id']+'\n' for r in rows).encode('utf-8')


def write_selection(path, rows):
    ids = selection_bytes(rows)
    (path/'selected_map_ids.txt').write_bytes(ids)
    (path/'selection.sha256').write_text(maps.sha(ids)+'\n',encoding='ascii')
    write_csv(path/'selected_280.csv',rows)


def verify_check(path):
    receipt=json.loads((path/'CHECK_COMPLETE.json').read_bytes())
    if receipt['original_identity1400_sha256']!=maps.IDENTITY_SHA256 or receipt['selected_maps']!=280 or receipt['map_conditions']!=1680:
        raise RuntimeError('Existing CHECK scope differs')
    for filename,expected in receipt['file_sha256'].items():
        p=Path(filename)
        if p.is_absolute() or '..' in p.parts or maps.sha((path/p).read_bytes())!=expected:
            raise RuntimeError(f'Existing CHECK artifact digest differs: {filename}')
    if maps.sha((path/'variant_manifest.csv').read_bytes())!=receipt['variant_manifest_sha256']:
        raise RuntimeError('Existing CHECK manifest digest differs')
    return receipt


def prepare_check(suite_root, data_root=None):
    root=Path(suite_root).resolve(strict=True)
    data=Path(data_root or root.parent).resolve(strict=True)
    output=root/maps.OUTPUT_DIR
    if output.is_symlink():
        raise RuntimeError('Refusing symlink output')
    output.mkdir(exist_ok=True)
    check_dir=output/'check'
    if check_dir.is_symlink():
        raise RuntimeError('Refusing symlink check directory')
    with (output/'check.lock').open('a+b') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if check_dir.exists():
            return verify_check(check_dir)
        previous=maps.load_identity(); selected=maps.select_maps(previous)
        with tempfile.TemporaryDirectory(dir=output,prefix='.check-tmp-') as tmp:
            staging=Path(tmp)/'ready'; staging.mkdir()
            (staging/'records').mkdir(); (staging/'arrays').mkdir()
            write_selection(staging,selected)
            variants=[]; files=['selected_map_ids.txt','selection.sha256','selected_280.csv','variant_manifest.csv']
            written_arrays=set()
            for ref in selected:
                values=maps.read_priority_npy(maps.input_path(data,ref['map_id']))
                records={}
                for row,array in maps.build_variants(values,ref):
                    digest=row['priority_sha256']
                    if digest not in written_arrays:
                        filename='arrays/'+digest+'.bin'
                        (staging/filename).write_bytes(array)
                        files.append(filename);written_arrays.add(digest)
                    records[row['condition']]=row
                    variants.append(row)
                filename='records/'+maps.map_key(ref['map_id'])+'.json'
                (staging/filename).write_bytes(json_bytes(records));files.append(filename)
            write_csv(staging/'variant_manifest.csv',variants)
            preview=maps.PACKAGE/'verification'/'expected_synthetic_1080.csv'
            if preview.exists():
                synth=[r for r in variants if r['source']=='synthetic']
                generated=Path(tmp)/'synthetic.csv';write_csv(generated,synth)
                if preview.read_bytes()!=generated.read_bytes():
                    raise RuntimeError('Synthetic 180×6 signatures differ from release preview')
            hashes={name:maps.sha((staging/name).read_bytes()) for name in files}
            receipt=dict(state='completed',created_at=datetime.now(timezone.utc).isoformat(),
                         original_identity1400_sha256=maps.IDENTITY_SHA256,
                         selected_maps=len(selected),map_conditions=len(variants),
                         selection_sha256=hashes['selected_map_ids.txt'],
                         variant_manifest_sha256=hashes['variant_manifest.csv'],
                         unique_priority_arrays=len(written_arrays),file_sha256=hashes,
                         n_by_source=dict(Counter(r['source'] for r in selected)),
                         no_level5_by_source=dict(Counter(r['source'] for r in variants if r['condition']=='original' and r['level5_count']==0)),
                         relocate_m0_by_source=dict(Counter(r['source'] for r in variants if r['condition']=='relocate5' and r['relocate5_m']==0)),
                         unchanged_start=dict(Counter(f"{r['source']}/{r['condition']}" for r in variants if r['condition'] in ('random','opposite') and r['same_start'])),
                         array_hash='sha256(shape as little-endian int64 pair + 2500 uint8 bytes, C order)')
            (staging/'CHECK_COMPLETE.json').write_bytes(json_bytes(receipt))
            os.rename(staging,check_dir)
        return receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite-root',type=Path,default=maps.PACKAGE.parent)
    parser.add_argument('--data-root',type=Path,help='Directory containing the frozen test/ tree. Defaults to suite parent.')
    args=parser.parse_args()
    receipt=prepare_check(args.suite_root,args.data_root)
    folder=args.suite_root.resolve()/maps.OUTPUT_DIR/'check'
    print(f"[MAP CHECK PASS] {receipt['selected_maps']} historical Test maps; {receipt['map_conditions']} map/condition rows. No route evaluated.")
    print(f"Selected map IDs SHA-256: {receipt['selection_sha256']}")
    print(f"Variant manifest: {folder/'variant_manifest.csv'}")
    print(f"Variant manifest SHA-256: {receipt['variant_manifest_sha256']}")


if __name__=='__main__':
    main()
