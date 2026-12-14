"""Frozen sensitivity map selection, priority/start transformations and checked input access."""
import ast
import csv
import hashlib
import io
import json
import math
import struct
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path, PurePosixPath

PACKAGE = Path(__file__).resolve().parent
OUTPUT_DIR = 'exp_SENSITIVITY_CPU_v1'
IDENTITY_SHA256 = 'e2edb753d351421b1ee3d8e0d35a19d53d530ebf75a8eabc453db78e3064b7ac'
CONDITIONS = ('original', 'flat', 'binary', 'relocate5', 'opposite', 'random')
DIRECTIONS = ((-1, 0), (0, 1), (1, 0), (0, -1))
N_SIDE = 50
SHAPE_HEADER = struct.pack('<qq', N_SIDE, N_SIDE)
INITIAL_SEED = 20260907


def sha(data):
    return hashlib.sha256(data).hexdigest()


def array_hash(values):
    return sha(SHAPE_HEADER + values)


def load_identity():
    contents = (PACKAGE / 'provenance' / 'original_identity1400.csv').read_bytes()
    if sha(contents) != IDENTITY_SHA256:
        raise ValueError('Original identity table SHA-256 mismatch')
    rows = list(csv.DictReader(io.StringIO(contents.decode('utf-8-sig'))))
    counts = Counter((r['source'],r['split']) for r in rows)
    if counts != {('synthetic','test'):720,('synthetic','validation'):180,('osm','test'):500}:
        raise ValueError(f'Unexpected domain and split counts: {counts}')
    if len({r['map_id'] for r in rows}) != 1400:
        raise ValueError('Duplicate original map_id')
    return rows


def select_maps(rows):
    groups = defaultdict(list)
    osm = []
    for row in rows:
        if row['split'] != 'test':
            continue
        if row['source'] == 'synthetic':
            groups[row['pattern'],row['tier']].append(row)
        elif row['source'] == 'osm':
            osm.append(row)
    if len(groups) != 90 or any(len(g) != 8 for g in groups.values()) or len(osm) != 500:
        raise ValueError('Expected 18 patterns × 5 tiers × 8 Synthetic Test maps, and 500 OSM Test maps')
    by_id = lambda row: row['map_id']
    return ([r for key in sorted(groups) for r in sorted(groups[key],key=by_id)[:2]] +
            sorted(osm,key=by_id)[::5])


def read_priority_npy(path):
    """Load a finite 50x50 numeric .npy file as C-order uint8 with no optional library.

    Supports the genuine inputs and common plain numeric NPY encodings, including
    Fortran-order and big-endian numeric data. Object/pickled inputs are rejected.
    """
    types = {'b1':'?', 'u1':'B','i1':'b','u2':'H','i2':'h','u4':'I','i4':'i',
             'u8':'Q','i8':'q','f2':'e','f4':'f','f8':'d'}
    with Path(path).open('rb') as f:
        if f.read(6) != b'\x93NUMPY':
            raise ValueError(f'Invalid NPY signature in {path}')
        version = f.read(2)
        if version not in (bytes((1,0)),bytes((2,0)),bytes((3,0))):
            raise ValueError(f'Unsupported NPY version {version!r}')
        size_fmt = '<H' if version[0] == 1 else '<I'
        header_size = struct.unpack(size_fmt, f.read(struct.calcsize(size_fmt)))[0]
        if header_size > 65536:
            raise ValueError(f'Unexpected NPY header size in {path}')
        header = ast.literal_eval(f.read(header_size).decode('utf-8' if version[0] == 3 else 'latin-1'))
        if header['shape'] != (N_SIDE,N_SIDE) or type(header['fortran_order']) is not bool:
            raise ValueError(f'Invalid map layout: {path}')
        dtype = header['descr']
        if not isinstance(dtype,str) or dtype[:1] not in '|=><' or dtype[1:] not in types:
            raise ValueError(f'Unsupported map dtype {dtype!r}')
        endian = dtype[0] if dtype[0] in '<>' else ('<' if sys.byteorder == 'little' else '>')
        scalar = struct.Struct(endian + types[dtype[1:]])
        raw = f.read(2500 * scalar.size + 1)
    if len(raw) != 2500 * scalar.size:
        raise ValueError(f'NPY payload length differs: {path}')
    vals = bytearray()
    for (val,) in scalar.iter_unpack(raw):
        if not math.isfinite(val) or not 0 <= val <= 5 or int(val) != val:
            raise ValueError(f'Invalid priority value in {path}: {val!r}')
        vals.append(int(val))
    if header['fortran_order']:
        return bytes(vals[c*N_SIDE+r] for r in range(N_SIDE) for c in range(N_SIDE))
    return bytes(vals)


def input_path(data_root, map_id):
    rel = PurePosixPath(map_id)
    if rel.is_absolute() or '..' in rel.parts or rel.parts[0] != 'test' or rel.suffix != '.npy':
        raise ValueError(f'Unsafe historical map_id: {map_id!r}')
    path = (Path(data_root) / rel).resolve(strict=True)
    if not path.is_relative_to(Path(data_root).resolve()):
        raise ValueError(f'Map outside data root: {map_id}')
    return path


def _corner_cell(cells, quadrant):
    # Source TL, BL, TR, BR convention, Manhattan distance then row-major order.
    sr, sc = ((1,1),(-1,1),(1,-1),(-1,-1))[quadrant]
    return min(cells, key=lambda cell:(sr*cell[0]+sc*cell[1],cell))


def _heading(cells, values, box, start):
    rmin, rmax, cmin, cmax = box
    options = []
    for action,(dr,dc) in enumerate(DIRECTIONS):
        r,c = start[0]+dr, start[1]+dc
        if rmin <= r <= rmax and cmin <= c <= cmax:
            weight = values[r*N_SIDE+c]
            centre_dist_twice = abs(2*r-rmin-rmax)+abs(2*c-cmin-cmax)
            options.append((int((r,c) in cells),weight,-centre_dist_twice,-action,action))
    return max(options)[-1] if options else 0


def build_variants(original, row):
    mid = row['map_id']
    original_sha = array_hash(original)
    if original_sha != row['map_sha256']:
        raise ValueError(f'Original array digest differs for {mid}')
    active = [divmod(i,N_SIDE) for i,x in enumerate(original) if x]
    n = len(active)
    if n < 2 or n != int(row['active_cells']) or 5*n != int(row['max_steps']):
        raise ValueError(f'Original N/H differs for {mid}')
    rmin = min(p[0] for p in active); rmax = max(p[0] for p in active)
    cmin = min(p[1] for p in active); cmax = max(p[1] for p in active)
    box = rmin,rmax,cmin,cmax
    if int(row['bbox_area']) != (rmax-rmin+1)*(cmax-cmin+1):
        raise ValueError(f'Original bbox_area differs for {mid}')
    active_set = set(active)
    mr,mc = (rmin+rmax)//2,(cmin+cmax)//2
    quadrants = [[] for _ in range(4)]
    for r,c in active:
        quadrants[int(r>mr)+2*int(c>mc)].append((r,c))
    q = max(range(4),key=lambda ix:sum(original[r*N_SIDE+c] for r,c in quadrants[ix]))
    start = _corner_cell(quadrants[q],q)
    heading = _heading(active_set,original,box,start)
    if start != (int(row['start_r']),int(row['start_c'])) or heading != int(row['start_heading']):
        raise ValueError(f'Original priority-mass start or heading differs for {mid}')
    pair = sha(json.dumps([original_sha,'priority_mass',0,INITIAL_SEED,start,heading],sort_keys=True).encode())
    if pair != row['initial_pair_id']:
        raise ValueError(f'Original initial_pair_id differs for {mid}')

    def key(prefix,cell):
        return sha(f'{prefix}|{original_sha}|{cell[0]}|{cell[1]}'.encode('utf-8'))

    fives = [p for p in active if original[p[0]*N_SIDE+p[1]] == 5]
    rest = [p for p in active if original[p[0]*N_SIDE+p[1]] != 5]
    swapped = bytearray(original)
    for p1,p2 in zip(sorted(fives,key=lambda p:key('relocate5|S',p)),
                     sorted(rest,key=lambda p:key('relocate5|R',p))):
        i,j = p1[0]*N_SIDE+p1[1], p2[0]*N_SIDE+p2[1]
        swapped[i],swapped[j] = swapped[j],swapped[i]
    opposite_q = 3-q
    other_start = _corner_cell(quadrants[opposite_q] or active,opposite_q)
    random_start = min(active,key=lambda p:key('start',p))
    priorities = {'flat':bytes(3 if v else 0 for v in original),
                  'binary':bytes(5 if v==5 else int(v>0) for v in original),
                  'relocate5':bytes(swapped)}
    starts = {'opposite':other_start,'random':random_start}
    for condition in CONDITIONS:
        a = priorities.get(condition,original)
        pos = starts.get(condition,start)
        h = _heading(active_set,original,box,pos) if condition in starts else heading
        record = {k:row[k] for k in ('map_id','map_sha256','source','split','pattern','tier')}
        record.update(condition=condition, priority_sha256=array_hash(a), start_r=pos[0],start_c=pos[1],start_heading=h,
                      original_start_r=start[0],original_start_c=start[1],original_start_heading=heading,
                      original_initial_pair_id=pair, active_cells=n,max_steps=5*n, bbox_area=int(row['bbox_area']),
                      level5_count=len(fives),relocate5_m=min(len(fives),len(rest)) if condition=='relocate5' else 0,
                      same_start=int(pos==start), opposite_fallback=int(condition=='opposite' and not quadrants[opposite_q]))
        yield record,a


def map_key(map_id):
    return sha(map_id.encode('utf-8'))


@lru_cache(maxsize=300)
def _records(check_dir, mid):
    return json.loads((Path(check_dir)/'records'/(map_key(mid)+'.json')).read_text(encoding='utf-8'))


def load_variant(map_id, condition, *, suite_root, check_dir=None):
    """Load the CHECK-verified input and its row for an installed native evaluator."""
    import numpy as np
    check = Path(check_dir or Path(suite_root)/OUTPUT_DIR/'check')
    records = _records(str(check.resolve()),map_id)
    row = dict(records[condition]); digest = row['priority_sha256']
    if row['map_id']!=map_id or row['condition']!=condition:
        raise ValueError(f'Prepared map identity differs for {map_id} {condition}')
    values = (check/'arrays'/(digest+'.bin')).read_bytes()
    if len(values)!=2500 or array_hash(values)!=digest:
        raise ValueError(f'Prepared priority array differs for {map_id} {condition}')
    return np.frombuffer(values,dtype=np.uint8).reshape((N_SIDE,N_SIDE)).copy(),row
