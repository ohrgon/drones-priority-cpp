"""Small I/O, identity and read-only process helpers; standard library only."""
from __future__ import annotations
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import csv
import fcntl
import hashlib
import io
import json
import os
import stat
import zipfile

PACKAGE = Path(__file__).resolve().parent
OUT = 'exp_REWARD_COMPONENTS_40M_seed8_77_gpu23_v1_1'
B_OUT = 'exp_B124_MATCHED_40M_seed8_77_gpu23_v1'
MANIFEST_SHA = '6c3853577b5a8b96178e89caa81311091b6aa17c37f6cb11dfdeb4f24a77e68a'
VERSION = 'table19_nterm_ncov_seed8_77_staged40m_v1_1_20261201'


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def read(path):
    path = Path(path)
    require(not path.is_symlink(), 'Symlink metadata refused: ' + str(path))
    with path.open(encoding='utf-8-sig') as stream:
        return json.load(stream)


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    require(not path.is_symlink(), 'Symlink output refused: ' + str(path))
    temp = path.with_name(path.name + '.writing.' + str(os.getpid()))
    try:
        with temp.open('w', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def update_status(path, value=None, **changes):
    """Merge first, set timestamp once; callers may safely supply updated_at."""
    result = dict(value or {})
    result.update(changes)
    result['updated_at'] = now()
    write(path, result)
    return result


def freeze(path, value):
    if Path(path).exists():
        require(read(path) == value, 'Frozen input changed: ' + str(path))
    else:
        write(path, value)


def owned(path, root):
    path, root = Path(path), Path(root).resolve()
    require(not path.is_symlink(), 'Symlink path refused: ' + str(path))
    resolved = path.resolve()
    require(resolved == root or root in resolved.parents, 'Output escaped new experiment: ' + str(path))
    return resolved


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, values):
    names = list(dict.fromkeys(k for row in values for k in row)) or ['state']
    text = io.StringIO(newline='')
    writer = csv.DictWriter(text, names)
    writer.writeheader()
    writer.writerows(values)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    require(not path.is_symlink(), 'Symlink output refused.')
    temp = path.with_name(path.name + '.writing.' + str(os.getpid()))
    temp.write_text('\ufeff' + text.getvalue(), encoding='utf-8')
    os.replace(temp, path)


@contextmanager
def lock(path, blocking=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    require(not path.is_symlink(), 'Symlink lock refused.')
    with path.open('a+b') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def process_identity(pid):
    """PID start ticks distinguish a live worker from PID reuse; no signals."""
    folder = Path('/proc') / str(int(pid))
    try:
        record = (folder / 'stat').read_text()
        tail = record[record.rfind(')') + 2:].split()
        args = [x for x in (folder / 'cmdline').read_bytes().decode(errors='replace').split('\0') if x]
        return dict(pid=int(pid), start_ticks=int(tail[19]), state=tail[0], args=args)
    except (OSError, ValueError, IndexError):
        return None


def same_process(saved):
    actual = process_identity(saved['pid'])
    return bool(actual and actual['state'] != 'Z'
                and actual['start_ticks'] == saved.get('start_ticks')
                and actual['args'] == saved.get('args'))


def package_files():
    result = {}
    for directory, dirs, files in os.walk(PACKAGE, followlinks=False):
        dirs[:] = [d for d in dirs if d not in ('__pycache__', 'tests', 'verification')]
        for name in files:
            p = Path(directory) / name
            if name == 'PACKAGE_SHA256.json' or p.is_symlink():
                continue
            if p.suffix in ('.py', '.json', '.csv', '.sh', '.md'):
                result[p.relative_to(PACKAGE).as_posix()] = sha(p)
    return result


def verify_package():
    expected = read(PACKAGE / 'PACKAGE_SHA256.json')['files']
    require(package_files() == expected, 'Package files differ from reviewed hash inventory.')


def make_upload(out):
    """Diagnostic export is observational: volatile-file failures never stop jobs."""
    out = Path(out)
    temp = out / ('NEXT_UPLOAD.writing.' + str(os.getpid()) + '.zip')
    omissions = []
    try:
        with zipfile.ZipFile(temp, 'w', zipfile.ZIP_DEFLATED) as archive:
            for directory, dirs, files in os.walk(out, topdown=True, followlinks=False,
                                                onerror=lambda e: omissions.append(str(e))):
                dirs[:] = sorted(d for d in dirs if d not in
                    ('resume', 'maps', 'tensorboard', '__pycache__', 'source_snapshot', 'raw_actions')
                    and '.writing' not in d and not (Path(directory) / d).is_symlink())
                for name in sorted(files):
                    path = Path(directory) / name
                    if path.suffix not in ('.json', '.csv', '.log') or '.writing' in name:
                        continue
                    try:
                        if path.is_symlink() or not stat.S_ISREG(path.stat().st_mode):
                            continue
                        with path.open('rb') as stream:
                            if path.suffix == '.log':
                                stream.seek(max(0, path.stat().st_size - 100000))
                            data = stream.read()
                        archive.writestr(path.relative_to(out).as_posix(), data)
                    except OSError as exc:
                        omissions.append(str(exc))
            archive.writestr('upload_omissions.json', json.dumps(omissions))
        os.replace(temp, out / 'NEXT_UPLOAD.zip')
        return True
    except Exception as exc:
        print('[UPLOAD SKIPPED]', type(exc).__name__, str(exc), flush=True)
        return False
    finally:
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass
